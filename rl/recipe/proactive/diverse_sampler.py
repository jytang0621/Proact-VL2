"""Deterministic weighted sampler for Proact-VL2 RL episodes.

The sampler mixes four canonical content categories across each complete epoch::

    solo_commentary · multi_commentary · guidance · slidecast

The requested weights apply to the whole epoch rather than to each batch.
This permits fractional per-batch shares (for example, slidecast can appear in
some rather than every batch), while preserving exact integer epoch targets.
Within each category, rows are shuffled and the sampler prefers a source not
already present in the current batch. A category is recycled only when its
requested target exceeds its available pool.

Every row's ``source`` is classified through ``data_pipeline.rl.source_contract``.

Wired into verl through ``verl.trainer.main_ppo:create_rl_sampler`` with the
Hydra overrides (see train_grpo.sh)::

    +data.sampler.class_path=<abs path to this file>
    +data.sampler.class_name=DiverseBatchSampler
    +data.sampler.category_weights.<category>=<non-negative integer>
    data.dataloader_num_workers=0

Categories without an override keep ``DEFAULT_CATEGORY_WEIGHTS``.

``create_rl_sampler`` requires ``data.dataloader_num_workers=0`` for custom
samplers.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sized
from typing import Iterator

from omegaconf import DictConfig

from data_pipeline.rl.source_contract import SOURCE_SPECS
from verl.experimental.dataset.sampler import AbstractSampler

SOLO_COMMENTARY = "solo_commentary"
MULTI_COMMENTARY = "multi_commentary"
GUIDANCE = "guidance"
SLIDECAST = "slidecast"
CATEGORIES = (
    SOLO_COMMENTARY,
    MULTI_COMMENTARY,
    GUIDANCE,
    SLIDECAST,
)
DEFAULT_CATEGORY_WEIGHTS = {
    SOLO_COMMENTARY: 6,
    MULTI_COMMENTARY: 12,
    GUIDANCE: 8,
    SLIDECAST: 1,
}


def _extract_source(row: dict) -> str:
    gt = (row.get("reward_model") or {}).get("ground_truth") or {}
    source = (gt.get("source") or "").strip().lower()
    if source not in SOURCE_SPECS:
        raise ValueError(f"RL row has a source outside the source contract: {source!r}")
    return source


def _parse_category_weights(data_config: DictConfig) -> dict[str, int]:
    weights = dict(DEFAULT_CATEGORY_WEIGHTS)
    sampler_config = data_config.get("sampler")
    configured = None
    if sampler_config is not None:
        configured = sampler_config.get("category_weights")
    if configured is not None:
        if not isinstance(configured, Mapping) and not hasattr(configured, "items"):
            raise TypeError(
                "data.sampler.category_weights must be a mapping of category to weight"
            )
        for category, value in configured.items():
            if category not in CATEGORIES:
                raise ValueError(
                    f"unknown category weight {category!r}; expected one of {CATEGORIES}"
                )
            if isinstance(value, bool):
                raise ValueError(f"weight for {category} must be a non-negative integer")
            try:
                weight = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"weight for {category} must be a non-negative integer, got {value!r}"
                ) from exc
            if weight < 0 or str(weight) != str(value).strip():
                raise ValueError(
                    f"weight for {category} must be a non-negative integer, got {value!r}"
                )
            weights[category] = weight
    if not any(weights.values()):
        raise ValueError("at least one category weight must be positive")
    return weights


def _allocate_targets(
    total: int,
    categories: list[str],
    weights: Mapping[str, int],
) -> dict[str, int]:
    """Allocate ``total`` integer slots by largest remainder."""
    active = [category for category in categories if weights[category] > 0]
    if total <= 0:
        return {category: 0 for category in categories}
    if not active:
        raise ValueError(
            "all categories present in the dataset have zero sampling weight"
        )

    weight_sum = sum(weights[category] for category in active)
    targets = {
        category: total * weights[category] // weight_sum
        if category in active else 0
        for category in categories
    }
    remainder = total - sum(targets.values())
    order = {category: i for i, category in enumerate(CATEGORIES)}
    ranked = sorted(
        active,
        key=lambda category: (
            -(total * weights[category] % weight_sum),
            order[category],
        ),
    )
    for category in ranked[:remainder]:
        targets[category] += 1
    return targets


def _smooth_schedule(
    targets: Mapping[str, int],
    category_order: list[str],
) -> list[str]:
    """Spread exact integer targets smoothly over the epoch.

    At each position, choose the category furthest behind its ideal cumulative
    count. Restricting choices to categories below their target guarantees the
    final counts exactly match ``targets``.
    """
    total = sum(targets.values())
    emitted = {category: 0 for category in category_order}
    priority = {category: i for i, category in enumerate(category_order)}
    schedule: list[str] = []
    for position in range(total):
        candidates = [
            category
            for category in category_order
            if emitted[category] < targets[category]
        ]
        category = max(
            candidates,
            key=lambda candidate: (
                targets[candidate] * (position + 1)
                - emitted[candidate] * total,
                -priority[candidate],
            ),
        )
        emitted[category] += 1
        schedule.append(category)
    return schedule


class DiverseBatchSampler(AbstractSampler):
    def __init__(self, data_source: Sized, data_config: DictConfig):
        self.data_source = data_source
        self.batch_size = int(
            data_config.get("gen_batch_size", None)
            or data_config.get("train_batch_size")
        )
        if self.batch_size <= 0:
            raise ValueError(
                f"DiverseBatchSampler needs batch_size > 0, got {self.batch_size}"
            )
        self.seed = int(data_config.get("seed", 42))
        self.epoch = 0
        self._weights = _parse_category_weights(data_config)

        dataframe = getattr(data_source, "dataframe", None)
        if dataframe is None:
            raise AttributeError(
                "DiverseBatchSampler expected data_source to expose "
                "`.dataframe` (verl's RLHFDataset). Got "
                f"{type(data_source).__name__}."
            )
        n = len(dataframe)
        self._sources: list[str] = [""] * n
        self._categories: list[str] = [""] * n
        for i in range(n):
            row = dataframe[i]
            source = _extract_source(row)
            category = SOURCE_SPECS[source].source_class
            self._sources[i] = source
            self._categories[i] = category

        self._category_counts = Counter(self._categories)
        present = [category for category in CATEGORIES if self._category_counts[category]]
        missing = [
            category
            for category in CATEGORIES
            if self._weights[category] > 0 and not self._category_counts[category]
        ]
        if missing:
            print(
                "[DiverseBatchSampler] WARNING: configured categories absent from "
                f"dataset and excluded from normalization: {missing}"
            )

        total = n // self.batch_size * self.batch_size
        self._targets = _allocate_targets(total, present, self._weights)
        repeats = {
            category: max(0, self._targets.get(category, 0) - self._category_counts[category])
            for category in present
        }
        dropped = {
            category: max(0, self._category_counts[category] - self._targets.get(category, 0))
            for category in present
        }
        print(
            f"[DiverseBatchSampler] n={n} usable={total} batch_size={self.batch_size} "
            f"n_sources={len(set(self._sources))} "
            f"categories={dict(self._category_counts)} weights={self._weights} "
            f"targets={self._targets} repeats={repeats} dropped={dropped}"
        )

    def __len__(self) -> int:
        return len(self.data_source)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        epoch = self.epoch
        rng = random.Random(self.seed + epoch)
        self.epoch += 1

        total = len(self.data_source) // self.batch_size * self.batch_size
        if total == 0:
            return

        master: dict[str, list[int]] = defaultdict(list)
        for index, category in enumerate(self._categories):
            master[category].append(index)
        categories = [category for category in CATEGORIES if category in master]
        for category in categories:
            rng.shuffle(master[category])
        live: dict[str, deque[int]] = {
            category: deque(master[category]) for category in categories
        }

        offset = epoch % len(categories)
        category_order = categories[offset:] + categories[:offset]
        schedule = _smooth_schedule(self._targets, category_order)

        def refill_if_empty(category: str) -> None:
            if not live[category]:
                pool = list(master[category])
                rng.shuffle(pool)
                live[category] = deque(pool)

        def take_one(category: str, used_sources: set[str]) -> int:
            refill_if_empty(category)
            held: list[int] = []
            chosen = None
            for _ in range(len(live[category])):
                index = live[category].popleft()
                if self._sources[index] not in used_sources:
                    chosen = index
                    break
                held.append(index)
            if chosen is None:
                if self._targets.get(category, 0) > self._category_counts[category]:
                    reusable = [
                        index
                        for index in master[category]
                        if self._sources[index] not in used_sources
                    ]
                    if reusable:
                        chosen = rng.choice(reusable)
                if chosen is None:
                    if held:
                        chosen = held.pop(0)
                    else:
                        refill_if_empty(category)
                        chosen = live[category].popleft()
            for index in reversed(held):
                live[category].appendleft(index)
            return chosen

        for start in range(0, total, self.batch_size):
            batch_categories = schedule[start : start + self.batch_size]
            batch: list[int] = []
            used_sources: set[str] = set()
            for category in batch_categories:
                index = take_one(category, used_sources)
                batch.append(index)
                used_sources.add(self._sources[index])

            rng.shuffle(batch)
            yield from batch
