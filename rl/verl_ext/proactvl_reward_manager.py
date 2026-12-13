"""Group-level MM-TrajQ reward manager for proactive streaming rollouts.

verl's NaiveRewardManager decodes the full response with
``skip_special_tokens=True`` and hands one blob to ``compute_score``. For our
multi-turn streaming agent loop, this loses turn boundaries whenever the model
hits ``max_new_tokens_per_turn`` without emitting ``<|im_end|>``.

``proactvl_cross_rollout`` (the manager train_grpo.sh uses) instead decodes
with special tokens, keeps one entry per assistant turn, computes cheap
per-rollout diagnostics first, and then runs the MM-TrajQ judge once for all
rollouts that share the same GRPO ``uid``.
"""
from __future__ import annotations

import asyncio
import functools
import re
from typing import Any, Callable

from verl import DataProto
from verl.experimental.reward_loop.reward_manager import register
from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager

# Joins the assistant turns of one rollout into the ``solution_str`` passed to
# the reward function, which splits on it again (reward_function.parse_solution_str).
TURN_DELIM = "\n---turn---\n"

_TURN_RE = re.compile(
    r"<\|im_start\|>(\w+)\n(.*?)(?=<\|im_end\|>|<\|im_start\|>|\Z)",
    re.DOTALL,
)
_RESIDUAL_SPECIAL_RE = re.compile(r"<\|[^|]+\|>")


def extract_assistant_turns(raw: str) -> list[str]:
    """Split a response decoded with skip_special_tokens=False into the
    assistant turns the model actually generated.

    The first turn in a response has no leading ``<|im_start|>assistant\n``
    because the prompt's generation-prompt provided it. We synthesize one so
    the same regex handles every turn.
    """
    if not raw.startswith("<|im_start|>"):
        raw = "<|im_start|>assistant\n" + raw
    turns: list[str] = []
    for role, content in _TURN_RE.findall(raw):
        if role != "assistant":
            continue
        turns.append(_RESIDUAL_SPECIAL_RE.sub("", content).strip())
    return turns


def _uid_key(value: Any) -> str:
    if hasattr(value, "item"):
        try:
            value = value.item()
        except ValueError:
            pass
    return str(value)


def _unwrap_user_reward_fn(fn: Any) -> Any:
    """Return the underlying user reward function beneath verl's partial wrappers.

    ``verl.trainer.ppo.reward.get_custom_reward_fn`` wraps a custom reward fn
    as ``partial(_call_with_kwargs, raw_fn, reward_kwargs)``, so the raw user
    function is ``partial.args[0]``.
    """
    seen: set[int] = set()
    while isinstance(fn, functools.partial):
        if id(fn) in seen:
            break
        seen.add(id(fn))
        fn = fn.args[0] if fn.args else fn.func
    return fn


@register("proactvl_cross_rollout")
class ProactvlCrossRolloutRewardManager(NaiveRewardManager):
    """Run the MM-TrajQ judge once per GRPO rollout group.

    ``compute_score`` (rl/recipe/proactive/reward_function.py) computes the
    per-rollout diagnostics and length-penalty features; the module's
    ``compute_cross_rollout_judges`` then scores all rollouts that share a
    ``uid`` in one judge call and finalizes each score.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        raw_fn = _unwrap_user_reward_fn(self.compute_score)
        cross_fn = getattr(raw_fn, "__globals__", {}).get(
            "compute_cross_rollout_judges"
        )
        if cross_fn is None:
            raise RuntimeError(
                "proactvl_cross_rollout requires the custom reward function "
                "module to export `compute_cross_rollout_judges`; got "
                f"compute_score={self.compute_score!r}"
            )
        self._cross_fn: Callable[[list[dict]], list[dict]] = cross_fn

    async def _prepare_reward_item(self, data_item) -> dict:
        response_ids = data_item.batch["responses"]
        response_length = response_ids.shape[-1]
        valid_response_length = data_item.batch["attention_mask"][-response_length:].sum()
        valid_response_ids = response_ids[:valid_response_length]

        raw = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer.decode(valid_response_ids, skip_special_tokens=False),
        )
        return {
            "data_source": data_item.non_tensor_batch["data_source"],
            "ground_truth": data_item.non_tensor_batch["reward_model"]["ground_truth"],
            "solution_str": TURN_DELIM.join(extract_assistant_turns(raw)),
        }

    async def _call_compute_score(self, item: dict) -> dict:
        return await self.loop.run_in_executor(
            None,
            lambda: self.compute_score(
                data_source=item["data_source"],
                solution_str=item["solution_str"],
                ground_truth=item["ground_truth"],
            ),
        )

    def _group_indices(self, data: DataProto) -> list[list[int]]:
        if "uid" not in data.non_tensor_batch:
            if len(data) == 1:
                return [[0]]
            raise ValueError(
                "proactvl_cross_rollout needs the GRPO `uid` in non_tensor_batch to "
                f"group {len(data)} rollouts by prompt; refusing to judge them as "
                "one group against a single video."
            )
        groups: dict[str, list[int]] = {}
        for i, uid in enumerate(data.non_tensor_batch["uid"]):
            groups.setdefault(_uid_key(uid), []).append(i)
        return list(groups.values())

    async def run_single(self, data: DataProto) -> dict:
        outputs = await self.run_batch(data)
        return outputs[0]

    async def run_batch(self, data: DataProto) -> list[dict]:
        if len(data) == 0:
            return []

        items = await asyncio.gather(
            *(self._prepare_reward_item(data[i]) for i in range(len(data)))
        )
        diags = await asyncio.gather(
            *(self._call_compute_score(item) for item in items)
        )
        entries = [
            {
                "solution_str": item["solution_str"],
                "ground_truth": item["ground_truth"],
                "diag": dict(diag),
            }
            for item, diag in zip(items, diags, strict=True)
        ]

        outputs: list[dict] = [{} for _ in entries]
        for idxs in self._group_indices(data):
            group_entries = [entries[i] for i in idxs]
            updated_diags = await self.loop.run_in_executor(
                None,
                lambda group_entries=group_entries: self._cross_fn(group_entries),
            )
            for i, diag in zip(idxs, updated_diags, strict=True):
                outputs[i] = {"reward_score": diag["score"], "reward_extra_info": diag}

        return outputs
