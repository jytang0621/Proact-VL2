"""Per-second video provider used by the proactvl streaming agent loop.

Driven by the always-call ToolParser (rl/verl_ext/proactvl_tool_parser.py):
after every assistant turn the parser emits a synthetic
``online_video_provider`` call with empty args. This provider then:

  * receives ``question_id`` through ``execute_kwargs`` (set in
    ``extra_info.tools_kwargs`` by ``data_pipeline/rl/build_parquet.py``);
  * reads ``turn_id`` from ``agent_data.assistant_turns``, i.e. the second the
    *next* assistant turn speaks about. The streaming agent loop
    (rl/verl_ext/proactvl_agent_loop.py) puts ``video_0`` into the first user
    turn before ``assistant_0`` generates (``assistant_turns == 0`` there), so
    ``assistant_t`` conditions on ``video_t`` as in SFT. After the k-th
    generated turn (``assistant_turns == k``) the provider serves ``video_k``;
  * returns the second ``[video_begin + turn_id, video_begin + turn_id + 1)``
    as a frame-cache marker (preceded by the prompt-visible partner line for
    that second, if any);
  * returns ``metric=-1`` as the end-of-stream sentinel when the episode runs
    out (the patched ToolAgentLoop terminates on it).

The tool name, the always-call dispatch, and the ``metric=-1`` end-of-stream
sentinel follow MMDuet2's ``OnlineVideoProvider``
(https://github.com/yellow-binary-tree/MMDuet2/blob/main/rl/verl/verl/tools/online_video_provider.py),
which serves the next user turn of a video-text conversation from a
pre-built per-episode annotation.

The pre-decoded frame cache (``PROACTVL_FRAME_CACHE_MANIFEST``, built and
validated by train_grpo.sh) is required, and its preprocessing spec must match
the ``min_pixels`` / ``max_pixels`` / ``max_seconds`` in the tool config. Any
inconsistency raises; the agent loop turns a failed call into a rollout error.
"""

import json
import logging
import os
from typing import Any, Tuple

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

from proactvl.data.video_frame_cache import (
    FrameCacheError,
    cache_spec,
    get_frame_cache_reader,
    make_cache_marker,
)
from rl.recipe.proactive.partner_timing import (
    TRACK_PROMPT_VISIBLE,
    load_partner_track,
    sibling_manifest,
)

logger = logging.getLogger(__name__)


def _number(v):
    v = float(v)
    return int(v) if v.is_integer() else v


class ProactVLOnlineVideoProvider(BaseTool):
    name = "online_video_provider"

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)

        with open(config["episode_index_path"]) as f:
            self.episode_index: dict = json.load(f)

        partner_path = str(config["partner_text_index_path"])
        manifest_path = os.environ.get("PROACTVL_PARTNER_TIMING_MANIFEST", "")
        self.partner_text_index: dict = load_partner_track(
            partner_path, TRACK_PROMPT_VISIBLE, manifest_path
        )
        logger.info(
            "Loaded prompt-visible partner_text_index from %s (%d episodes; manifest=%s)",
            partner_path,
            len(self.partner_text_index),
            manifest_path or sibling_manifest(partner_path),
        )
        self.max_seconds = int(config.get("max_seconds", 50))
        self.data_root = os.environ.get("PROACT_VL_DATA_ROOT", "")

        self.frame_cache_reader = get_frame_cache_reader(required=True)
        if int(config.get("sec_per_frame", 1)) != 1:
            raise FrameCacheError(
                "the pre-decoded cache supports one-second provider chunks only"
            )
        expected_spec = cache_spec(
            min_pixels=int(config["min_pixels"]),
            max_pixels=int(config["max_pixels"]),
            max_seconds=self.max_seconds,
        )
        if self.frame_cache_reader.spec != expected_spec:
            raise FrameCacheError(
                "provider/frame-cache preprocessing mismatch: "
                f"provider={expected_spec!r}, cache={self.frame_cache_reader.spec!r}"
            )
        self.frame_cache_reader.validate_episode_ids(self.episode_index)
        logger.info(
            "Loaded pre-decoded video cache %s (%d episodes)",
            self.frame_cache_reader.manifest_path,
            len(self.frame_cache_reader.manifest["episodes"]),
        )

    def _resolve_video_path(self, path: str) -> str:
        if os.path.isabs(path):
            return path
        return os.path.join(self.data_root, path)

    async def execute(self, instance_id: str, parameters: dict[str, Any],
                      agent_data: Any = None,
                      **kwargs) -> Tuple[ToolResponse, float, Any]:
        question_id = kwargs.get("question_id")
        if question_id is None:
            raise ValueError("online_video_provider needs question_id in execute_kwargs")
        if agent_data is None:
            raise ValueError("online_video_provider needs agent_data")
        turn_id = int(agent_data.assistant_turns)

        episode = self.episode_index.get(question_id)
        if episode is None:
            raise KeyError(f"question_id {question_id!r} is not in the provider episode index")

        video_begin = _number(episode.get("video_begin", 0))
        video_end = _number(episode.get("video_end", 0))
        n_seconds = max(0, int(video_end - video_begin))
        if turn_id >= min(n_seconds, self.max_seconds):
            return ToolResponse(text=""), 0.0, -1

        start_time = video_begin + turn_id
        if float(start_time) != int(start_time):
            raise FrameCacheError(
                f"frame cache requires integer-second turns, got {start_time}"
            )
        video_path = self._resolve_video_path(episode["video_path"])
        video_entry = make_cache_marker(video_path, int(start_time))

        video_items: list = []
        partner_text = (self.partner_text_index.get(question_id) or {}).get(str(turn_id))
        if partner_text:
            video_items.append({"type": "text", "text": partner_text})
        video_items.append(video_entry)

        return ToolResponse(video=video_items, text=None), 0.0, 0
