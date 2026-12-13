"""Proact-VL2 RL extensions for verl rollout.

Importing this package registers:
  - ``proactvl_always_call`` ToolParser
  - ``proactvl_cross_rollout`` RewardManager (per-turn-aware decoding; one
    judge call per GRPO uid group)

The ``proactvl_streaming`` AgentLoop (``proactvl_agent_loop``) is instantiated
from rl/recipe/proactive/agent_loop_config.yaml, and ``CachedVideoRLHFDataset``
(``cached_video_dataset``) from ``data.custom_cls`` in train_grpo.sh.

Together they turn verl's tool-call machinery into a fixed-cadence per-second
video rollout (model says one turn -> framework injects the next second of
video -> model says the next turn -> ...) without requiring the model to learn
tool-call syntax.
"""

from . import proactvl_tool_parser
from . import proactvl_reward_manager

__all__ = ["proactvl_reward_manager", "proactvl_tool_parser"]
