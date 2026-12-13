"""Streaming AgentLoop for proactive per-second video commentary.

Subclasses ToolAgentLoop with these overrides:
  1. ``_handle_pending_state`` — put video_0 into the first user turn so the
     first assistant turn already conditions on the first second of video.
  2. ``_handle_generating_state`` — clamp each turn's max_new_tokens so a
     single assistant turn cannot consume the entire response budget. This
     follows MMDuet2's per-generation token cap
     (``max_new_tokens_per_generation=100``,
     https://github.com/yellow-binary-tree/MMDuet2).
  3. ``apply_chat_template`` — remap tool-role messages to user-role at render
     time so each per-second video turn uses the same ``user`` turn format as
     SFT (sft/dataset.py builds role=user turns; the ToolAgentLoop emits
     role=tool because verl's multi-turn schema requires it for tool-call
     dispatch). No verl code on this path branches on role=="tool":
     response_mask construction and the user_turns / max_user_turns counter
     are tied to which _handle_* method ran, not to the role label on the
     rendered message.
  4. ``_call_tool`` — re-raise provider errors. ToolAgentLoop turns an
     exception into an "Error when executing tool" text turn and continues;
     here a failed video fetch raises, which fails the agent-loop worker and
     stops the training step (a missing or unreadable video is a data error,
     not something to train on).

The rollout follows the SFT turn structure but is not byte-identical to it:
ToolAgentLoop renders the initial prompt with ``tools=<tool schemas>``, so the
chat template adds the ``online_video_provider`` schema to the system turn, and
RL frames use their own per-frame pixel budget (``PROACTVL_VIDEO_*_PIXELS`` in
train_grpo.sh). The always-call parser's tool call is not rendered; only the
provider's response turn is appended.

Everything else — multi-turn loop, video tool dispatch via the always-call
parser, end-of-stream termination on provider metric=-1 — is handled by the
patched ToolAgentLoop. The loop is registered as ``proactvl_streaming`` through
rl/recipe/proactive/agent_loop_config.yaml.
"""

import os
from typing import Any

from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall

# The always-call tool parser is registered by rl/verl_ext/__init__.py, which
# runs whenever this module is imported.
_PROVIDER = "online_video_provider"


class ProactvlStreamingAgentLoop(ToolAgentLoop):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_new_tokens_per_turn = int(
            os.environ.get("PROACTVL_MAX_NEW_TOKENS_PER_TURN", "100")
        )

    async def _call_tool(self, tool_call: FunctionCall, tools_kwargs: dict[str, Any], agent_data: AgentData):
        tool_response, tool_reward, metric = await super()._call_tool(tool_call, tools_kwargs, agent_data)
        # ToolAgentLoop._call_tool returns a dict metric only from its exception
        # handler; the provider itself returns 0 or -1.
        if isinstance(metric, dict):
            raise RuntimeError(f"{tool_call.name} failed: {tool_response.text}")
        return tool_response, tool_reward, metric

    async def _handle_pending_state(
        self, agent_data: AgentData, sampling_params: dict[str, Any]
    ) -> AgentState:
        await self._prime_first_video(agent_data)
        return await super()._handle_pending_state(agent_data, sampling_params)

    async def _prime_first_video(self, agent_data: AgentData) -> None:
        """Fetch video_0 and replace the first user turn with a copy whose
        content ends with it, so the initial rollout prompt is
        ``[system, user([text, video_0])]``, the same shape as SFT's first
        user turn (sft/dataset.py: the episode history
        text and video_0 share the first user turn). The provider serves
        ``turn_id == assistant_turns == 0`` here; every later second is appended
        by the normal processing-tools path (``turn_id == 1, 2, ...``). Calling
        the provider through ``_call_tool`` keeps video path resolution, the
        frame-cache lookup, and partner-text injection in one place.
        """
        if _PROVIDER not in agent_data._active_tools:
            raise RuntimeError(f"proactvl_streaming needs the {_PROVIDER} tool")
        call = FunctionCall(name=_PROVIDER, arguments="{}")
        tool_response, _reward, metric = await self._call_tool(
            call, agent_data.tools_kwargs, agent_data
        )
        if metric == -1 or not tool_response.video:
            raise RuntimeError(f"{_PROVIDER} returned no video for the first second")
        user_index = next(
            (i for i, message in enumerate(agent_data.messages) if message.get("role") == "user"),
            None,
        )
        if user_index is None:
            raise RuntimeError("rollout prompt has no user turn")
        user_message = agent_data.messages[user_index]
        content = user_message.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}] if content else []
        else:
            content = list(content)
        # The rollout.n copies of a prompt share their message dicts (verl
        # repeats raw_prompt by reference), so replace the user turn with a new
        # dict instead of extending it in place.
        agent_data.messages[user_index] = {
            **user_message,
            "content": content + list(tool_response.video),
        }
        vision = await self.process_vision_info(agent_data.messages)
        agent_data.video_data = vision["videos"]

    async def _handle_generating_state(
        self,
        agent_data: AgentData,
        sampling_params: dict[str, Any],
        ignore_termination: bool = False,
    ) -> AgentState:
        sp = dict(sampling_params)
        cap = self.max_new_tokens_per_turn
        sp["max_new_tokens"] = min(int(sp.get("max_new_tokens", cap)), cap)
        return await super()._handle_generating_state(
            agent_data, sp, ignore_termination=ignore_termination
        )

    async def apply_chat_template(self, messages, *args, **kwargs):
        if messages:
            messages = [
                ({**m, "role": "user"} if m.get("role") == "tool" else m)
                for m in messages
            ]
        return await super().apply_chat_template(messages, *args, **kwargs)
