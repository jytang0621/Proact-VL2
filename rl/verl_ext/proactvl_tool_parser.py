"""Always-call ToolParser for streaming proactive video rollouts.

verl's default parsers (Hermes/GPT-OSS/Qwen3-XML) only "see" a tool call when
the model emits the right structured tokens. Our SFT model wasn't trained on
tool-call syntax; it just speaks once per second. To get fixed-cadence per-second
rollouts without re-training the model on tool-call format, we register this
parser as ``proactvl_always_call`` and route verl's
``rollout.multi_turn.format`` to it. After every assistant generation the
parser unconditionally returns one synthetic ``online_video_provider`` call,
which makes verl dispatch the provider to fetch the next 1 sec of video.

Arguments come empty: the provider receives question_id through the
``execute_kwargs`` in ``agent_data.tools_kwargs`` and reads the turn index from
``agent_data.assistant_turns`` (see ``rl/tools/proactvl_online_video_provider.py``).

This mirrors MMDuet2's ``ProvideOnlineVideoFunctionCallParser`` mechanism
(https://github.com/yellow-binary-tree/MMDuet2/blob/main/rl/verl/verl/tools/online_video_provider.py)
adapted to verl's newer AgentLoop API.
"""

from typing import Optional

from verl.experimental.agent_loop.tool_parser import FunctionCall, ToolParser
from verl.tools.schemas import OpenAIFunctionToolSchema
from verl.utils.rollout_trace import rollout_trace_op


@ToolParser.register("proactvl_always_call")
class ProactvlAlwaysCallParser(ToolParser):
    @rollout_trace_op
    async def extract_tool_calls(
        self,
        responses_ids: list[int],
        tools: Optional[list[OpenAIFunctionToolSchema]] = None,
    ) -> tuple[str, list[FunctionCall]]:
        text = self.tokenizer.decode(responses_ids, skip_special_tokens=True)
        call = FunctionCall(name="online_video_provider", arguments="{}")
        return text, [call]
