IGNORE_INDEX = -100
DEFAULT_SILENCE_TEXT = "[SILENT]"
# Appended to spoken lines that do not end in '.', '!' or '?' (SFT targets and
# inference prompts).
ACTIVE_EOS_TOKEN = " ..."

DEFAULT_IM_START_TOKEN = "<|im_start|>"
DEFAULT_IM_END_TOKEN = "<|im_end|>"
DEFAULT_SYSTEM_ROLE_TOKEN = "system"
DEFAULT_USER_ROLE_TOKEN = "user"
DEFAULT_ASSISTANT_ROLE_TOKEN = "assistant"

# Video pixel budget of SFT training and qwen_vl_utils-decoded evaluation:
# each frame gets at least MIN_PIXELS and at most
# min(MAX_PIXELS, MAX_VIDEO_PIXELS // clip_seconds) pixels.
MIN_PIXELS = 128 * 28 * 28
MAX_PIXELS = 270 * 28 * 28
MAX_VIDEO_PIXELS = 36 * 270 * 28 * 28
