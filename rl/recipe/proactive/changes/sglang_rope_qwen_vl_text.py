#!/usr/bin/env python
"""Patch installed sglang so ``MRotaryEmbedding.get_rope_index`` accepts the
``*_text`` model types of Qwen-VL language backbones.

transformers >= 4.57 gives the text sub-config of Qwen-VL models its own
``model_type`` (``qwen3_vl_text``, ``qwen2_5_vl_text``, ``qwen2_vl_text``),
while the top-level config keeps the base name (``qwen3_vl``, ...). sglang
0.5.5.post3's Qwen-VL processor forwards the model type it sees to
``MRotaryEmbedding.get_rope_index``, which only dispatches on the base names
and otherwise raises ``RuntimeError: Unimplemented model type``, aborting the
multimodal rollout request whenever the processor sees a ``*_text`` type.

The text sub-config uses the same multimodal RoPE layout as the base model, so
the patch appends a wrapper that strips a trailing ``_text`` from the
``model_type`` argument and calls the original ``get_rope_index``.

Idempotent (a marker in the file, plus a NameError guard at runtime). Run
after installing sglang (see scripts/install_env.sh). Optional positional argument:
path to the ``rotary_embedding.py`` to patch.
"""
import sys

from _sglang_patch import read_source, sglang_file, write_source

MARKER = "_PROACTVL_ORIG_GET_ROPE_INDEX"

_PATCH = '''

try:
    _PROACTVL_ORIG_GET_ROPE_INDEX
except NameError:
    _PROACTVL_ORIG_GET_ROPE_INDEX = MRotaryEmbedding.get_rope_index

    def _proactvl_get_rope_index(*args, **kwargs):
        _mt = kwargs.get("model_type", None)
        if isinstance(_mt, str) and _mt.endswith("_text"):
            kwargs["model_type"] = _mt[: -len("_text")]
        elif (
            "model_type" not in kwargs
            and len(args) > 4
            and isinstance(args[4], str)
            and args[4].endswith("_text")
        ):
            args = list(args)
            args[4] = args[4][: -len("_text")]
        return _PROACTVL_ORIG_GET_ROPE_INDEX(*args, **kwargs)

    MRotaryEmbedding.get_rope_index = staticmethod(_proactvl_get_rope_index)
'''


def patch_file(path: str) -> None:
    src = read_source(path)
    if MARKER in src:
        print(f"[sglang_rope_qwen_vl_text] already patched: {path}")
        return
    if "class MRotaryEmbedding" not in src:
        raise RuntimeError(f"`class MRotaryEmbedding` not found in {path}")
    if "def get_rope_index(" not in src:
        raise RuntimeError(f"`get_rope_index` not found in {path}")
    write_source(path, src + _PATCH)
    print(f"[sglang_rope_qwen_vl_text] patched {path}")


def main() -> None:
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = sglang_file("srt", "layers", "rotary_embedding.py")
    patch_file(path)


if __name__ == "__main__":
    main()
