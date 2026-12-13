#!/usr/bin/env python
"""Add the request types the vendored verl SGLang server imports to sglang.

verl's SGLang rollout server imports ``ContinueGenerationReqInput`` and
``PauseGenerationReqInput`` from ``sglang.srt.managers.io_struct``; sglang
0.5.5.post3 does not define them. This appends minimal dataclass definitions to
the installed ``io_struct.py``. Idempotent: skipped when the classes exist.

The shim only makes the import succeed. verl uses the classes in
``abort_all_requests`` / ``resume_generation``, which are called only by the
non-``naive`` checkpoint-engine backends (partial rollout); this recipe uses the
default ``naive`` backend, so they are never constructed. The definitions are
not a working implementation of pause/continue (for example,
``PauseGenerationReqInput`` has no ``mode`` field).
"""
from _sglang_patch import read_source, sglang_file, write_source

_SHIM = """

# --- shim added by install_env.sh (Proact-VL2 RL) ---
@dataclass
class ContinueGenerationReqInput(BaseReq):
    pass


@dataclass
class PauseGenerationReqInput(BaseReq):
    abort: bool = False
    in_place: bool = False
"""


def main() -> None:
    path = sglang_file("srt", "managers", "io_struct.py")
    src = read_source(path)
    if "class ContinueGenerationReqInput" in src:
        print("  shims already present, skipping")
        return
    write_source(path, src + _SHIM)
    print("  added ContinueGenerationReqInput + PauseGenerationReqInput")


if __name__ == "__main__":
    main()
