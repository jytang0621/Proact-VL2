#!/usr/bin/env python
"""Check the Proact-VL2 environment: pinned torch / torchcodec / SGLang
versions, qwen-vl-utils, CUDA, and the Proact-VL2 SGLang video-frames and
Qwen-VL RoPE patches (the register / io_struct shims are not checked here).

Run by scripts/install_env.sh; can also be run on its own."""
from __future__ import annotations

import importlib.util
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from proactvl.infer.sglang_video_client import (  # noqa: E402
    EXPECTED_SGLANG_VERSION,
    verify_sglang_runtime,
)


def _require_version(package: str, expected_prefix: str) -> str:
    try:
        installed = version(package)
    except PackageNotFoundError as exc:
        raise RuntimeError(f"required package is not installed: {package}") from exc
    if not installed.startswith(expected_prefix):
        raise RuntimeError(
            f"{package} version must start with {expected_prefix!r}, got {installed!r}"
        )
    return installed


def main() -> int:
    torch_version = _require_version("torch", "2.8.0")
    torchcodec_version = _require_version("torchcodec", "0.6.")

    if importlib.util.find_spec("qwen_vl_utils") is None:
        raise RuntimeError("required package is not installed: qwen-vl-utils")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this environment")
    root = verify_sglang_runtime()
    print(
        "[verify_env] OK "
        f"torch={torch_version} torchcodec={torchcodec_version} "
        f"sglang={EXPECTED_SGLANG_VERSION} cuda={torch.version.cuda} root={root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
