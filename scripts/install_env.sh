#!/usr/bin/env bash
# Install the dependencies of every Proact-VL2 stage (data pipeline, SFT, RL,
# evaluation) into the active conda environment, install rl/verl in editable
# mode, and patch the installed SGLang with the scripts in
# rl/recipe/proactive/changes/.
#
# Usage:
#   conda create -n proactvl2 python=3.10 -y
#   conda activate proactvl2
#   bash scripts/install_env.sh
#
# Every package is pinned. Versions that sglang 0.5.5.post3 and vllm 0.10.2
# leave open are the PyPI releases current when this stack was assembled
# (May 2026).
#
# Environment overrides: the *_SPEC / *_URL / *_PIP_FLAGS package pins defined
# below, and the pip retry settings PIP_CMD_RETRIES / PIP_DEFAULT_TIMEOUT /
# PIP_RETRIES.
set -euo pipefail

if [[ $# -gt 0 ]]; then
    echo "[install_env] takes no arguments; configure it with environment variables (see the header)." >&2
    exit 1
fi

TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"
TORCH_SPEC="${TORCH_SPEC:-torch==2.8.0}"
TORCHVISION_SPEC="${TORCHVISION_SPEC:-torchvision==0.23.0}"
TORCHAUDIO_SPEC="${TORCHAUDIO_SPEC:-torchaudio==2.8.0}"

SGLANG_PIP_FLAGS="${SGLANG_PIP_FLAGS---no-deps}"
SGLANG_SPEC="${SGLANG_SPEC:-sglang==0.5.5.post3}"
SGL_KERNEL_SPEC="${SGL_KERNEL_SPEC-sgl-kernel==0.3.17.post1}"
FLASHINFER_SPEC="${FLASHINFER_SPEC-flashinfer-python==0.5.2}"
FLASHINFER_CUBIN_SPEC="${FLASHINFER_CUBIN_SPEC-flashinfer-cubin==0.5.2}"
XGRAMMAR_SPEC="${XGRAMMAR_SPEC-xgrammar==0.1.25}"

VLLM_PIP_FLAGS="${VLLM_PIP_FLAGS---no-deps}"
VLLM_SPEC="${VLLM_SPEC:-vllm==0.10.2}"

TRANSFORMERS_SPEC="${TRANSFORMERS_SPEC:-transformers[hf_xet]==4.57.1}"
TOKENIZERS_SPEC="${TOKENIZERS_SPEC-tokenizers==0.22.2}"

FLASH_ATTN_WHL_URL="${FLASH_ATTN_WHL_URL:-https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl}"
FLASH_ATTN_PIP_SPEC="${FLASH_ATTN_PIP_SPEC:-flash-attn==2.8.3}"

echo "[install_env] stack pins:"
echo "    torch        = $TORCH_SPEC ($TORCH_INDEX_URL)"
echo "    sglang       = $SGLANG_SPEC [flags: ${SGLANG_PIP_FLAGS:-<none>}]"
echo "    sgl-kernel   = ${SGL_KERNEL_SPEC:-<resolved by sglang>}"
echo "    flashinfer   = ${FLASHINFER_SPEC:-<resolved by sglang>}"
echo "    vllm         = $VLLM_SPEC [flags: ${VLLM_PIP_FLAGS:-<none>}]"
echo "    transformers = $TRANSFORMERS_SPEC"
echo "    tokenizers   = ${TOKENIZERS_SPEC:-<resolved by transformers>}"

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERL_DIR="$PROJECT_ROOT/rl/verl"

if [[ ! -d "$VERL_DIR" ]]; then
    echo "[install_env] expected verl source at $VERL_DIR" >&2
    exit 1
fi

if [[ -z "${CONDA_PREFIX:-}" || "${CONDA_DEFAULT_ENV:-}" == "base" ]]; then
    echo "[install_env] activate a dedicated conda environment first:" >&2
    echo "    conda create -n proactvl2 python=3.10 -y && conda activate proactvl2" >&2
    exit 1
fi
PY_VER="$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if [[ "$PY_VER" != "3.10" ]]; then
    echo "[install_env] the pinned stack needs Python 3.10, but the active environment has $PY_VER" >&2
    exit 1
fi
echo "[install_env] installing into $CONDA_PREFIX"

python -m pip install "pip==26.1.1" "wheel==0.47.0" "setuptools==79.0.1"

export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"
export PIP_RETRIES="${PIP_RETRIES:-10}"
pip_install() {
    local tries=0 max="${PIP_CMD_RETRIES:-4}"
    until pip install "$@"; do
        tries=$((tries + 1))
        if [[ "$tries" -ge "$max" ]]; then
            echo "[install_env] pip install failed after $max attempts: $*" >&2
            return 1
        fi
        echo "[install_env] pip install failed (attempt $tries/$max); retrying in 15s..." >&2
        sleep 15
    done
}

echo "[install_env] installing $TORCH_SPEC / $TORCHVISION_SPEC / $TORCHAUDIO_SPEC"
pip_install --no-cache-dir \
    "$TORCH_SPEC" "$TORCHVISION_SPEC" "$TORCHAUDIO_SPEC" \
    --index-url "$TORCH_INDEX_URL"

echo "[install_env] installing $SGLANG_SPEC"
sglang_pkgs=("$SGLANG_SPEC")
[[ -n "$SGL_KERNEL_SPEC" ]]       && sglang_pkgs+=("$SGL_KERNEL_SPEC")
[[ -n "$FLASHINFER_SPEC" ]]       && sglang_pkgs+=("$FLASHINFER_SPEC")
[[ -n "$FLASHINFER_CUBIN_SPEC" ]] && sglang_pkgs+=("$FLASHINFER_CUBIN_SPEC")
[[ -n "$XGRAMMAR_SPEC" ]]         && sglang_pkgs+=("$XGRAMMAR_SPEC")
pip_install --no-cache-dir $SGLANG_PIP_FLAGS "${sglang_pkgs[@]}"
pip_install --no-cache-dir torch-memory-saver==0.0.9

# The rollout runs on SGLang, but verl's SGLang replica imports vllm when it is
# installed (and substitutes a stub otherwise), so it stays in the pinned stack
# to match the tested environment. The import check below treats it as optional.
echo "[install_env] installing $VLLM_SPEC"
pip_install --no-cache-dir $VLLM_PIP_FLAGS "$VLLM_SPEC"

echo "[install_env] installing core training deps"
pip_install --no-cache-dir \
    "tensordict==0.10.0" \
    "accelerate==1.7.0" \
    "datasets==4.0.0" \
    "peft==0.15.2" \
    "hf-transfer==0.1.9" \
    "huggingface-hub==0.34.4" \
    "numpy==1.26.4" \
    "pyarrow==20.0.0" \
    "pandas==2.3.0" \
    "ray[default]==2.48.0" \
    "click==8.1.8" \
    "codetiming==1.4.0" \
    "hydra-core==1.3.2" \
    "omegaconf==2.3.0" \
    "qwen-vl-utils==0.0.14" \
    "wandb==0.20.1" \
    "dill==0.3.8" \
    "pybind11==3.0.0" \
    "liger-kernel==0.8.0" \
    "tensorboard==2.19.0" \
    "torchdata==0.11.0" \
    "einops==0.8.1" \
    "decord==0.6.0" \
    "deepspeed==0.18.9" \
    "opencv-python-headless==4.11.0.86" \
    "pillow==11.2.1" \
    "openai==1.99.9" \
    "tiktoken==0.11.0" \
    "fastapi==0.115.12" \
    "uvicorn==0.34.2" \
    "pydantic==2.11.7" \
    "grpcio==1.74.0" \
    "nvidia-ml-py==12.575.51" \
    "pynvml==12.0.0"

echo "[install_env] installing $TRANSFORMERS_SPEC"
tf_pkgs=("$TRANSFORMERS_SPEC")
[[ -n "$TOKENIZERS_SPEC" ]] && tf_pkgs+=("$TOKENIZERS_SPEC")
pip_install --no-cache-dir "${tf_pkgs[@]}"

echo "[install_env] installing sglang/vllm runtime deps"
pip_install --no-cache-dir \
    "pybase64==1.4.3" \
    "msgspec==0.21.1" \
    "pyzmq==27.1.0" \
    "scipy==1.15.3" \
    "sentencepiece==0.2.1" \
    "interegular==0.3.3" \
    "partial_json_parser==0.2.1.1.post7" \
    "python-multipart==0.0.28" \
    "cuda-python==12.9.6" \
    "gguf==0.19.0" \
    "ninja==1.13.0" \
    "soundfile==0.13.1" \
    "uvloop==0.21.0" \
    "ipython==8.39.0" \
    "tabulate==0.10.0" \
    "blake3==1.0.8" \
    "cachetools==7.1.1" \
    "lark==1.2.2" \
    "loguru==0.7.3" \
    "py-cpuinfo==9.0.0" \
    "python-json-logger==4.1.0" \
    "watchfiles==1.1.1" \
    "build==1.5.0" \
    "modelscope==1.36.3"

echo "[install_env] installing sglang/vllm runtime deps (strict-pinned, no-deps)"
pip_install --no-cache-dir --no-deps \
    "outlines==0.1.11" \
    "timm==1.0.16" \
    "torchao==0.9.0" \
    "llguidance==0.7.30" \
    "blobfile==3.0.0" \
    "nvidia-cutlass-dsl==4.2.1" \
    "openai-harmony==0.0.4" \
    "compressed-tensors==0.11.0" \
    "lm-format-enforcer==0.11.3" \
    "mistral_common==1.11.2" \
    "prometheus-fastapi-instrumentator==7.1.0" \
    "depyf==0.19.0" \
    "numba==0.61.2" \
    "grpcio-health-checking==1.74.0" \
    "grpcio-reflection==1.74.0" \
    "grpcio-tools==1.74.0" \
    "nvidia-cudnn-frontend==1.23.0" \
    "apache-tvm-ffi==0.1.11"

echo "[install_env] installing av (binary-only)"
pip_install --no-cache-dir --only-binary=:all: "av==14.2.0"

echo "[install_env] installing torchcodec 0.6.0 and ffmpeg 5.1.2 (video decoding for SFT and evaluation)"
pip_install --no-cache-dir --no-deps "torchcodec==0.6.0"
conda install -y -p "$CONDA_PREFIX" -c conda-forge 'ffmpeg=5.1.2'

echo "[install_env] installing flash-attn from $FLASH_ATTN_WHL_URL"
# Import-check the prebuilt wheel too: a wheel built for another C++ ABI
# installs fine but fails to import with an undefined symbol.
if ! { pip_install --no-cache-dir "$FLASH_ATTN_WHL_URL" && python -c "import flash_attn" ; }; then
    echo "[install_env] prebuilt wheel failed to install or import; trying source build (slow)"
    python -m pip uninstall -y flash-attn >/dev/null 2>&1 || true
    if ! pip_install --no-cache-dir --no-build-isolation "$FLASH_ATTN_PIP_SPEC"; then
        echo "[install_env] WARNING: flash-attn install failed." >&2
        echo "[install_env] WARNING: continuing WITHOUT flash-attn -- run RL with" >&2
        echo "[install_env] WARNING: ACTOR_ATTN_IMPL=sdpa and SFT with --attn_implementation sdpa." >&2
    fi
fi

echo "[install_env] installing verl in editable mode from $VERL_DIR"
pip_install --no-cache-dir --no-deps -e "$VERL_DIR"

echo "[install_env] appending nvidia CUDA wheel libs to LD_LIBRARY_PATH (additive fallback)"
_CUDA_WHEEL_LIBS="$(python - <<'PY'
import os, glob, site
sps = list(site.getsitepackages())
try:
    sps.append(site.getusersitepackages())
except Exception:
    pass
sps = [p for p in dict.fromkeys(sps) if os.path.isdir(p)]
dirs = set()
# Primary: every lib dir under the nvidia* pip-wheel namespace(s)
# (e.g. nvidia/cuda_nvrtc/lib).
for sp in sps:
    for so in glob.glob(os.path.join(sp, "nvidia*", "**", "*.so*"), recursive=True):
        dirs.add(os.path.dirname(so))
# Safety net (layout-agnostic): one walk to locate the exact CUDA sonames a
# bare-dlopen consumer needs, wherever a wheel actually placed them.
NEED = ("libnvrtc.so", "libnvrtc-builtins.so", "libcudart.so", "libcublas.so",
        "libcublasLt.so", "libnvJitLink.so", "libcudnn.so")
for sp in sps:
    for root, _dirs, files in os.walk(sp):
        if any(f.startswith(NEED) for f in files):
            dirs.add(root)
print(":".join(sorted(dirs)))
PY
)" || _CUDA_WHEEL_LIBS=""
if [[ -n "$_CUDA_WHEEL_LIBS" ]]; then
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}${_CUDA_WHEEL_LIBS}"
    _ACT_D="$CONDA_PREFIX/etc/conda/activate.d"
    mkdir -p "$_ACT_D"
    {
        echo "# Added by install_env.sh: append torch's nvidia-* CUDA wheel libs to"
        echo "# the loader path (system CUDA stays first) so bare-dlopen consumers"
        echo "# (e.g. sgl-kernel) resolve any soname the system install lacks."
        echo "# Regenerated on every rebuild."
        echo "export LD_LIBRARY_PATH=\"\${LD_LIBRARY_PATH:+\${LD_LIBRARY_PATH}:}${_CUDA_WHEEL_LIBS}\""
    } > "$_ACT_D/zzz_proactvl_cuda_ldpath.sh"
    echo "  LD_LIBRARY_PATH += $_CUDA_WHEEL_LIBS"
    echo "  persisted to $_ACT_D/zzz_proactvl_cuda_ldpath.sh"
else
    echo "  no site-packages/nvidia/*.so found; skipping (matched cu12 stack resolves its own libs)"
fi

# The patches below edit sglang source by pattern and were written against
# sglang 0.5.5.post3; proactvl/infer/sglang_video_client.py also refuses any
# other version at run time, so fail here rather than half-patch another one.
_SGLANG_INSTALLED="$(python -c 'from importlib.metadata import version; print(version("sglang"))')"
if [[ "$_SGLANG_INSTALLED" != "0.5.5.post3" ]]; then
    echo "[install_env] the sglang patches need sglang==0.5.5.post3, but $_SGLANG_INSTALLED is installed" \
        "(SGLANG_SPEC=$SGLANG_SPEC); other versions are not supported" >&2
    exit 1
fi

echo "[install_env] installing sglang configs register-idempotency shim"
python "$PROJECT_ROOT/rl/recipe/proactive/changes/sglang_register_shim.py"

echo "[install_env] installing sglang.srt.managers.io_struct shims"
python "$PROJECT_ROOT/rl/recipe/proactive/changes/sglang_io_struct_shim.py"
python -c "from sglang.srt.managers.io_struct import ContinueGenerationReqInput, PauseGenerationReqInput; print('  io_struct shim ok')"

echo "[install_env] patching sglang Qwen-VL processor for pre-decoded video frames"
python "$PROJECT_ROOT/rl/recipe/proactive/changes/sglang_video_frames.py"

echo "[install_env] patching sglang get_rope_index for Qwen-VL *_text model types"
python "$PROJECT_ROOT/rl/recipe/proactive/changes/sglang_rope_qwen_vl_text.py"

echo "[install_env] re-pinning click==8.1.8 (ray CLI needs <8.2; runs last so nothing re-upgrades it)"
pip_install --no-cache-dir --force-reinstall --no-deps "click==8.1.8"
python -c "import click; print('  click', click.__version__)"

echo "[install_env] running import sanity check"
python - <<'PY'
import importlib, os, sys
mods = [
    "torch", "torchvision", "transformers", "accelerate", "datasets",
    "peft", "ray", "hydra", "tensordict", "wandb", "verl",
    "sglang", "flashinfer",
    "decord", "av", "qwen_vl_utils", "liger_kernel",
    "loguru", "deepspeed", "pandas", "pyarrow",
]
optional = ["vllm", "flash_attn"]
bad = []
for m in mods:
    try:
        importlib.import_module(m)
        print(f"  ok  {m}")
    except Exception as e:
        bad.append((m, e))
        print(f"  FAIL {m}: {e}")
for m in optional:
    try:
        importlib.import_module(m)
        print(f"  ok  {m} (optional)")
    except Exception as e:
        print(f"  warn {m} (optional): {e}")
try:
    from ray.scripts.scripts import main as _ray_cli_main  # noqa: F401
    print("  ok  ray.scripts.scripts (ray CLI / click deepcopy)")
except Exception as e:
    bad.append(("ray.scripts.scripts (needs click<8.2)", e))
    print(f"  FAIL ray.scripts.scripts (click too new for ray CLI?): {e}")
try:
    from verl.experimental.reward_loop import migrate_legacy_reward_impl  # noqa: F401
    print("  ok  verl.experimental.reward_loop")
except Exception as e:
    bad.append(("verl.experimental.reward_loop", e))
    print(f"  FAIL verl.experimental.reward_loop: {e}")
import torch
print(f"torch={torch.__version__} cuda_avail={torch.cuda.is_available()} "
      f"cuda={torch.version.cuda} device_count={torch.cuda.device_count()}")
sys.exit(1 if bad else 0)
PY

echo "[install_env] checking pinned versions, CUDA, and the SGLang patches"
python "$PROJECT_ROOT/scripts/verify_env.py"

echo
echo "[install_env] DONE."
