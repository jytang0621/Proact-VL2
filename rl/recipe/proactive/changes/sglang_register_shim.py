#!/usr/bin/env python
"""Patch installed sglang so its transformers ``register`` calls are idempotent.

``sglang.srt.configs`` registers its own config/processor classes with
transformers' Auto* mappings at import time. When transformers (4.57.1 here)
already knows one of these names, or the module is imported twice, the plain
``register`` call raises ``ValueError`` and the sglang import fails. The shim
injected at the top of ``sglang/srt/configs/__init__.py`` wraps
``CONFIG_MAPPING.register``, ``_LazyAutoMapping.register`` and the ``register``
methods of the Auto tokenizer/processor classes so a duplicate registration is
accepted (``exist_ok=True``) or skipped.

Written for sglang 0.5.5.post3 (the version pinned by scripts/install_env.sh).
Idempotent: skipped when the marker comment is already present.
"""
from _sglang_patch import read_source, sglang_file, write_source

MARKER = "# --- proactvl sglang<->transformers register compat shim ---"
SHIM = MARKER + '''
def _proactvl_patch_tf_register():
    import functools
    def _force(func):
        if getattr(func, "_proactvl_wrapped", False):
            return func
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            kwargs["exist_ok"] = True
            try:
                return func(*args, **kwargs)
            except TypeError:
                kwargs.pop("exist_ok", None)
                try:
                    return func(*args, **kwargs)
                except ValueError:
                    return None
            except ValueError:
                return None
        wrapper._proactvl_wrapped = True
        return wrapper
    try:
        import transformers
        from transformers.models.auto import configuration_auto as _ca
    except Exception:
        return
    try:
        _ca.CONFIG_MAPPING.register = _force(_ca.CONFIG_MAPPING.register)
    except Exception:
        pass
    try:
        from transformers.models.auto.auto_factory import _LazyAutoMapping
        if not getattr(_LazyAutoMapping.register, "_proactvl_wrapped", False):
            _LazyAutoMapping.register = _force(_LazyAutoMapping.register)
    except Exception:
        pass
    for _n in ("AutoTokenizer", "AutoImageProcessor", "AutoProcessor",
               "AutoFeatureExtractor", "AutoVideoProcessor"):
        try:
            _c = getattr(transformers, _n, None)
            if _c is not None and hasattr(_c, "register"):
                _c.register = _force(_c.register)
        except Exception:
            pass
try:
    _proactvl_patch_tf_register()
except Exception:
    pass
# --- end proactvl shim ---
'''


def _insert_at(lines: list[str]) -> int:
    """Index of the first line after the module docstring, leading comments
    and ``from __future__`` imports, where the shim can be inserted."""
    i, n = 0, len(lines)
    while i < n and (lines[i].lstrip().startswith("#") or lines[i].strip() == ""):
        i += 1
    if i < n:
        s = lines[i].lstrip()
        for q in ('"""', "'''"):
            if s.startswith(q):
                i += 1
                if q not in s[len(q):]:
                    while i < n and q not in lines[i]:
                        i += 1
                    if i < n:
                        i += 1
                break
    while i < n and (lines[i].lstrip().startswith("#") or lines[i].strip() == ""):
        i += 1
    j, last_future = i, i
    while j < n:
        s = lines[j].lstrip()
        if s.startswith("from __future__"):
            j += 1
            last_future = j
            continue
        if s.startswith("#") or s.strip() == "":
            j += 1
            continue
        break
    return last_future


def main() -> None:
    cfg_init = sglang_file("srt", "configs", "__init__.py")
    src = read_source(cfg_init)
    if MARKER in src:
        print("  shim already present, skipping")
        return
    lines = src.splitlines(keepends=True)
    idx = _insert_at(lines)
    block = SHIM
    if idx > 0 and not lines[idx - 1].endswith("\n"):
        block = "\n" + block
    write_source(cfg_init, "".join(lines[:idx]) + block + "".join(lines[idx:]))
    print(f"  injected register-idempotency shim into {cfg_init} at line {idx + 1}")


if __name__ == "__main__":
    main()
