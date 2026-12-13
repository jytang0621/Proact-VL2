"""Helpers shared by the scripts in this directory that patch the installed SGLang.

scripts/install_env.sh runs each script as ``python <script>``, so this module is
imported from the script's own directory.
"""
import ast
import importlib.util
import os


def sglang_file(*parts: str) -> str:
    """Path of ``parts`` inside the installed sglang package.

    The package is located without importing it, so a broken sglang import
    (which some of the patches fix) does not prevent patching.
    """
    spec = importlib.util.find_spec("sglang")
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError("sglang is not installed in this environment")
    base = list(spec.submodule_search_locations)[0]
    path = os.path.join(base, *parts)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{os.path.join(*parts)} not found under {base}")
    return path


def read_source(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def write_source(path: str, src: str) -> None:
    """Write ``src`` to ``path`` after checking that it parses as Python."""
    ast.parse(src, filename=path)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(src)
