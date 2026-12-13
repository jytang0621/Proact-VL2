# verl (vendored subset)

This directory holds a subset of [verl](https://github.com/volcengine/verl), licensed under the
Apache License 2.0 ([LICENSE](LICENSE), [Notice.txt](Notice.txt)). `verl/models/` is taken from
commit `1625391` and everything else from commit `f2b1c98`. Modified files carry a notice in
their header; all changes are listed in [rl/changes/verl_patch.diff](../changes/verl_patch.diff).

It is installed in editable mode, without dependencies, by
`scripts/install_env.sh`, which also pins the dependency versions. The
dependencies and extras in `setup.py`, `pyproject.toml`, and `requirements.txt` are upstream's and
are not used by this project.
