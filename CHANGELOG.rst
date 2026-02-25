Changelog
=========

Unreleased ()
--------------
* switch the Makefile to a uv-based workflow and remove venv readiness/bootstrap wiring
* standardize cleanup and removal commands via shared ``$(RM)`` and ``$(RMR)`` variables
* raise Python policy to ``>=3.10`` and align CI/runtime defaults to 3.14 with test matrix coverage for 3.10 and 3.14
* update optional dependency ranges for docs and JupyterLite extras and use ``rstcheck[toml,sphinx]`` in dev tooling
* add explicit release-date stamping for versioned changelog headings

0.4.0 (2026-02-25)
-------------------
*   migrate package metadata and dependencies into pyproject.toml and remove legacy setup.py, setup.cfg, and requirements.txt files
*   adopt the miepython-style Makefile with venv-based workflows, JupyterLite build targets, and updated developer task commands
*   align GitHub Actions with miepython by updating PyPI publishing, replacing the legacy test workflow, and renaming citation automation
*   align Read the Docs builds with pyproject extras by adding .readthedocs.yaml and removing docs/requirements.txt
*   minimize sdist contents by simplifying MANIFEST.in and moving broad file exclusions into pyproject.toml check-manifest settings
*   remove obsolete repository files and legacy notebook copies from doc/ while keeping maintained notebooks under docs/
*   replace docs/conf.py with a miepython-style Sphinx configuration and include docs/_static/custom.css for notebook image rendering
*   improve API and test documentation with Google-style docstrings, ordered Args sections, and added missing module/function docstrings
*   remove inline pylint disable comments from source files and resolve related lint issues including dict literals, keyword-only args, and unused args
*   update notebook and source formatting/lint conformance across the repository to satisfy black, ruff, and pylint checks
