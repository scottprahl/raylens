PACKAGE         := raylens
GITHUB_USER     := scottprahl

# -------- venv config --------
PY_VERSION      ?= 3.12
VENV            ?= .venv
PY              := /opt/homebrew/opt/python@$(PY_VERSION)/bin/python$(PY_VERSION)
PYTHON          := $(VENV)/bin/python
PYPROJECT       := pyproject.toml

DOCS_DIR        := docs
HTML_DIR        := $(DOCS_DIR)/_build/html

ROOT            := $(abspath .)
OUT_ROOT        := $(ROOT)/_site
OUT_DIR         := $(OUT_ROOT)/$(PACKAGE)
STAGE_DIR       := $(ROOT)/.lite_src
DOIT_DB         := $(ROOT)/.jupyterlite.doit.db
LITE_CONFIG     := $(ROOT)/$(PACKAGE)/jupyter_lite_config.json

# --- GitHub Pages deploy config ---
PAGES_BRANCH    := gh-pages
WORKTREE        := .gh-pages
REMOTE          := origin

# --- server config (override on CLI if needed) ---
HOST            := 127.0.0.1
PORT            := 8000

PYTEST          := $(VENV)/bin/pytest
PYLINT          := $(VENV)/bin/pylint
SPHINX          := $(VENV)/bin/sphinx-build
RUFF            := $(VENV)/bin/ruff
BLACK           := $(VENV)/bin/black
CHECKMANIFEST   := $(VENV)/bin/check-manifest
PYROMA          := $(PYTHON) -m pyroma
RSTCHECK        := $(PYTHON) -m rstcheck
YAMLLINT        := $(PYTHON) -m yamllint

PYTEST_OPTS     := -q
SPHINX_OPTS     := -T -E -b html -d $(DOCS_DIR)/_build/doctrees -D language=en

.PHONY: help
help:
	@echo "Build Targets:"
	@echo "  dist           - Build sdist+wheel locally"
	@echo "  html           - Build Sphinx HTML documentation"
	@echo "  lab            - Start jupyterlab"
	@echo "  readme         - Generate README quick-start images"
	@echo "  venv           - Create/provision the virtual environment ($(VENV))"
	@echo ""
	@echo "Test Targets:"
	@echo "  test           - Run pytest on python files"
	@echo "  note-test      - Test all notebooks for errors"
	@echo ""
	@echo "Packaging Targets:"
	@echo "  rcheck         - Distribution release checks"
	@echo "  manifest-check - Validate MANIFEST"
	@echo "  pylint-check   - Run pylint checks"
	@echo "  pyroma-check   - Validate overall packaging"
	@echo "  black-check    - Check formatting with black"
	@echo "  rst-check      - Validate all RST files"
	@echo "  ruff-check     - Lint all .py files"
	@echo "  yaml-check     - Validate YAML files"
	@echo ""
	@echo "JupyterLite Targets:"
	@echo "  lite           - Build JupyterLite site into $(OUT_DIR)"
	@echo "  lite-serve     - Serve $(OUT_DIR) at http://$(HOST):$(PORT)"
	@echo "  lite-deploy    - Deploy to GitHub Pages branch"
	@echo ""
	@echo "Clean Targets:"
	@echo "  clean          - Remove build caches and docs output"
	@echo "  lite-clean     - Remove JupyterLite outputs"
	@echo "  realclean      - clean + remove $(VENV)"

# venv bootstrap
$(VENV)/.ready: Makefile $(PYPROJECT)
	@echo "==> Ensuring venv at $(VENV) using $(PY)"
	@if [ ! -x "$(PY)" ]; then \
		echo "ERROR: Homebrew Python $(PY_VERSION) not found at $(PY)"; \
		echo "Try: brew install python@$(PY_VERSION)"; \
		exit 1; \
	fi
	@if [ ! -d "$(VENV)" ]; then \
		"$(PY)" -m venv "$(VENV)"; \
	fi
	@$(PYTHON) -m pip -q install --upgrade pip wheel
	@echo "==> Installing raylens + dev extras"
	@$(PYTHON) -m pip install -e ".[dev,docs,lite]"
	@touch "$(VENV)/.ready"
	@echo "venv ready"

.PHONY: venv
venv: $(VENV)/.ready
	@:

.PHONY: dist
dist: venv
	$(PYTHON) -m build

.PHONY: readme
readme: venv
	PYTHONPATH=. $(PYTHON) docs/images/make_readme_images.py

.PHONY: lab
lab: venv
	$(PYTHON) -m jupyter lab

.PHONY: test
test: venv
	$(PYTEST) $(PYTEST_OPTS) tests --ignore=tests/test_all_notebooks.py

.PHONY: note-test
note-test: venv
	$(PYTEST) --verbose tests/test_all_notebooks.py
	@echo "Notebook check complete"

.PHONY: html
html: venv
	@mkdir -p "$(HTML_DIR)"
	$(SPHINX) $(SPHINX_OPTS) "$(DOCS_DIR)" "$(HTML_DIR)"
	@command -v open >/dev/null 2>&1 && open "$(HTML_DIR)/index.html" || true

.PHONY: pylint-check
pylint-check: venv
	-@$(PYLINT) raylens/__init__.py
	-@$(PYLINT) raylens/layout.py
	-@$(PYLINT) raylens/mirror.py
	-@$(PYLINT) raylens/ray.py
	-@$(PYLINT) raylens/raytrace1.py
	-@$(PYLINT) raylens/surface.py
	-@$(PYLINT) raylens/thick.py
	-@$(PYLINT) raylens/thick_mirror.py
	-@$(PYLINT) raylens/thin.py
	-@$(PYLINT) raylens/two_lenses.py
	-@$(PYLINT) tests/test_surface.py
	-@$(PYLINT) tests/test_all_notebooks.py
	-@$(PYLINT) docs/conf.py
	-@$(PYLINT) .github/scripts/update_citation.py

.PHONY: yaml-check
yaml-check: venv
	-@$(YAMLLINT) .github/workflows/citation.yaml
	-@$(YAMLLINT) .github/workflows/pypi.yaml
	-@$(YAMLLINT) .github/workflows/test.yaml

.PHONY: rst-check
rst-check: venv
	-@$(RSTCHECK) README.rst
	-@$(RSTCHECK) CHANGELOG.rst
	-@$(RSTCHECK) $(DOCS_DIR)/index.rst

.PHONY: ruff-check
ruff-check: venv
	$(RUFF) check

.PHONY: black-check
black-check: venv
	$(BLACK) --check .

.PHONY: manifest-check
manifest-check: venv
	$(CHECKMANIFEST)

.PHONY: pyroma-check
pyroma-check: venv
	$(PYROMA) -d .

.PHONY: rcheck
rcheck:
	@echo "Running all release checks..."
	@$(MAKE) realclean
	@$(MAKE) ruff-check
	@$(MAKE) black-check
	@$(MAKE) pylint-check
	@$(MAKE) rst-check
	@$(MAKE) manifest-check
	@$(MAKE) pyroma-check
	@$(MAKE) html
	@$(MAKE) lite
	@$(MAKE) dist
	@$(MAKE) test
	@$(MAKE) note-test
	@echo "Release checks complete"

.PHONY: lite
lite: venv $(LITE_CONFIG)
	@echo "==> Building package wheel for Pyodide"
	@$(PYTHON) -m build

	@echo "==> Checking for .gh-pages worktree"
	@if [ -d "$(WORKTREE)" ]; then \
		echo "    Found .gh-pages worktree, removing..."; \
		git worktree remove "$(WORKTREE)" --force 2>/dev/null || true; \
		git worktree prune; \
		rm -rf "$(WORKTREE)"; \
		echo "    Removed"; \
	else \
		echo "    No .gh-pages worktree found"; \
	fi

	@echo "==> Cleaning previous builds"
	@/bin/rm -rf "$(OUT_ROOT)"
	@/bin/rm -rf "$(DOIT_DB)"
	@/bin/rm -rf ".doit.db"
	@/bin/rm -rf ".jupyterlite.doit.db.db"

	@echo "==> Staging notebooks from docs -> $(STAGE_DIR)"
	@/bin/rm -rf "$(STAGE_DIR)"; mkdir -p "$(STAGE_DIR)"
	@if ls docs/*.ipynb 1> /dev/null 2>&1; then \
		/bin/cp docs/*.ipynb "$(STAGE_DIR)"; \
		/bin/rm -f "$(STAGE_DIR)"/x_*.ipynb; \
		echo "==> Clearing outputs from staged notebooks"; \
		"$(PYTHON)" -m jupyter nbconvert --clear-output --inplace "$(STAGE_DIR)"/*.ipynb; \
	else \
		echo "WARNING: No notebooks found in docs/"; \
	fi

	@echo "==> Building JupyterLite"
	@"$(PYTHON)" -m jupyter lite build \
		--config="$(LITE_CONFIG)" \
		--contents="$(STAGE_DIR)" \
		--output-dir="$(OUT_DIR)"

	@echo "==> Adding .nojekyll for GitHub Pages"
	@touch "$(OUT_DIR)/.nojekyll"
	@echo "Build complete -> $(OUT_DIR)"

.PHONY: lite-serve
lite-serve: venv
	@test -d "$(OUT_DIR)" || { echo "run 'make lite' first"; exit 1; }
	@echo "Serving at"
	@echo "   http://$(HOST):$(PORT)/$(PACKAGE)/?disableCache=1"
	@echo ""
	"$(PYTHON)" -m http.server -d "$(OUT_ROOT)" --bind $(HOST) $(PORT)

.PHONY: lite-deploy
lite-deploy:
	@echo "==> Sanity check"
	@test -d "$(OUT_DIR)" || { echo "Run 'make lite' first"; exit 1; }

	@echo "==> Ensure $(PAGES_BRANCH) branch exists"
	@if ! git show-ref --verify --quiet refs/heads/$(PAGES_BRANCH); then \
	  CURRENT=$$(git branch --show-current); \
	  git switch --orphan $(PAGES_BRANCH); \
	  git commit --allow-empty -m "Initialize $(PAGES_BRANCH)"; \
	  git switch $$CURRENT; \
	fi

	@echo "==> Setup deployment worktree"
	@git worktree remove "$(WORKTREE)" --force 2>/dev/null || true
	@git worktree prune || true
	@rm -rf "$(WORKTREE)"
	@git worktree add "$(WORKTREE)" "$(PAGES_BRANCH)"
	@git -C "$(WORKTREE)" pull "$(REMOTE)" "$(PAGES_BRANCH)" 2>/dev/null || true

	@echo "==> Deploy $(OUT_DIR) -> $(WORKTREE)"
	@rsync -a --delete --exclude ".git*" "$(OUT_DIR)/" "$(WORKTREE)/"
	@touch "$(WORKTREE)/.nojekyll"
	@date -u +"%Y-%m-%d %H:%M:%S UTC" > "$(WORKTREE)/.pages-ping"

	@echo "==> Commit and push"
	@cd "$(WORKTREE)" && \
	  git add -A && \
	  if git diff --cached --quiet; then \
	    echo "No changes to deploy"; \
	  else \
	    git commit -m "Deploy JupyterLite ($$(date -u +%Y-%m-%dT%H:%M:%SZ))" && \
	    git push "$(REMOTE)" "$(PAGES_BRANCH)"; \
	  fi

	@echo "Done. GitHub Pages update pushed."

.PHONY: lite-clean
lite-clean:
	@rm -rf "$(OUT_ROOT)" "$(STAGE_DIR)" "$(DOIT_DB)" ".doit.db" ".jupyterlite.doit.db.db"

.PHONY: clean
clean:
	rm -rf .pytest_cache .ruff_cache .cache
	rm -rf _build _static
	rm -rf docs/_build docs/api docs/.ipynb_checkpoints
	rm -rf raylens/__pycache__ raylens/*.pyc
	rm -rf *.egg-info dist build
	rm -rf $(OUT_ROOT) $(STAGE_DIR) $(DOIT_DB) .doit.db .jupyterlite.doit.db.db

.PHONY: realclean
realclean: clean
	rm -rf $(VENV)
	rm -rf $(WORKTREE)
