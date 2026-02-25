PACKAGE         := raylens
GITHUB_USER     := scottprahl

# -------- uv config --------
PY_VERSION      ?= 3.14
UV              ?= uv
RUN             := $(UV) run --extra dev
RUN_DOCS        := $(UV) run --extra docs
RUN_LITE        := $(UV) run --extra lite
PYPROJECT       := pyproject.toml
RM              ?= rm -f
RMR             ?= rm -rf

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

PYTEST_OPTS     :=
SPHINX_OPTS     := -T -E -b html -d $(DOCS_DIR)/_build/doctrees -D language=en

PYLINT_TARGETS  := raylens/*.py tests/*.py docs/conf.py .github/scripts/update_citation.py
YAML_TARGETS    := .github/workflows/*.yaml .readthedocs.yaml
RST_TARGETS     := README.rst CHANGELOG.rst $(DOCS_DIR)/index.rst

.PHONY: help
help:
	@echo "Build Targets:"
	@echo "  sync           - Create/update uv environment for all extras"
	@echo "  dist           - Build sdist+wheel locally"
	@echo "  html           - Build Sphinx HTML documentation"
	@echo "  lab            - Start jupyterlab"
	@echo "  readme         - Generate README quick-start images"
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
	@echo "  realclean      - clean + remove .venv/worktree/uv.lock"

.PHONY: sync
sync:
	$(UV) sync --python $(PY_VERSION) --extra dev --extra docs --extra lite

.PHONY: dist
dist:
	$(RUN) python -m build

.PHONY: readme
readme:
	PYTHONPATH=. $(RUN) python docs/images/make_readme_images.py

.PHONY: lab
lab:
	$(RUN) jupyter lab

.PHONY: test
test:
	$(RUN) pytest $(PYTEST_OPTS) tests --ignore=tests/test_all_notebooks.py

.PHONY: note-test
note-test:
	$(RUN) pytest --verbose tests/test_all_notebooks.py

.PHONY: html
html:
	@mkdir -p "$(HTML_DIR)"
	$(RUN_DOCS) sphinx-build $(SPHINX_OPTS) "$(DOCS_DIR)" "$(HTML_DIR)"
	@command -v open >/dev/null 2>&1 && open "$(HTML_DIR)/index.html" || true

.PHONY: pylint-check
pylint-check:
	-@$(RUN) pylint $(PYLINT_TARGETS)

.PHONY: yaml-check
yaml-check:
	-@$(RUN) yamllint $(YAML_TARGETS)

.PHONY: rst-check
rst-check:
	-@$(RUN) rstcheck $(RST_TARGETS)

.PHONY: ruff-check
ruff-check:
	$(RUN) ruff check

.PHONY: black-check
black-check:
	$(RUN) black --check .

.PHONY: manifest-check
manifest-check:
	$(RUN) check-manifest

.PHONY: pyroma-check
pyroma-check:
	$(RUN) pyroma -d .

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
lite: lite-clean dist $(LITE_CONFIG)
	@echo "==> Staging notebooks from docs -> $(STAGE_DIR)"
	@$(RMR) "$(STAGE_DIR)"
	@mkdir -p "$(STAGE_DIR)"
	cp $(NOTEBOOK_TARGETS) "$(STAGE_DIR)"
	$(RUN) jupyter nbconvert --clear-output --inplace "$(STAGE_DIR)"/*.ipynb; \

	@echo "==> Building JupyterLite"
	@$(RUN_LITE) jupyter lite build \
		--config="$(LITE_CONFIG)" \
		--contents="$(STAGE_DIR)" \
		--output-dir="$(OUT_DIR)"
	@touch "$(OUT_DIR)/.nojekyll"  # for github pages

.PHONY: lite-serve
lite-serve:
	@test -d "$(OUT_DIR)" || { echo "run 'make lite' first"; exit 1; }
	@echo "Serving at"
	@echo "   http://$(HOST):$(PORT)/$(PACKAGE)/?disableCache=1"
	@echo ""
	$(RUN_LITE) python -m http.server -d "$(OUT_ROOT)" --bind $(HOST) $(PORT)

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
	@$(RMR) "$(WORKTREE)"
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
	@$(RMR) .cache "$(OUT_ROOT)" "$(STAGE_DIR)" "$(DOIT_DB)"

.PHONY: clean
clean: lite-clean
	$(RMR) .DS_Store .pytest_cache .ruff_cache
	@find . -path './.git' -prune -o -name '__pycache__' -type d -exec $(RMR) {} +
	@find . -path './.git' -prune -o -name '.DS_Store' -type f -exec $(RM) {} +
	@find . -path './.git' -prune -o -name '.ipynb_checkpoints' -type d -prune -exec $(RMR) {} +
	@find . -path './.git' -prune -o -name '.pytest_cache' -type d -prune -exec $(RMR) {} +
	$(RMR) dist $(PACKAGE).egg-info
	$(RMR) docs/_build docs/api

.PHONY: realclean
realclean: clean
	$(RMR) .venv
	$(RMR) $(WORKTREE)
	$(RM) uv.lock
