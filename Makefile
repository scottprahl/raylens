# Minimal makefile for Sphinx documentation
#

# You can set these variables from the command line, and also
# from the environment for the first two.
SPHINXOPTS    ?=
SPHINXBUILD   ?= sphinx-build
SOURCEDIR     = docs
BUILDDIR      = docs/_build

# Put it first so that "make" without argument is like "make help".
%:
	@echo "build targets for make are html, clean, check, rcheck"

# Catch-all target: route all unknown targets to Sphinx using the new
# "make mode" option.  $(O) is meant as a shortcut for $(SPHINXOPTS).
html: Makefile
	@$(SPHINXBUILD) -M html "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

clean:
	rm -rf docs/_build/*
	rm -rf docs/_build/.buildinfo
	rm -rf docs/_build/.doctrees/
	rm -rf docs/api
	rm -rf raylens/__pycache__
	rm -rf raylens/*.pyc
	rm -rf raylens.egg-info
	rm -rf dist
	
check:
	-pylint raylens/ray.py
	-pydocstyle raylens/ray.py
	-pylint raylens/surface.py
	-pydocstyle raylens/surface.py
	-pylint raylens/mirror.py
	-pydocstyle raylens/mirror.py
	-pylint raylens/thin.py
	-pydocstyle raylens/thin.py
	-pylint raylens/thick.py
	-pydocstyle raylens/thick.py

rcheck:
	make clean
	make check
	touch docs/*ipynb
	touch docs/*rst
	make html
	check-manifest
	pyroma -d .

.PHONY: clean realclean rcheck html