# Minimal makefile for Sphinx documentation
#

# You can set these variables from the command line, and also
# from the environment for the first two.
SPHINXOPTS    ?=
SPHINXBUILD   ?= sphinx-build
SOURCEDIR     = .
BUILDDIR      = _build

# Put it first so that "make" without argument is like "make help".
help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help Makefile

# Catch-all target: route all unknown targets to Sphinx using the new
# "make mode" option.  $(O) is meant as a shortcut for $(SPHINXOPTS).
%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

clean:
	rm -rf _build api
	
check:
	-pylint raylens/ray.py
	-pep257 raylens/ray.py
	-pylint raylens/surface.py
	-pep257 raylens/surface.py
	-pylint raylens/mirror.py
	-pep257 raylens/mirror.py
	-pylint raylens/thin_lens.py
	-pep257 raylens/thin_lens.py
	-pylint raylens/thick_lens.py
	-pep257 raylens/thick_lens.py
	
