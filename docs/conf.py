"""
Sphinx configuration for raylens documentation.

Uses:
- sphinx.ext.napoleon for Google-style docstrings
- nbsphinx for rendering Jupyter notebooks (pre-executed; no execution on RTD)
"""

from importlib.metadata import version as pkg_version

project = "raylens"
release = pkg_version(project)
version = release

root_doc = "index"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx_automodapi.automodapi",
    "nbsphinx",
]

napoleon_use_param = False
napoleon_use_rtype = False
numpydoc_show_class_members = False

exclude_patterns = [
    "_build",
    ".ipynb_checkpoints",
    "Untitled*.ipynb",
]

nbsphinx_execute = "never"
nbsphinx_allow_errors = False

html_theme = "sphinx_rtd_theme"
html_scaled_image_link = False
html_sourcelink_suffix = ""

html_static_path = ["_static"]
html_css_files = ["custom.css"]


def _readme_images(_app, _path, _docname, source):
    """Use the local images in README.rst, instead of those on github."""
    github = "https://raw.githubusercontent.com/scottprahl/raylens/main/docs/images/"
    source[0] = source[0].replace(github, "images/")


def setup(app):
    """Connect to Sphinx."""
    app.connect("include-read", _readme_images)
