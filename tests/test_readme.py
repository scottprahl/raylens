"""Run the examples in README.rst, and compare what they print with the text shown there."""

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "docs" / "images" / "make_readme_images.py"

spec = importlib.util.spec_from_file_location("make_readme_images", SCRIPT)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)
EXAMPLES = script.readme_examples()


def test_all_examples_are_found():
    """Every python block and every image belongs to an example."""
    readme = script.README.read_text(encoding="utf-8")
    assert len(EXAMPLES) == readme.count(".. code-block:: python")
    images = [image for _, _, image in EXAMPLES if image]
    assert len(images) == readme.count("\n.. image::")
    assert all((SCRIPT.parent / image).exists() for image in images)


@pytest.mark.parametrize("code, text, image", EXAMPLES)
def test_example(code, text, image, capsys):
    """The example prints the text in the README, and draws a figure if there is an image."""
    plt.close("all")
    exec(code, {})  # pylint: disable=exec-used
    assert capsys.readouterr().out.strip("\n") == text
    assert bool(plt.get_fignums()) == bool(image)
    plt.close("all")
