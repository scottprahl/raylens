"""Generate the images in README.rst by running the examples shown there."""

import re
from pathlib import Path

import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent
README = OUT_DIR.parents[1] / "README.rst"

# a python example, then the text it prints, then its image
EXAMPLE = re.compile(
    r"^\.\. code-block:: python\n\n(?P<code>(?: {4}.*\n|\n)+)"
    r"(?:\.\. code-block:: text\n\n(?P<text>(?: {4}.*\n|\n)+))?"
    r"(?:\.\. image:: \S*/(?P<image>\S+)\n)?",
    re.MULTILINE,
)


def _unindent(block):
    """Remove the indentation of a block in the README."""
    return re.sub(r"^ {4}", "", block or "", flags=re.MULTILINE).strip("\n")


def readme_examples():
    """Return the code, the printed text, and the name of the image of every example."""
    matches = EXAMPLE.finditer(README.read_text(encoding="utf-8"))
    return [(_unindent(m["code"]), _unindent(m["text"]), m["image"]) for m in matches]


def main():
    """Generate all README images."""
    # the files only change when the images do
    plt.rcParams["svg.hashsalt"] = "raylens"
    for code, _, image in readme_examples():
        plt.close("all")
        exec(code, {})  # pylint: disable=exec-used
        if image:
            plt.savefig(OUT_DIR / image, bbox_inches="tight", metadata={"Date": None})
            print(OUT_DIR / image)


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
