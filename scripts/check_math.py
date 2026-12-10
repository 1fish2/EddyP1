#!/usr/bin/env python3
"""
Checks if the math content in the doc/*.md files is portable to
VS Code/Antigravity IDE, PyCharm, and GitHub.

So far it checks that the math content is within GitHub's limits:
    * 2000 brace units per file.
    * 1000 brace units per math block.

One brace unit = one '{' or '}' character.

TODO: Check all the portability rules in GEMINI.md.
"""

import pathlib
import re


def check_braces():
    for p in sorted(pathlib.Path("doc").glob("*.md")):
        blocks = re.findall(r"\$\$[\s\S]*?\$\$|\$[^\$\n]+\$", p.read_text())
        units = sum(1 + b.count("{") for b in blocks)
        peak = max((1 + b.count("{") for b in blocks), default=0)
        print(f"{p}: {units}/2000 brace units (max block {peak}/1000)")
        assert units <= 2000 and peak <= 1000


if __name__ == "__main__":
    check_braces()
