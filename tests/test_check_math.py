"""Pytest test suite for scripts/check_math.py Markdown LaTeX portability checks."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "check_math.py"


def _load_check_math():
    spec = importlib.util.spec_from_file_location("check_math_script", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check_math = _load_check_math()


def _rules(text: str) -> list[str]:
    report = check_math.check_markdown(text, Path("test.md"))
    return [issue.rule for issue in report.issues]


def _issues(text: str):
    return check_math.check_markdown(text, Path("test.md")).issues


class TestDelimitersAndCodeIsolation:
    """Verify GitHub-only math delimiters and ignoring code/comment blocks."""

    def test_github_backtick_dollar_math_detected(self):
        text = "Inline GitHub-only math $`a_b`$ breaks PyCharm.\n"
        issues = _issues(text)
        assert any(i.rule == "github-backtick-math" and i.line == 1 for i in issues)

    def test_fenced_math_blocks_detected(self):
        text = "```math\nx = 1\n```\n\n   ~~~MATH\ny = 2\n~~~\n"
        issues = _issues(text)
        math_fence_issues = [i for i in issues if i.rule == "fenced-math-block"]
        assert [i.line for i in math_fence_issues] == [1, 5]

    def test_non_math_fenced_blocks_and_code_spans_are_ignored(self):
        text = (
            "```bash\n"
            'blocks = re.findall(r"\\$$[\\s\\S]*?\\$$|\\$[^\\$\\n]+\\$", p.read_text())\n'
            "$$ x_1 \\boldsymbol{v} $$\n"
            "```\n\n"
            "Use `` $`...`$ `` or ```` ```math ```` or `wind/$H$` or `\\boldsymbol` in code spans.\n\n"
            "<!-- $x_i$ \\boldsymbol{y} -->\n"
        )
        report = check_math.check_markdown(text, Path("clean.md"))
        assert report.issues == ()
        assert report.brace_units == 0

    def test_escaped_dollar_in_prose_is_not_math(self):
        text = r"Costs \$50 to \$100 in prose without math." + "\n"
        assert _issues(text) == ()

    def test_unclosed_display_and_inline_math_detected(self):
        assert "unclosed-display-math" in _rules("$$\nx = 1\n")
        assert "unclosed-inline-math" in _rules("Broken $x _ i without closing.\n")
        assert _issues("Environment variable $HOME is not math.\n") == ()


class TestSubscripts:
    """Verify ASCII space surrounding '_' inside math."""

    @pytest.mark.parametrize(
        "bad",
        [
            "Subscript $x_i$ fails.\n",
            "Right unspaced $x _i$ fails.\n",
            "Left unspaced $x_ i$ fails.\n",
            "Braced $H_{\\text{MBL}}$ fails.\n",
            "Leading $_i$ fails.\n",
            "Display:\n\n$$\nx_i = 1\n$$\n",
        ],
    )
    def test_unspaced_subscripts_detected(self, bad: str):
        assert "unspaced-subscript" in _rules(bad)

    @pytest.mark.parametrize(
        "good",
        [
            "Spaced $x _ i$ and $H _ {\\text{MBL}}$ work.\n",
            "Nested $\\mathbf{p} _ {i _ 1} - \\mathbf{p} _ {i _ 2}$ works.\n",
        ],
    )
    def test_spaced_subscripts_pass(self, good: str):
        assert _issues(good) == ()


class TestDisplayBlocksAndMultiRow:
    """Verify $$ display block layout, row breaks, Setext chars, and numbered lists."""

    def test_display_fence_not_own_line(self):
        assert "display-fence-not-own-line" in _rules("$$x = 1$$\n")
        assert "display-fence-not-own-line" in _rules("$$ x = 1\ny = 2\n$$\n")
        assert "display-fence-not-own-line" in _rules("$$\nx = 1 $$\n")

    def test_indented_display_fence_and_cmark_list_hazard(self):
        text = "1. Item with $x _ i$ inline.\n\n   $$\n   y = 1\n   $$\n"
        issues = _issues(text)
        indented = [i for i in issues if i.rule == "indented-display-fence"]
        assert len(indented) == 2
        assert any("cmark-gfm" in i.message for i in indented)
        assert "display-in-numbered-list" in [i.rule for i in issues]

    def test_display_missing_blank_line(self):
        text = "Before:\n$$\nx = 1\n$$\nAfter.\n"
        issues = _issues(text)
        blank_issues = [i for i in issues if i.rule == "display-missing-blank-line"]
        assert [i.line for i in blank_issues] == [2, 4]

    def test_display_at_bof_and_eof_allowed(self):
        assert _issues("$$\nx = 1\n$$\n") == ()

    def test_empty_display_block_and_exact_column_positions(self):
        # Empty display block should not crash and produces 0 issues.
        assert _issues("$$\n$$\n") == ()

        # Verify positive 1-based columns in table cells, bullet lists, and multiline display blocks.
        text = "| Col A | $x_i$ |\n| --- | --- |\n\n- $y_j$\n\n$$\na = 1\nb_k = 2\n$$\n"
        issues = _issues(text)
        assert [(i.rule, i.line, i.column) for i in issues] == [
            ("unspaced-subscript", 1, 13),
            ("unspaced-subscript", 4, 5),
            ("unspaced-subscript", 8, 2),
        ]

    def test_row_break_not_eol(self):
        bad_mid = "$$\na = 1 \\\\ b = 2\n$$\n"
        assert "row-break-not-eol" in _rules(bad_mid)

        bad_spacing = "$$\na = 1 \\\\[8pt]\nb = 2\n$$\n"
        issues = _issues(bad_spacing)
        assert any(i.rule == "row-break-not-eol" and "[8pt]" in i.message for i in issues)

        bad_inline = "Inline $a \\\\ b$ fails.\n"
        assert "row-break-not-eol" in _rules(bad_inline)

        good = "$$\n\\begin{cases}\na, & x > 0 \\\\\nb, & x \\le 0\n\\end{cases}\n$$\n"
        assert _issues(good) == ()

    def test_standalone_equals_or_minus_on_line(self):
        assert "standalone-setext-char" in _rules("$$\na + b\n=\nc + d\n$$\n")
        assert "standalone-setext-char" in _rules("$$\na + b\n-\nc + d\n$$\n")
        assert _issues("$$\na + b =\nc + d\n$$\n") == ()

    def test_display_in_numbered_list_vs_bullet_or_subheading(self):
        bad_between = "1. First:\n\n$$\nx = 1\n$$\n\n2. Second.\n"
        assert "display-in-numbered-list" in _rules(bad_between)

        bad_last_colon = "1. First:\n\n$$\nx = 1\n$$\n\n### Next Section\n"
        assert "display-in-numbered-list" in _rules(bad_last_colon)

        bad_with_continuation = "1. First\n\n$$\nx = 1\n$$\n\n   Continuation.\n"
        assert "display-in-numbered-list" in _rules(bad_with_continuation)

        good_bullet = "- Bullet mechanism:\n\n$$\nx = 1\n$$\n\n  Indented explanation.\n"
        assert _issues(good_bullet) == ()

        good_subheading = "#### Step 1\n\nDescription:\n\n$$\nx = 1\n$$\n"
        assert _issues(good_subheading) == ()

        good_after_finished_list = "1. One.\n2. Two.\n\nTop-level paragraph.\n\n$$\nx = 1\n$$\n"
        assert _issues(good_after_finished_list) == ()


class TestParenthesesLinksBoldItalics:
    """Verify parenthetical, U+200B, link, italics, bold, and \\boldsymbol rules."""

    def test_paren_before_math_and_closing_paren_edge_case(self):
        assert "paren-before-math" in _rules("Origin ($x$ = East).\n")
        assert "closing-paren-math-paren" in _rules("Text (see $(a + b)$).\n")
        assert _issues("Pure $(h _ {\\text{ellip}} = 0)$ and mixed (where $x$ = East).\n") == ()

    def test_zero_width_space_detected(self):
        issues = _issues("Hidden small-\u200b$H$ space.\n")
        assert any(i.rule == "zero-width-space" and i.line == 1 for i in issues)

    def test_slash_or_hyphen_directly_before_dollar(self):
        assert "punct-before-math" in _rules("Ratio wind/$H$ fails.\n")
        assert "punct-before-math" in _rules("Small-$H$ fails.\n")
        assert _issues("Ratio wind / $H$ and small $H$ and bullet:\n\n- $H$\n") == ()

    def test_math_in_link_text(self):
        bad_inline = "See [Atmospheric $\\text{CO} _ 2$ Flux](doc/acpf_math.md) or [ratio $x$](u).\n"
        issues = _issues(bad_inline)
        assert len([i for i in issues if i.rule == "math-in-link"]) == 2

        bad_ref = "See [flux $x$][ref].\n\n[ref]: https://example.com\n"
        assert "math-in-link" in _rules(bad_ref)

        good = (
            "See [Atmospheric CO₂ Flux](doc/acpf_math.md) and "
            "[NASA](https://a.example/?l=A(hidden),B(hidden)) for $x$.\n"
        )
        assert _issues(good) == ()

    def test_math_in_italics_commonmark_rules(self):
        assert "math-in-italics" in _rules("*Measuring $x$ flux*\n")
        assert "math-in-italics" in _rules("Use _value $x$ here_.\n")
        assert "math-in-italics" in _rules("Both ***bold italic $x$***.\n")

        # Properly split italics around math must pass
        good = (
            "*Measuring* $p\\text{CO} _ 2$ *flux*.\n\n"
            "Variable `co2_1` and foo_bar $x$ baz_qux.\n\n"
            "**Bold with $N = 2$ inside** works.\n\n"
            "| *Header* | $x$ *cell* |\n| --- | --- |\n"
        )
        assert _issues(good) == ()

    def test_bold_starts_with_math(self):
        assert "bold-starts-with-math" in _rules("**$N = 2$ baseline**\n")
        assert "bold-starts-with-math" in _rules("__$N = 2$ baseline__\n")
        assert "math-in-italics" in _rules("***$N = 2$* foo**\n")
        assert _issues("$N = 2$ **baseline** and **The $N = 2$ baseline**.\n") == ()

    def test_forbidden_boldsymbol(self):
        assert "forbidden-boldsymbol" in _rules("Vector $\\boldsymbol{w}$ fails.\n")
        assert _issues("Vector $\\mathbf{w}$ works.\n") == ()


class TestBackslashPunctuationAndMacros:
    """Verify CommonMark backslash-punctuation, pipes, \\operatorname, \\text{\\_}, and %."""

    def test_backslash_punctuation_detected(self):
        bad = "$a\\,b + c\\!d + \\{0\\} + \\|w\\| + \\$1 + a\\_b$\n"
        issues = _issues(bad)
        bs_issues = [i for i in issues if i.rule == "backslash-punctuation"]
        assert len(bs_issues) == 8

    def test_alphabetic_macros_pass(self):
        good = "$a\\thinspace b + c\\negthinspace d + \\lbrace 0 \\rbrace + \\lVert w \\rVert$\n"
        assert _issues(good) == ()

    def test_bare_pipe_detected(self):
        assert "bare-pipe-in-math" in _rules("$|x|$ and $\\lbrace x | x > 0 \\rbrace$\n")
        assert _issues("$\\lvert x \\rvert$ and $\\lVert w \\rVert$\n") == ()

    def test_forbidden_operatorname(self):
        assert "forbidden-operatorname" in _rules("$\\operatorname{rank}(P)$\n")
        assert _issues("$\\mathrm{rank}(P)$\n") == ()

    def test_underscore_in_text(self):
        assert "underscore-in-text" in _rules("$\\text{z\\_enu}$\n")
        assert "underscore-in-text" in _rules("$\\text{z_enu}$\n")
        assert "underscore-in-text" in _rules("$\\textbf{a\\_b}$\n")
        assert [i.rule for i in _issues("$x + \\text{a\\_b \\text{c\\_d}}$\n")] == [
            "underscore-in-text",
            "underscore-in-text",
        ]
        assert _issues("$\\text{z-enu}$ and `z_enu`\n") == ()

    def test_percent_in_math(self):
        assert "percent-in-math" in _rules("$< 0.02\\%$\n")
        assert "percent-in-math" in _rules("$< 0.02%$\n")
        assert _issues("< 0.02%\n") == ()


class TestMathBudgetAndUnnecessaryMath:
    """Verify 2000/1000 brace-unit limits and plain-text/Unicode math candidates."""

    def test_block_and_file_brace_budgets(self):
        # Single block exceeding 1000 brace units
        big_block = "$$\n" + "{a}" * 1000 + "\n$$\n"
        assert "block-brace-budget" in _rules(big_block)

        # Many small blocks exceeding 2000 total brace units (each under 1000)
        many_blocks = "$x _ {i} + y _ {j} + z _ {k}$\n" * 501
        report = check_math.check_markdown(many_blocks, Path("over_budget.md"))
        assert report.brace_units > 2000
        assert any(i.rule == "file-brace-budget" for i in report.issues)

    @pytest.mark.parametrize(
        "prose",
        [
            "Dissolved $\\text{CO} _ 2$ uptake.\n",
            "Units $\\text{m}\\thinspace \\text{s}^{-1}$ and $\\text{tCO} _ 2\\thinspace \\text{hr}^{-1}$.\n",
            "Over a $200\\text{ km}$ eddy at $5\\text{–}10\\text{ m}\\thinspace \\text{s}^{-1}$.\n",
            "Longitude $\\pm 180^\\circ$ and error $< 0.02$%.\n",
            "Factor $2\\times$, samples $\\ge 5$, factor $10^{-6}$, temp $20^\\circ\\text{C}$.\n",
            "Angles $10^\\circ\\text{–}25^\\circ$.\n",
            "Angles $120^\\circ\\text{–}150^\\circ$.\n",
            "Compact $\\pm20\\text{ hPa}$.\n",
            "Compact $\\ge5$.\n",
            "Compact $2\\times10^{-6}$.\n",
            "Wavelength $4.26\\text{ }\\mu\\text{m}$.\n",
            "Units $\\mu\\text{mol}\\thinspace \\text{mol}^{-1}$.\n",
            "Units $\\mu\\text{m}$.\n",
            "Units $\\mu\\mathrm{m}$.\n",
            "Formula $\\mathrm{CO _ 2}$.\n",
            "Nested text $10\\text{ a \\text{b} c}$.\n",
        ],
    )
    def test_unnecessary_math_span_detected(self, prose: str):
        assert "unnecessary-math-span" in _rules(prose)

    @pytest.mark.parametrize(
        "prose",
        [
            "Partial pressure $p\\text{CO} _ 2$ and factor $\\kappa _ {\\text{CO} _ 2}$.\n",
            "Count $N _ {\\text{tot}} = 2$ and $\\mathrm{Pe} \\gg 1$ and $\\mathrm{RF} \\approx 10$.\n",
            "Eddy contrast $\\Delta\\text{SST} > 0$ and $\\Phi _ {\\text{net}} = 820\\text{ tCO} _ 2\\thinspace \\text{hr}^{-1}$.\n",
            "Mean $\\mu = 0\\text{ m}$, $\\mu _ {\\text{eff}} = 1.0$, and $\\Delta p\\text{CO} _ 2 = -150\\text{ }\\mu\\text{atm}$.\n",
            "Transpose $\\mathbf{x}^\\top$ and $\\left(x _ i\\right)$ and $\\cos^2(30^\\circ) = 0.75$.\n",
            "Plain CO₂, 200 km, 5–10 m s⁻¹, ±180°, < 0.02%, 2×, ≥ 5.\n",
        ],
    )
    def test_real_math_and_plain_unicode_pass(self, prose: str):
        assert _issues(prose) == ()


class TestRepositoryFilesAndCLI:
    """Verify CLI execution and clean baselines on GEMINI.md / README.md."""

    def test_gemini_and_readme_are_clean(self):
        for rel in ("GEMINI.md", "README.md"):
            report = check_math.check_file(_REPO_ROOT / rel)
            assert report.issues == (), f"Unexpected issues in {rel}: {report.issues}"

    def test_cli_returns_zero_on_clean_file_and_one_on_issues(self, tmp_path: Path, capsys):
        clean_md = tmp_path / "clean.md"
        clean_md.write_text("# Clean\n\nFormula $x _ i = 1$.\n", encoding="utf-8")
        assert check_math.main([str(clean_md)]) == 0
        out_clean = capsys.readouterr().out
        assert "1/2000 brace units" in out_clean

        bad_md = tmp_path / "bad.md"
        bad_md.write_text("Bad $x_i$ and $\\boldsymbol{w}$.\n", encoding="utf-8")
        assert check_math.main([str(bad_md)]) == 1
        out_bad = capsys.readouterr().out
        assert "unspaced-subscript" in out_bad
        assert "forbidden-boldsymbol" in out_bad
        assert f"{bad_md}:1:" in out_bad
