#!/usr/bin/env python3
"""Check LaTeX-in-Markdown portability across PyCharm, Antigravity IDE, and GitHub.

Verifies every LaTeX-in-Markdown portability rule documented in GEMINI.md:
    * GitHub-only math syntax ($`...`$ and ```math / ~~~math blocks)
    * Subscript spacing (ASCII spaces around '_' inside math)
    * Display $$ block placement (column 0, own lines, blank lines, not in numbered lists)
    * Multi-row '\\\\' placement (at EOL, no trailing '[8pt]') and no standalone '=' / '-' lines
    * Surrounding syntax (no '($', '/$', '-$', ')$)', U+200B, math in links/italics, bold '$')
    * Forbidden macros & escapes (\\boldsymbol, \\operatorname, \\<punctuation>, %, |, \\text{\\_})
    * GitHub <math-renderer> brace-unit budget (<= 2000/file, <= 1000/block) and plain-text candidates
"""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
import re
import sys
import unicodedata
from collections.abc import Sequence

MAX_FILE_BRACE_UNITS = 2000
MAX_BLOCK_BRACE_UNITS = 1000

_ASCII_PUNCTUATION = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
_TEXT_COMMANDS = ("text", "textbf", "textit", "textrm", "textsf", "texttt", "mbox")
_PUNCTUATION_HINTS: dict[str, str] = {
    ",": r"use \thinspace instead of \,",
    "!": r"use \negthinspace instead of \!",
    "{": r"use \lbrace instead of \{",
    "}": r"use \rbrace instead of \}",
    "|": r"use \lVert / \rVert instead of \| (and avoid table breaks)",
    "_": r"use hyphens or backticked code outside math instead of \_",
}

_FENCE_OPEN_RE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")
_ORDERED_LIST_RE = re.compile(r"^(\s*)(\d{1,9})([.)])(\s+)(.*)$")
_BULLET_LIST_RE = re.compile(r"^(\s*)([-*+])(\s+)(.*)$")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}(?:\s|$)")
_THEMATIC_BREAK_RE = re.compile(r"^\s{0,3}([-*_])(?:\s*\1){2,}\s*$")
_BLOCKQUOTE_RE = re.compile(r"^\s{0,3}>")
_SETEXT_LINE_RE = re.compile(r"=+|-+")
_BOLD_COMMAND_RE = re.compile(r"\\boldsymbol(?![A-Za-z])")
_OPERATOR_NAME_RE = re.compile(r"\\operatorname(?![A-Za-z])")
_TEXT_CMD_RE = re.compile(r"\\(" + "|".join(_TEXT_COMMANDS) + r")(?![A-Za-z])\s*\{")
_SAFE_INLINE_MACROS_RE = re.compile(
    r"\\(?:thinspace|negthinspace|sim|approx|pm|mp|times|cdot|circ|degree|textdegree"
    r"|le|leq|ge|geq|ll|gg|ne|neq|equiv|lesssim|gtrsim|to|rightarrow|leftrightarrow)(?![A-Za-z])"
)
_SAFE_MATHRM_RE = re.compile(
    r"\\mathrm\{\s*(?:[MGt]?CO(?:\s*_\s*2)?)\s*\}"
    r"|\\mu\s*\\mathrm\{\s*(?:m|g|L|mol|atm|s|K)\s*\}"
)
_MICRO_PREFIX_RE = re.compile(
    r"\\mu(?=\s*\\(?:" + "|".join(_TEXT_COMMANDS) + r")(?![A-Za-z])\s*\{)"
)
_CURRENCY_RE = re.compile(r"^\$\d+(?:[.,]\d+)?(?:\s|$|[.,;:)])")
_ENV_VAR_RE = re.compile(r"^\$[A-Z_][A-Z0-9_]+(?:\b|$)")


@dataclasses.dataclass(frozen=True, slots=True)
class MathIssue:
    """Single portability issue occurrence in a Markdown file."""

    path: pathlib.Path
    line: int
    column: int
    rule: str
    message: str
    snippet: str


@dataclasses.dataclass(frozen=True, slots=True)
class FileReport:
    """Summary and detected portability issues for a single Markdown file."""

    path: pathlib.Path
    brace_units: int
    max_block_units: int
    block_count: int
    issues: tuple[MathIssue, ...]


@dataclasses.dataclass(slots=True)
class _ListFrame:
    kind: str  # "ordered" | "bullet"
    indent: int
    content_col: int
    item_has_inline_math: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class _ProtectedSpan:
    kind: str  # "code" | "math" | "link_dest" | "autolink"
    start: int
    end: int
    body: str = ""
    is_backtick_math: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class _LinkSpan:
    text_start: int
    text_end: int
    dest_start: int
    dest_end: int


@dataclasses.dataclass(slots=True)
class _DelimRun:
    char: str
    count: int
    orig_count: int
    start: int
    end: int
    can_open: bool
    can_close: bool
    link_depth: int


def _snippet(text: str, max_len: int = 80) -> str:
    collapsed = " ".join(text.strip().split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 3] + "..."


def _preceding_backslashes(text: str, index: int) -> int:
    count = 0
    pos = index - 1
    while pos >= 0 and text[pos] == "\\":
        count += 1
        pos -= 1
    return count


def _is_unescaped(text: str, index: int) -> bool:
    return _preceding_backslashes(text, index) % 2 == 0


def _is_punctuation(ch: str) -> bool:
    if not ch:
        return False
    return ch in _ASCII_PUNCTUATION or unicodedata.category(ch)[0] in ("P", "S")


def _leading_spaces(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _iter_command_brace_args(
    text: str, pattern: re.Pattern[str]
) -> list[tuple[int, int, str]]:
    """Return non-overlapping (arg_start, arg_end, arg_body) for balanced {...} macro arguments."""
    results: list[tuple[int, int, str]] = []
    last_end = 0
    for match in pattern.finditer(text):
        if match.start() < last_end:
            continue
        depth = 1
        arg_start = match.end()
        pos = arg_start
        while pos < len(text) and depth > 0:
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
                if depth == 0:
                    results.append((arg_start, pos, text[arg_start:pos]))
                    last_end = pos + 1
                    break
            pos += 1
    return results


def _find_matching_backticks(text: str, start: int, count: int) -> int | None:
    """Find closing backtick run of exact length `count` starting at or after `start`."""
    pos = start
    while pos < len(text):
        if text[pos] == "`":
            end = pos
            while end < len(text) and text[end] == "`":
                end += 1
            if end - pos == count:
                return pos
            pos = end
        else:
            pos += 1
    return None


def _find_unescaped_double_dollar(line: str, start: int = 0) -> int | None:
    pos = start
    while pos < len(line) - 1:
        idx = line.find("$$", pos)
        if idx == -1:
            return None
        if _is_unescaped(line, idx):
            return idx
        pos = idx + 2
    return None


def _strip_comments_and_fences(
    lines: list[str],
    path: pathlib.Path,
    issues: list[MathIssue],
) -> tuple[list[str], set[int]]:
    """Replace fenced code blocks and HTML comments with spaces, keeping line numbers."""
    cleaned: list[str] = []
    fenced_lines: set[int] = set()
    fence_char = ""
    fence_len = 0
    in_comment = False

    for idx, raw_line in enumerate(lines):
        line_no = idx + 1
        if fence_char:
            fenced_lines.add(idx)
            cleaned.append("")
            close_pat = rf"^\s*{re.escape(fence_char)}{{{fence_len},}}\s*$"
            if re.match(close_pat, raw_line):
                fence_char = ""
                fence_len = 0
            continue

        if not in_comment:
            fence_match = _FENCE_OPEN_RE.match(raw_line)
            if fence_match:
                indent, marker, info = fence_match.groups()
                # CommonMark forbids backticks in info strings of backtick fences.
                if not (marker[0] == "`" and "`" in info):
                    fence_char = marker[0]
                    fence_len = len(marker)
                    fenced_lines.add(idx)
                    cleaned.append("")
                    info_tokens = info.strip().split()
                    if info_tokens and info_tokens[0].lower() == "math":
                        issues.append(
                            MathIssue(
                                path=path,
                                line=line_no,
                                column=len(indent) + 1,
                                rule="fenced-math-block",
                                message=(
                                    "GitHub-only ```math fenced block is not rendered by PyCharm; "
                                    "use multiline $$...$$ display math."
                                ),
                                snippet=_snippet(raw_line),
                            )
                        )
                    continue

        # Mask HTML comments outside inline code spans while preserving string length.
        chars = list(raw_line)
        pos = 0
        while pos < len(raw_line):
            if in_comment:
                end_idx = raw_line.find("-->", pos)
                if end_idx == -1:
                    for k in range(pos, len(raw_line)):
                        chars[k] = " "
                    pos = len(raw_line)
                else:
                    for k in range(pos, end_idx + 3):
                        chars[k] = " "
                    in_comment = False
                    pos = end_idx + 3
                continue

            if raw_line[pos] == "\\" and pos + 1 < len(raw_line):
                pos += 2
                continue
            if raw_line[pos] == "`":
                run_end = pos
                while run_end < len(raw_line) and raw_line[run_end] == "`":
                    run_end += 1
                close_bt = _find_matching_backticks(raw_line, run_end, run_end - pos)
                if close_bt is not None:
                    pos = close_bt + (run_end - pos)
                    continue
                pos = run_end
                continue
            if raw_line.startswith("<!--", pos):
                end_idx = raw_line.find("-->", pos + 4)
                if end_idx == -1:
                    for k in range(pos, len(raw_line)):
                        chars[k] = " "
                    in_comment = True
                    pos = len(raw_line)
                else:
                    for k in range(pos, end_idx + 3):
                        chars[k] = " "
                    pos = end_idx + 3
                continue
            pos += 1

        cleaned.append("".join(chars))
    return cleaned, fenced_lines


def _outside_code_has_double_dollar(line: str) -> int | None:
    """Return index of first unescaped '$$' outside inline code spans, or None."""
    pos = 0
    while pos < len(line):
        ch = line[pos]
        if ch == "\\" and pos + 1 < len(line):
            pos += 2
            continue
        if ch == "`":
            run_end = pos
            while run_end < len(line) and line[run_end] == "`":
                run_end += 1
            close_bt = _find_matching_backticks(line, run_end, run_end - pos)
            if close_bt is not None:
                pos = close_bt + (run_end - pos)
                continue
            pos = run_end
            continue
        if (
            ch == "$"
            and pos + 1 < len(line)
            and line[pos + 1] == "$"
            and _is_unescaped(line, pos)
        ):
            return pos
        pos += 1
    return None


def _line_col_from_offset(
    line_starts: list[tuple[int, int]], offset: int
) -> tuple[int, int]:
    """Map paragraph-relative character offset to 1-based (line, column)."""
    if not line_starts:
        return 1, 1
    prev_line_no, prev_start = line_starts[0]
    for line_no, start in line_starts:
        if start > offset:
            return prev_line_no, offset - prev_start + 1
        prev_line_no, prev_start = line_no, start
    return prev_line_no, offset - prev_start + 1


def _is_unnecessary_math(body: str) -> bool:
    """Return True if an inline math expression only wraps plain numbers/units/CO2/ranges."""
    # Strip \mu micro prefixes before stripping \text{...} so \mu\text{m}-style units are recognized.
    stripped, n_micro = _MICRO_PREFIX_RE.subn("", body)
    # Strip balanced text-mode arguments iteratively (e.g., \text{CO}, \text{km}).
    while True:
        args = _iter_command_brace_args(stripped, _TEXT_CMD_RE)
        if not args:
            break
        parts: list[str] = []
        last = 0
        for arg_start, arg_end, _ in args:
            # Find the backslash starting the \text command before arg_start.
            cmd_start = stripped.rfind("\\", last, arg_start)
            parts.append(stripped[last:cmd_start])
            last = arg_end + 1
        parts.append(stripped[last:])
        stripped = "".join(parts)

    stripped, n_mathrm = _SAFE_MATHRM_RE.subn("", stripped)
    stripped = _SAFE_INLINE_MACROS_RE.sub("", stripped)
    stripped = stripped.replace("{,}", "")
    quantifier = "*" if (n_micro > 0 or n_mathrm > 0) else "+"
    return bool(re.fullmatch(rf"[\s0-9.,+\-*/^_{{}}()<>=\[\]–—]{quantifier}", stripped))


def _check_text_underscores(
    body: str,
    path: pathlib.Path,
    line_starts: list[tuple[int, int]],
    issues: list[MathIssue],
) -> set[int]:
    """Flag '_' or '\\_' inside \\text{...}-family commands and return their indices."""
    positions: set[int] = set()
    for arg_start, _arg_end, arg_body in _iter_command_brace_args(body, _TEXT_CMD_RE):
        pos = 0
        while pos < len(arg_body):
            if (
                arg_body[pos] == "\\"
                and pos + 1 < len(arg_body)
                and arg_body[pos + 1] == "_"
            ):
                positions.add(arg_start + pos)
                positions.add(arg_start + pos + 1)
                line_no, col = _line_col_from_offset(line_starts, arg_start + pos)
                issues.append(
                    MathIssue(
                        path=path,
                        line=line_no,
                        column=col,
                        rule="underscore-in-text",
                        message=(
                            r"Never put \_ inside \text{...} (CommonMark strips \_ to _, causing a "
                            "MathJax text-mode error); use hyphens or backticked code outside math."
                        ),
                        snippet=_snippet(body),
                    )
                )
                pos += 2
                continue
            if arg_body[pos] == "_":
                positions.add(arg_start + pos)
                line_no, col = _line_col_from_offset(line_starts, arg_start + pos)
                issues.append(
                    MathIssue(
                        path=path,
                        line=line_no,
                        column=col,
                        rule="underscore-in-text",
                        message=(
                            r"Unescaped '_' inside \text{...} causes a MathJax text-mode error; "
                            "use hyphens or backticked code outside math."
                        ),
                        snippet=_snippet(body),
                    )
                )
            pos += 1
    return positions


def _check_math_body(
    body: str,
    *,
    is_display: bool,
    path: pathlib.Path,
    line_starts: list[tuple[int, int]],
    issues: list[MathIssue],
) -> None:
    """Inspect a math expression body for LaTeX/CommonMark/MathJax portability issues."""
    for match in _BOLD_COMMAND_RE.finditer(body):
        line_no, col = _line_col_from_offset(line_starts, match.start())
        issues.append(
            MathIssue(
                path=path,
                line=line_no,
                column=col,
                rule="forbidden-boldsymbol",
                message=r"PyCharm rejects \boldsymbol; use \mathbf or plain bolding instead.",
                snippet=_snippet(body),
            )
        )

    for match in _OPERATOR_NAME_RE.finditer(body):
        line_no, col = _line_col_from_offset(line_starts, match.start())
        issues.append(
            MathIssue(
                path=path,
                line=line_no,
                column=col,
                rule="forbidden-operatorname",
                message=r"GitHub <math-renderer> forbids \operatorname; use \mathrm instead.",
                snippet=_snippet(body),
            )
        )

    text_underscore_positions = _check_text_underscores(body, path, line_starts, issues)

    if is_display and line_starts:
        for line_idx, raw_row in enumerate(body.split("\n")):
            if line_idx < len(line_starts) and _SETEXT_LINE_RE.fullmatch(
                raw_row.strip()
            ):
                line_no = line_starts[line_idx][0]
                col = _leading_spaces(raw_row) + 1
                issues.append(
                    MathIssue(
                        path=path,
                        line=line_no,
                        column=col,
                        rule="standalone-setext-char",
                        message=(
                            "Never leave a standalone '=' or '-' alone on a line inside $$...$$ "
                            "(CommonMark can treat it as a Setext heading underline)."
                        ),
                        snippet=_snippet(raw_row),
                    )
                )

    pos = 0
    while pos < len(body):
        ch = body[pos]
        if ch == "\\":
            if pos + 1 < len(body) and body[pos + 1] == "\\":
                line_no, col = _line_col_from_offset(line_starts, pos)
                if not is_display:
                    issues.append(
                        MathIssue(
                            path=path,
                            line=line_no,
                            column=col,
                            rule="row-break-not-eol",
                            message=(
                                r"Row break '\\' is only valid at the end of physical lines in "
                                "multiline $$...$$ display math."
                            ),
                            snippet=_snippet(body),
                        )
                    )
                else:
                    next_nl = body.find("\n", pos + 2)
                    after = (
                        body[pos + 2 :] if next_nl == -1 else body[pos + 2 : next_nl]
                    )
                    if after.strip():
                        extra = (
                            " (including spacing arguments like [8pt])"
                            if after.lstrip().startswith("[")
                            else ""
                        )
                        issues.append(
                            MathIssue(
                                path=path,
                                line=line_no,
                                column=col,
                                rule="row-break-not-eol",
                                message=(
                                    f"Put '\\\\' at the very end of each physical row line{extra}."
                                ),
                                snippet=_snippet(after),
                            )
                        )
                pos += 2
                continue

            if pos + 1 < len(body) and body[pos + 1] in _ASCII_PUNCTUATION:
                if pos in text_underscore_positions:
                    pos += 2
                    continue
                punctuation = body[pos + 1]
                line_no, col = _line_col_from_offset(line_starts, pos)
                if punctuation == "%":
                    issues.append(
                        MathIssue(
                            path=path,
                            line=line_no,
                            column=col,
                            rule="percent-in-math",
                            message=(
                                r"Place '%' outside math delimiters (CommonMark strips \% into a "
                                "LaTeX comment)."
                            ),
                            snippet=_snippet(body),
                        )
                    )
                else:
                    hint = _PUNCTUATION_HINTS.get(
                        punctuation,
                        f"use an alphabetic macro instead of \\{punctuation} (CommonMark strips backslash before ASCII punctuation)",
                    )
                    issues.append(
                        MathIssue(
                            path=path,
                            line=line_no,
                            column=col,
                            rule="backslash-punctuation",
                            message=f"Backslash-punctuation '\\{punctuation}' inside math: {hint}.",
                            snippet=_snippet(body),
                        )
                    )
                pos += 2
                continue

            pos += 1
            continue

        if ch == "|":
            line_no, col = _line_col_from_offset(line_starts, pos)
            issues.append(
                MathIssue(
                    path=path,
                    line=line_no,
                    column=col,
                    rule="bare-pipe-in-math",
                    message=r"Avoid bare '|' in math (breaks tables); use \lvert/\rvert, \lVert/\rVert, or \mid.",
                    snippet=_snippet(body),
                )
            )
        elif ch == "%":
            line_no, col = _line_col_from_offset(line_starts, pos)
            issues.append(
                MathIssue(
                    path=path,
                    line=line_no,
                    column=col,
                    rule="percent-in-math",
                    message="Place '%' outside math delimiters (bare '%' starts a LaTeX comment).",
                    snippet=_snippet(body),
                )
            )
        elif ch == "_" and pos not in text_underscore_positions:
            prev_ch = body[pos - 1] if pos > 0 else ""
            next_ch = body[pos + 1] if pos + 1 < len(body) else ""
            if prev_ch != " " or next_ch != " ":
                line_no, col = _line_col_from_offset(line_starts, pos)
                issues.append(
                    MathIssue(
                        path=path,
                        line=line_no,
                        column=col,
                        rule="unspaced-subscript",
                        message=(
                            "Surround '_' with ASCII spaces inside math (e.g., x _ i) so GitHub "
                            "never parses underscores as <em> italics."
                        ),
                        snippet=_snippet(body),
                    )
                )
        pos += 1


def _scan_links_in_segment(
    seg: str,
    protected: list[_ProtectedSpan],
) -> list[_LinkSpan]:
    """Find Markdown links [text](dest) and [text][ref] without crossing protected spans."""
    span_at: dict[int, _ProtectedSpan] = {s.start: s for s in protected}
    links: list[_LinkSpan] = []

    def _find_matching_bracket(open_idx: int) -> int | None:
        depth = 1
        pos = open_idx + 1
        while pos < len(seg):
            if pos in span_at:
                pos = span_at[pos].end
                continue
            if seg[pos] == "\\" and pos + 1 < len(seg):
                pos += 2
                continue
            if seg[pos] == "[":
                depth += 1
            elif seg[pos] == "]":
                depth -= 1
                if depth == 0:
                    return pos
            pos += 1
        return None

    def _find_link_dest_end(paren_idx: int) -> int | None:
        pos = paren_idx + 1
        while pos < len(seg) and seg[pos] in " \t":
            pos += 1
        if pos < len(seg) and seg[pos] == "<":
            pos += 1
            while pos < len(seg):
                if seg[pos] == "\\" and pos + 1 < len(seg):
                    pos += 2
                    continue
                if seg[pos] == ">":
                    pos += 1
                    break
                if seg[pos] == "\n":
                    return None
                pos += 1
        depth = 1
        while pos < len(seg) and depth > 0:
            if seg[pos] == "\\" and pos + 1 < len(seg):
                pos += 2
                continue
            if seg[pos] == "(":
                depth += 1
            elif seg[pos] == ")":
                depth -= 1
                if depth == 0:
                    return pos + 1
            pos += 1
        return None

    pos = 0
    while pos < len(seg):
        if pos in span_at:
            pos = span_at[pos].end
            continue
        if seg[pos] == "\\" and pos + 1 < len(seg):
            pos += 2
            continue
        if seg[pos] == "[" and (
            pos == 0 or seg[pos - 1] != "!" or not _is_unescaped(seg, pos - 1)
        ):
            close_br = _find_matching_bracket(pos)
            if close_br is not None and close_br + 1 < len(seg):
                nxt = seg[close_br + 1]
                if nxt == "(":
                    dest_end = _find_link_dest_end(close_br + 1)
                    if dest_end is not None:
                        links.append(
                            _LinkSpan(pos + 1, close_br, close_br + 1, dest_end)
                        )
                        pos = close_br + 1
                        continue
                elif nxt == "[":
                    ref_end = _find_matching_bracket(close_br + 1)
                    if ref_end is not None:
                        links.append(
                            _LinkSpan(pos + 1, close_br, close_br + 1, ref_end + 1)
                        )
                        pos = close_br + 1
                        continue
        pos += 1
    return links


def _match_emphasis(
    seg: str,
    protected: list[_ProtectedSpan],
    links: list[_LinkSpan],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Compute CommonMark <em> and <strong> character intervals on an inline segment."""
    masked = [False] * len(seg)
    math_or_code_at_pos: dict[int, str] = {}
    for sp in protected:
        for k in range(sp.start, sp.end):
            masked[k] = True
        marker = "$" if sp.kind == "math" else "`"
        math_or_code_at_pos[sp.start] = marker
        if sp.end > sp.start:
            math_or_code_at_pos[sp.end - 1] = marker
    for lk in links:
        for k in range(lk.dest_start, lk.dest_end):
            masked[k] = True

    def _effective_char(idx: int) -> str:
        if idx < 0 or idx >= len(seg):
            return " "
        if masked[idx]:
            return math_or_code_at_pos.get(idx, "a")
        return seg[idx]

    def _link_depth_at(idx: int) -> int:
        return sum(1 for lk in links if lk.text_start <= idx < lk.text_end)

    runs: list[_DelimRun] = []
    pos = 0
    while pos < len(seg):
        if masked[pos]:
            pos += 1
            continue
        if seg[pos] == "\\" and pos + 1 < len(seg):
            pos += 2
            continue
        ch = seg[pos]
        if ch in ("*", "_"):
            end = pos
            while end < len(seg) and not masked[end] and seg[end] == ch:
                end += 1
            prev_ch = _effective_char(pos - 1)
            next_ch = _effective_char(end)
            left_flank = not next_ch.isspace() and (
                not _is_punctuation(next_ch)
                or prev_ch.isspace()
                or _is_punctuation(prev_ch)
            )
            right_flank = not prev_ch.isspace() and (
                not _is_punctuation(prev_ch)
                or next_ch.isspace()
                or _is_punctuation(next_ch)
            )
            if ch == "*":
                can_open = left_flank
                can_close = right_flank
            else:
                can_open = left_flank and (not right_flank or _is_punctuation(prev_ch))
                can_close = right_flank and (not left_flank or _is_punctuation(next_ch))
            if can_open or can_close:
                runs.append(
                    _DelimRun(
                        char=ch,
                        count=end - pos,
                        orig_count=end - pos,
                        start=pos,
                        end=end,
                        can_open=can_open,
                        can_close=can_close,
                        link_depth=_link_depth_at(pos),
                    )
                )
            pos = end
            continue
        pos += 1

    em_spans: list[tuple[int, int]] = []
    strong_spans: list[tuple[int, int]] = []
    openers_bottom: dict[tuple[str, int], int] = {}

    idx = 0
    while idx < len(runs):
        closer = runs[idx]
        if not closer.can_close or closer.count == 0:
            idx += 1
            continue

        opener_idx = idx - 1
        found = False
        bottom = openers_bottom.get((closer.char, closer.orig_count % 3), -1)
        while opener_idx > bottom:
            opener = runs[opener_idx]
            if (
                opener.count > 0
                and opener.can_open
                and opener.char == closer.char
                and opener.link_depth <= closer.link_depth
            ):
                if (
                    (opener.can_close or closer.can_open)
                    and (closer.orig_count % 3 != 0 or opener.orig_count % 3 != 0)
                    and (opener.orig_count + closer.orig_count) % 3 == 0
                ):
                    opener_idx -= 1
                    continue
                found = True
                break
            opener_idx -= 1

        if not found:
            openers_bottom[(closer.char, closer.orig_count % 3)] = idx - 1
            idx += 1
            continue

        opener = runs[opener_idx]
        use = 2 if opener.count >= 2 and closer.count >= 2 else 1
        opener.count -= use
        closer.count -= use
        # Invalidate intermediate openers inside this emphasis pair.
        for mid in range(opener_idx + 1, idx):
            runs[mid].count = 0

        # Span covers content strictly between the consumed opener and closer delimiters.
        content_start = opener.start + opener.count + use
        content_end = closer.start + closer.orig_count - closer.count - use
        span = (content_start, content_end)
        if use == 2:
            strong_spans.append(span)
        else:
            em_spans.append(span)

        if closer.count == 0:
            idx += 1
    return em_spans, strong_spans


def _split_table_cells(
    seg: str,
    line_no: int,
    col_offset: int,
) -> list[tuple[str, list[tuple[int, int]]]]:
    """Split a GFM table row into per-cell (text, line_starts) outside code/math spans."""
    cells: list[tuple[str, list[tuple[int, int]]]] = []
    cell_start = 0
    pos = 0
    while pos < len(seg):
        ch = seg[pos]
        if ch == "\\" and pos + 1 < len(seg):
            pos += 2
            continue
        if ch == "`":
            run_end = pos
            while run_end < len(seg) and seg[run_end] == "`":
                run_end += 1
            close_bt = _find_matching_backticks(seg, run_end, run_end - pos)
            pos = close_bt + (run_end - pos) if close_bt is not None else run_end
            continue
        if ch == "$" and _is_unescaped(seg, pos):
            if pos + 1 < len(seg) and seg[pos + 1] == "`":
                bt_end = pos + 1
                while bt_end < len(seg) and seg[bt_end] == "`":
                    bt_end += 1
                bt_len = bt_end - (pos + 1)
                search = bt_end
                closed = None
                while search < len(seg):
                    cand = _find_matching_backticks(seg, search, bt_len)
                    if cand is None:
                        break
                    if cand + bt_len < len(seg) and seg[cand + bt_len] == "$":
                        closed = cand + bt_len + 1
                        break
                    search = cand + bt_len
                pos = closed if closed is not None else bt_end
                continue
            close_d = pos + 1
            while close_d < len(seg):
                if (
                    seg[close_d] == "$"
                    and _is_unescaped(seg, close_d)
                    and (close_d + 1 >= len(seg) or seg[close_d + 1] != "$")
                ):
                    pos = close_d + 1
                    break
                close_d += 1
            else:
                pos += 1
            continue
        if ch == "|":
            cells.append(
                (seg[cell_start:pos], [(line_no, -(cell_start + col_offset - 1))])
            )
            cell_start = pos + 1
        pos += 1
    cells.append((seg[cell_start:], [(line_no, -(cell_start + col_offset - 1))]))
    return cells


def _process_inline_segment(
    seg: str,
    line_starts: list[tuple[int, int]],
    path: pathlib.Path,
    issues: list[MathIssue],
    block_costs: list[int],
) -> bool:
    """Scan an inline segment (paragraph or table cell) and return True if it contains $...$."""
    protected: list[_ProtectedSpan] = []
    math_spans: list[_ProtectedSpan] = []
    pos = 0

    while pos < len(seg):
        ch = seg[pos]
        if ch == "\\" and pos + 1 < len(seg):
            pos += 2
            continue
        if ch == "`":
            run_end = pos
            while run_end < len(seg) and seg[run_end] == "`":
                run_end += 1
            close_bt = _find_matching_backticks(seg, run_end, run_end - pos)
            if close_bt is not None:
                end = close_bt + (run_end - pos)
                protected.append(_ProtectedSpan("code", pos, end))
                pos = end
                continue
            pos = run_end
            continue

        if ch == "$":
            # GitHub-only $`...`$ inline math
            if pos + 1 < len(seg) and seg[pos + 1] == "`":
                bt_start = pos + 1
                bt_end = bt_start
                while bt_end < len(seg) and seg[bt_end] == "`":
                    bt_end += 1
                bt_len = bt_end - bt_start
                search = bt_end
                closed_end: int | None = None
                close_bt_start = -1
                while search < len(seg):
                    cand = _find_matching_backticks(seg, search, bt_len)
                    if cand is None or "\n" in seg[bt_end:cand]:
                        break
                    if cand + bt_len < len(seg) and seg[cand + bt_len] == "$":
                        close_bt_start = cand
                        closed_end = cand + bt_len + 1
                        break
                    search = cand + bt_len
                if closed_end is not None:
                    body = seg[bt_end:close_bt_start]
                    line_no, col = _line_col_from_offset(line_starts, pos)
                    issues.append(
                        MathIssue(
                            path=path,
                            line=line_no,
                            column=col,
                            rule="github-backtick-math",
                            message="GitHub-only $`...`$ math syntax is not rendered by PyCharm; use $...$.",
                            snippet=_snippet(seg[pos:closed_end]),
                        )
                    )
                    span = _ProtectedSpan(
                        "math", pos, closed_end, body=body, is_backtick_math=True
                    )
                    protected.append(span)
                    math_spans.append(span)
                    block_costs.append(1 + body.count("{"))
                    pos = closed_end
                    continue

            # Standard inline $...$ (single-line)
            if pos + 1 < len(seg) and seg[pos + 1] != "$":
                line_end = seg.find("\n", pos + 1)
                if line_end == -1:
                    line_end = len(seg)
                close_pos: int | None = None
                scan = pos + 1
                while scan < line_end:
                    if (
                        seg[scan] == "$"
                        and _is_unescaped(seg, scan)
                        and (scan + 1 >= line_end or seg[scan + 1] != "$")
                    ):
                        close_pos = scan
                        break
                    scan += 1
                if close_pos is not None:
                    body = seg[pos + 1 : close_pos]
                    end = close_pos + 1
                    span = _ProtectedSpan("math", pos, end, body=body)
                    protected.append(span)
                    math_spans.append(span)
                    block_costs.append(1 + body.count("{"))
                    pos = end
                    continue
                tail = seg[pos:line_end]
                if not _CURRENCY_RE.match(tail) and not _ENV_VAR_RE.match(tail):
                    line_no, col = _line_col_from_offset(line_starts, pos)
                    issues.append(
                        MathIssue(
                            path=path,
                            line=line_no,
                            column=col,
                            rule="unclosed-inline-math",
                            message="Unclosed '$' inline math delimiter on this line.",
                            snippet=_snippet(tail),
                        )
                    )
        pos += 1

    if not math_spans:
        return False

    links = _scan_links_in_segment(seg, protected)
    em_spans, strong_spans = _match_emphasis(seg, protected, links)

    for sp in math_spans:
        line_no, col = _line_col_from_offset(line_starts, sp.start)
        cost = 1 + sp.body.count("{")
        if cost > MAX_BLOCK_BRACE_UNITS:
            issues.append(
                MathIssue(
                    path=path,
                    line=line_no,
                    column=col,
                    rule="block-brace-budget",
                    message=f"Math block uses {cost}/{MAX_BLOCK_BRACE_UNITS} brace units.",
                    snippet=_snippet(seg[sp.start : sp.end]),
                )
            )

        if not sp.is_backtick_math:
            _check_math_body(
                sp.body,
                is_display=False,
                path=path,
                line_starts=[(line_no, -col)],
                issues=issues,
            )

            if sp.start > 0:
                prev_ch = seg[sp.start - 1]
                if prev_ch == "(":
                    issues.append(
                        MathIssue(
                            path=path,
                            line=line_no,
                            column=col - 1,
                            rule="paren-before-math",
                            message=(
                                "PyCharm rejects '($' at the start of a parenthetical; move "
                                "parentheses inside $(...)$ or start with a word."
                            ),
                            snippet=_snippet(seg[max(0, sp.start - 10) : sp.end + 5]),
                        )
                    )
                elif prev_ch in ("/", "-") and (
                    sp.start < 2 or seg[sp.start - 2] != "\\"
                ):
                    issues.append(
                        MathIssue(
                            path=path,
                            line=line_no,
                            column=col - 1,
                            rule="punct-before-math",
                            message=(
                                f"GitHub rejects '{prev_ch}$' directly before inline math; "
                                f"separate '{prev_ch}' and '$' with a space."
                            ),
                            snippet=_snippet(seg[max(0, sp.start - 10) : sp.end + 5]),
                        )
                    )

            if (
                sp.body.rstrip().endswith(")")
                and sp.end < len(seg)
                and seg[sp.end] == ")"
            ):
                end_line, end_col = _line_col_from_offset(line_starts, sp.end - 1)
                issues.append(
                    MathIssue(
                        path=path,
                        line=end_line,
                        column=end_col,
                        rule="closing-paren-math-paren",
                        message=(
                            "Avoid ending a parenthetical with '...)$)' (GitHub closing-'$' "
                            "edge case); move outer parentheses inside math or reword."
                        ),
                        snippet=_snippet(seg[max(0, sp.start - 5) : sp.end + 5]),
                    )
                )

            if _is_unnecessary_math(sp.body):
                issues.append(
                    MathIssue(
                        path=path,
                        line=line_no,
                        column=col,
                        rule="unnecessary-math-span",
                        message=(
                            "Use plain text/Unicode for CO₂, units, numbers, percentages, and "
                            "ranges instead of '$...$' to conserve GitHub's 2000-brace budget."
                        ),
                        snippet=_snippet(seg[sp.start : sp.end]),
                    )
                )

        for lk in links:
            if lk.text_start <= sp.start and sp.end <= lk.text_end:
                issues.append(
                    MathIssue(
                        path=path,
                        line=line_no,
                        column=col,
                        rule="math-in-link",
                        message=(
                            "Do not put '$...$' inside Markdown link text [...](...); use plain "
                            "Unicode like CO₂ or move '$...$' outside the brackets."
                        ),
                        snippet=_snippet(seg[sp.start : sp.end]),
                    )
                )
                break

        for em_s, em_e in em_spans:
            if em_s <= sp.start and sp.end <= em_e:
                issues.append(
                    MathIssue(
                        path=path,
                        line=line_no,
                        column=col,
                        rule="math-in-italics",
                        message=(
                            "Do not wrap '$...$' inside *...* or _..._ italics (GitHub disables "
                            "math inside <em>); close italics before '$' and reopen after."
                        ),
                        snippet=_snippet(seg[sp.start : sp.end]),
                    )
                )
                break

        for st_s, _st_e in strong_spans:
            if st_s == sp.start:
                issues.append(
                    MathIssue(
                        path=path,
                        line=line_no,
                        column=col,
                        rule="bold-starts-with-math",
                        message=(
                            "Do not start a bold span (**...**) with '$'; move math outside the "
                            "bold markers (e.g., '$N = 2$ **baseline**')."
                        ),
                        snippet=_snippet(seg[sp.start : sp.end]),
                    )
                )
                break

    return True


def _next_continues_ordered_list(
    lines: list[str], close_idx: int, ordered_frame: _ListFrame
) -> bool:
    for idx in range(close_idx + 1, len(lines)):
        line = lines[idx]
        if not line.strip():
            continue
        if _ORDERED_LIST_RE.match(line):
            return True
        if (
            _HEADING_RE.match(line)
            or _THEMATIC_BREAK_RE.match(line)
            or _FENCE_OPEN_RE.match(line)
        ):
            return False
        return _leading_spaces(line) >= ordered_frame.content_col
    return False


def _ordered_frame_on_stack(list_stack: list[_ListFrame]) -> _ListFrame | None:
    for frame in reversed(list_stack):
        if frame.kind == "ordered":
            return frame
    return None


def _strip_leading_block_marker(line: str) -> tuple[str, int]:
    """Strip list marker so prose scanner does not see '*' or '-' markers."""
    for pat in (_ORDERED_LIST_RE, _BULLET_LIST_RE):
        m = pat.match(line)
        if m and m.lastindex is not None:
            text_part = m.group(m.lastindex)
            prefix_len = len(line) - len(text_part)
            return text_part, prefix_len + 1
    return line, 1


def _finalize_display_block(
    *,
    body: str,
    open_line: int,
    open_col: int,
    line_starts: list[tuple[int, int]],
    in_ordered_list: bool,
    path: pathlib.Path,
    issues: list[MathIssue],
    block_costs: list[int],
) -> None:
    cost = 1 + body.count("{")
    block_costs.append(cost)
    if cost > MAX_BLOCK_BRACE_UNITS:
        issues.append(
            MathIssue(
                path=path,
                line=open_line,
                column=open_col,
                rule="block-brace-budget",
                message=f"Display math block uses {cost}/{MAX_BLOCK_BRACE_UNITS} brace units.",
                snippet=_snippet(body),
            )
        )
    if in_ordered_list:
        issues.append(
            MathIssue(
                path=path,
                line=open_line,
                column=open_col,
                rule="display-in-numbered-list",
                message=(
                    "Do not place $$ display blocks inside numbered lists (breaks ordered-list "
                    "numbering / MD029); prefer top-level paragraphs or #### subheadings."
                ),
                snippet=_snippet(body),
            )
        )
    _check_math_body(
        body, is_display=True, path=path, line_starts=line_starts, issues=issues
    )


def check_markdown(
    text: str, path: pathlib.Path = pathlib.Path("<stdin>")
) -> FileReport:
    """Analyze Markdown text for all GEMINI.md LaTeX portability issues."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = normalized.split("\n")
    if normalized.endswith("\n"):
        raw_lines.pop()

    issues: list[MathIssue] = []
    block_costs: list[int] = []

    for idx, raw_line in enumerate(raw_lines):
        col_pos = raw_line.find("\u200b")
        while col_pos != -1:
            issues.append(
                MathIssue(
                    path=path,
                    line=idx + 1,
                    column=col_pos + 1,
                    rule="zero-width-space",
                    message="GitHub rejects zero-width spaces (U+200B) in Markdown.",
                    snippet=_snippet(raw_line),
                )
            )
            col_pos = raw_line.find("\u200b", col_pos + 1)

    lines, fenced_lines = _strip_comments_and_fences(raw_lines, path, issues)

    list_stack: list[_ListFrame] = []
    saw_blank = False
    prev_nonblank_text = ""

    para_lines: list[tuple[int, str, int]] = []
    in_display = False
    disp_open_line = 0
    disp_open_col = 1
    disp_lines: list[str] = []
    disp_line_starts: list[tuple[int, int]] = []
    disp_cursor = 0
    disp_in_ordered = False

    def _flush_paragraph() -> None:
        if not para_lines:
            return
        if len(para_lines) == 1 and para_lines[0][1].lstrip(" ").startswith("|"):
            ln, ln_text, col_off = para_lines[0]
            has_math = False
            for cell_text, cell_starts in _split_table_cells(ln_text, ln, col_off):
                if _process_inline_segment(
                    cell_text, cell_starts, path, issues, block_costs
                ):
                    has_math = True
        else:
            joined_parts: list[str] = []
            starts: list[tuple[int, int]] = []
            cursor = 0
            for ln, ln_text, col_off in para_lines:
                starts.append((ln, cursor - (col_off - 1)))
                joined_parts.append(ln_text)
                cursor += len(ln_text) + 1
            has_math = _process_inline_segment(
                "\n".join(joined_parts), starts, path, issues, block_costs
            )
        if has_math and list_stack:
            list_stack[-1].item_has_inline_math = True
        para_lines.clear()

    def _emit_indent_issue(line_no: int, col: int, line_text: str) -> None:
        if list_stack and list_stack[-1].item_has_inline_math:
            msg = (
                "Indented '$$' inside a list item whose preceding paragraph contains inline "
                "'$...$' fails to render on GitHub cmark-gfm; place '$$' at column 0."
            )
        else:
            msg = "Place '$$' at column 0 (do not indent display math delimiters)."
        issues.append(
            MathIssue(
                path=path,
                line=line_no,
                column=col,
                rule="indented-display-fence",
                message=msg,
                snippet=_snippet(line_text),
            )
        )

    for idx, line in enumerate(lines):
        line_no = idx + 1
        if idx in fenced_lines:
            _flush_paragraph()
            if list_stack and _leading_spaces(raw_lines[idx]) == 0 and saw_blank:
                list_stack.clear()
            continue

        if in_display:
            close_pos = _find_unescaped_double_dollar(line)
            if close_pos is None:
                disp_lines.append(line)
                disp_line_starts.append((line_no, disp_cursor))
                disp_cursor += len(line) + 1
                continue

            before_close = line[:close_pos]
            after_close = line[close_pos + 2 :]
            if before_close:
                disp_lines.append(before_close)
                disp_line_starts.append((line_no, disp_cursor))
                disp_cursor += len(before_close) + 1

            if line.strip() != "$$":
                issues.append(
                    MathIssue(
                        path=path,
                        line=line_no,
                        column=close_pos + 1,
                        rule="display-fence-not-own-line",
                        message="Closing '$$' must be on its own line.",
                        snippet=_snippet(line),
                    )
                )
            elif _leading_spaces(line) > 0:
                _emit_indent_issue(line_no, _leading_spaces(line) + 1, line)

            if idx + 1 < len(lines) and lines[idx + 1].strip() != "":
                issues.append(
                    MathIssue(
                        path=path,
                        line=line_no,
                        column=close_pos + 1,
                        rule="display-missing-blank-line",
                        message="Closing '$$' must be followed by a blank line.",
                        snippet=_snippet(line),
                    )
                )

            ordered_frame = _ordered_frame_on_stack(list_stack)
            in_ordered = (
                disp_in_ordered
                and ordered_frame is not None
                and (
                    disp_open_col > 1
                    or prev_nonblank_text.rstrip().endswith(":")
                    or _next_continues_ordered_list(lines, idx, ordered_frame)
                )
            )
            body = "\n".join(disp_lines)
            _finalize_display_block(
                body=body,
                open_line=disp_open_line,
                open_col=disp_open_col,
                line_starts=disp_line_starts,
                in_ordered_list=in_ordered,
                path=path,
                issues=issues,
                block_costs=block_costs,
            )
            in_display = False
            disp_lines.clear()
            disp_line_starts.clear()
            disp_cursor = 0
            saw_blank = False
            if after_close.strip():
                para_lines.append((line_no, after_close, close_pos + 3))
            continue

        stripped = line.strip()
        if not stripped:
            _flush_paragraph()
            saw_blank = True
            continue

        dd_pos = _outside_code_has_double_dollar(line)
        if dd_pos is not None:
            _flush_paragraph()
            if idx > 0 and lines[idx - 1].strip() != "":
                issues.append(
                    MathIssue(
                        path=path,
                        line=line_no,
                        column=dd_pos + 1,
                        rule="display-missing-blank-line",
                        message="Opening '$$' must be preceded by a blank line.",
                        snippet=_snippet(line),
                    )
                )

            ordered_frame = _ordered_frame_on_stack(list_stack)
            close_same_line = _find_unescaped_double_dollar(line, dd_pos + 2)
            if close_same_line is not None:
                issues.append(
                    MathIssue(
                        path=path,
                        line=line_no,
                        column=dd_pos + 1,
                        rule="display-fence-not-own-line",
                        message="Place opening and closing '$$' on their own separate lines.",
                        snippet=_snippet(line),
                    )
                )
                if dd_pos > 0 and line[:dd_pos].strip() == "":
                    _emit_indent_issue(line_no, dd_pos + 1, line)
                if idx + 1 < len(lines) and lines[idx + 1].strip() != "":
                    issues.append(
                        MathIssue(
                            path=path,
                            line=line_no,
                            column=close_same_line + 1,
                            rule="display-missing-blank-line",
                            message="Closing '$$' must be followed by a blank line.",
                            snippet=_snippet(line),
                        )
                    )
                in_ordered = ordered_frame is not None and (
                    dd_pos > 0
                    or prev_nonblank_text.rstrip().endswith(":")
                    or _next_continues_ordered_list(lines, idx, ordered_frame)
                )
                body = line[dd_pos + 2 : close_same_line]
                _finalize_display_block(
                    body=body,
                    open_line=line_no,
                    open_col=dd_pos + 1,
                    line_starts=[(line_no, -(dd_pos + 2))],
                    in_ordered_list=in_ordered,
                    path=path,
                    issues=issues,
                    block_costs=block_costs,
                )
                saw_blank = False
                continue

            if stripped != "$$":
                issues.append(
                    MathIssue(
                        path=path,
                        line=line_no,
                        column=dd_pos + 1,
                        rule="display-fence-not-own-line",
                        message="Opening '$$' must be on its own line.",
                        snippet=_snippet(line),
                    )
                )
            if dd_pos > 0:
                _emit_indent_issue(line_no, dd_pos + 1, line)

            in_display = True
            disp_open_line = line_no
            disp_open_col = dd_pos + 1
            disp_in_ordered = ordered_frame is not None
            disp_cursor = 0
            after_open = line[dd_pos + 2 :]
            if after_open:
                disp_lines.append(after_open)
                disp_line_starts.append((line_no, -(dd_pos + 2)))
                disp_cursor += len(after_open) + 1
            saw_blank = False
            continue

        # Regular Markdown structural block updates
        leading = _leading_spaces(line)
        if (
            _HEADING_RE.match(line)
            or _THEMATIC_BREAK_RE.match(line)
            or (
                _BLOCKQUOTE_RE.match(line)
                and leading < (list_stack[-1].content_col if list_stack else 4)
            )
        ):
            _flush_paragraph()
            list_stack.clear()
            para_lines.append((line_no, line, 1))
            _flush_paragraph()
            prev_nonblank_text = line
            saw_blank = False
            continue

        ord_match = _ORDERED_LIST_RE.match(line)
        bul_match = _BULLET_LIST_RE.match(line)
        if ord_match and (not para_lines or saw_blank or ord_match.group(2) == "1"):
            _flush_paragraph()
            content_col = (
                len(ord_match.group(1))
                + len(ord_match.group(2))
                + len(ord_match.group(3))
                + len(ord_match.group(4))
            )
            while list_stack and list_stack[-1].content_col > leading:
                list_stack.pop()
            if (
                list_stack
                and list_stack[-1].kind == "ordered"
                and list_stack[-1].indent == leading
            ):
                list_stack[-1] = _ListFrame("ordered", leading, content_col)
            else:
                list_stack.append(_ListFrame("ordered", leading, content_col))
            text_part, col_off = _strip_leading_block_marker(line)
            para_lines.append((line_no, text_part, col_off))
            prev_nonblank_text = line
            saw_blank = False
            continue

        if bul_match:
            _flush_paragraph()
            content_col = len(bul_match.group(1)) + 1 + len(bul_match.group(3))
            while list_stack and list_stack[-1].content_col > leading:
                list_stack.pop()
            if (
                list_stack
                and list_stack[-1].kind == "bullet"
                and list_stack[-1].indent == leading
            ):
                list_stack[-1] = _ListFrame("bullet", leading, content_col)
            else:
                list_stack.append(_ListFrame("bullet", leading, content_col))
            text_part, col_off = _strip_leading_block_marker(line)
            para_lines.append((line_no, text_part, col_off))
            prev_nonblank_text = line
            saw_blank = False
            continue

        if saw_blank:
            _flush_paragraph()
            while list_stack and leading < list_stack[-1].content_col:
                list_stack.pop()
        elif line.lstrip(" ").startswith("|") or (
            para_lines and para_lines[0][1].lstrip(" ").startswith("|")
        ):
            _flush_paragraph()

        para_lines.append((line_no, line, 1))
        prev_nonblank_text = line
        saw_blank = False

    if in_display:
        issues.append(
            MathIssue(
                path=path,
                line=disp_open_line,
                column=disp_open_col,
                rule="unclosed-display-math",
                message="Unclosed '$$' display math block reached end of file.",
                snippet=_snippet(raw_lines[disp_open_line - 1]),
            )
        )
    else:
        _flush_paragraph()

    total_units = sum(block_costs)
    peak_units = max(block_costs, default=0)
    if total_units > MAX_FILE_BRACE_UNITS:
        issues.append(
            MathIssue(
                path=path,
                line=1,
                column=1,
                rule="file-brace-budget",
                message=(
                    f"File uses {total_units}/{MAX_FILE_BRACE_UNITS} brace units across "
                    f"{len(block_costs)} math blocks."
                ),
                snippet=f"{total_units}/{MAX_FILE_BRACE_UNITS} brace units",
            )
        )

    issues.sort(key=lambda item: (item.line, item.column, item.rule))
    return FileReport(
        path=path,
        brace_units=total_units,
        max_block_units=peak_units,
        block_count=len(block_costs),
        issues=tuple(issues),
    )


def check_file(path: pathlib.Path) -> FileReport:
    """Read a Markdown file and return its math portability report."""
    return check_markdown(path.read_text(encoding="utf-8"), path=path)


def _resolve_paths(raw_paths: Sequence[str]) -> list[pathlib.Path]:
    if not raw_paths:
        return sorted(pathlib.Path("doc").glob("*.md"))
    resolved: list[pathlib.Path] = []
    for item in raw_paths:
        target = pathlib.Path(item)
        if target.is_dir():
            resolved.extend(sorted(target.glob("*.md")))
        else:
            resolved.append(target)
    return resolved


def main(argv: Sequence[str] | None = None) -> int:
    """Run Markdown LaTeX portability checks on target files and report all occurrences."""
    parser = argparse.ArgumentParser(
        description="Check Markdown files for GEMINI.md LaTeX portability problems."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Markdown files or directories to check (default: doc/*.md).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    paths = _resolve_paths(args.paths)
    total_issues = 0
    for path in paths:
        report = check_file(path)
        print(
            f"{report.path}: {report.brace_units}/{MAX_FILE_BRACE_UNITS} brace units "
            f"(max block {report.max_block_units}/{MAX_BLOCK_BRACE_UNITS}, "
            f"{len(report.issues)} issue(s))"
        )
        for issue in report.issues:
            print(
                f"  {issue.path}:{issue.line}:{issue.column}: "
                f"[{issue.rule}] {issue.message} | {issue.snippet}"
            )
        total_issues += len(report.issues)

    print(f"Checked {len(paths)} file(s): {total_issues} portability issue(s) found.")
    return 1 if total_issues > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
