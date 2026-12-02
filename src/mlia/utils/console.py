# SPDX-FileCopyrightText: Copyright 2022-2023, 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Console output utility functions."""

from __future__ import annotations

import locale
import shutil
import sys
import unicodedata
from typing import Iterable

from rich.console import Console, RenderableType
from rich.table import Table, box
from rich.text import Text


def escape_control_characters(value: str) -> str:
    """Display untrusted text without emitting terminal control characters."""
    return "".join(
        ascii(char)[1:-1] if unicodedata.category(char).startswith("C") else char
        for char in value
    )


def create_section_header(
    section_name: str | None = None, length: int | None = None, sep: str = "-"
) -> str:
    """Return section header."""
    if length is None:
        length = _output_width()

    if not section_name:
        content = sep * length
    else:
        before = 3
        spaces = 2
        after = length - (len(section_name) + before + spaces)
        if after < 0:
            raise ValueError("Section name too long")
        content = f"{sep * before} {section_name} {sep * after}"

    return f"\n{content}\n"


def apply_style(value: str, style: str) -> str:
    """Apply style to the value."""
    return f"[{style}]{value}"


def style_improvement(result: bool) -> str:
    """Return different text style based on result."""
    return "green" if result else "yellow"


def produce_table(
    rows: Iterable,
    headers: list[str] | None = None,
    table_style: str = "default",
) -> str:
    """Represent data in tabular form."""
    table = _get_table(table_style)

    if headers:
        table.show_header = True
        for header in headers:
            table.add_column(header)

    for row in rows:
        table.add_row(*row)

    return _convert_to_text(table)


def _supports_unicode_output() -> bool:
    """Return whether the active output encoding supports table borders."""
    encoding = (
        getattr(sys.__stdout__, "encoding", None)
        or getattr(sys.stdout, "encoding", None)
        or locale.getpreferredencoding(False)
        or "utf-8"
    )
    try:
        "┌─┬┐├┼┤└┴┘│╞═╡".encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return False
    return True


def _get_table(table_style: str) -> Table:
    """Get Table instance for the provided style."""
    if table_style == "default":
        return Table(
            show_header=False,
            show_lines=True,
            box=(
                box.SQUARE_DOUBLE_HEAD
                if _supports_unicode_output()
                else box.ASCII_DOUBLE_HEAD
            ),
        )

    if table_style == "nested":
        return Table(
            show_header=False,
            box=None,
            padding=(0, 1, 0, 0),  # (top, right, bottom, left)
        )

    if table_style == "no_borders":
        return Table(show_header=False, box=None)

    raise ValueError(f"Table style {table_style} is not supported.")


def _convert_to_text(*renderables: RenderableType) -> str:
    """Convert renderable object to text."""
    console = Console(width=_output_width())
    with console.capture() as capture:
        for item in renderables:
            console.print(item)

    text = capture.get()
    return text.rstrip()


def _output_width() -> int:
    """Return the width to use rhen rendering console output."""
    if sys.stdout.isatty():
        return shutil.get_terminal_size().columns

    return 120


def remove_ascii_codes(value: str) -> str:
    """Decode and remove ASCII codes."""
    text = Text.from_ansi(value)
    return text.plain
