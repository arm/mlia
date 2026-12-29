# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Classified logging boundary gateways."""

from __future__ import annotations

import ctypes
import logging
import sys
from pathlib import Path


def flush_native_stream(fd: int) -> None:
    """Flush only the C standard stream whose descriptor is changing on Linux."""
    if sys.platform != "linux" or fd not in (1, 2):
        return
    libc = ctypes.CDLL(None)
    stream = ctypes.c_void_p.in_dll(libc, "stdout" if fd == 1 else "stderr")
    libc.fflush(stream)


def create_file_handler(
    file_path: str | Path, *, delay: bool = True
) -> logging.FileHandler:
    """Create a handler for logs written to a user-requested file."""
    return logging.FileHandler(file_path, delay=delay)
