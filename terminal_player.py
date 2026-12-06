"""Play a renderer's ASCII character grid in an ANSI terminal."""

import math
import os
import re
import sys
import time

import numpy as np


def rgb_rows(colors):
    return (np.clip(colors, 0, 1) * 255).astype(np.uint8).tolist()


def ansi_frame(chars, ink):
    """Encode glyph IDs (ASCII minus 32) and RGB colors on a 0–1 scale."""
    parts = []
    previous_ink = None
    for row, (glyphs, rgb) in enumerate(zip(chars.tolist(), rgb_rows(ink))):
        if row:
            parts.append("\x1b[E")
        for glyph, color in zip(glyphs, rgb):
            if glyph and color != previous_ink:
                red, green, blue = color
                parts.append(f"\x1b[38;2;{red};{green};{blue}m")
                previous_ink = color
            parts.append(chr(glyph + 32))
    return "".join(parts)


def play_terminal(frame_at, *, fps, duration=None):
    """Play glyph and color layers. A responsive renderer takes (time, cols, rows)."""
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        raise SystemExit("Terminal playback duration must be a positive number.")
    output = sys.stdout
    if not output.isatty():
        raise SystemExit("Run terminal playback directly in a terminal.")

    fd = output.fileno()
    linux_console = sys.platform == "linux" and re.fullmatch(r"/dev/tty[1-9][0-9]*", os.ttyname(fd))
    enter = "\x1b7" if linux_console else "\x1b[?1049h"
    leave = "\x1b[2J\x1b8" if linux_console else "\x1b[?1049l"
    previous_size = None
    try:
        output.write(enter + "\x1b[?25l\x1b[48;2;0;0;0m")
        output.flush()
        start = None
        index = 0
        while duration is None or index / fps < duration:
            size = os.get_terminal_size(fd)
            cols = max(1, (size.columns or 80) - 1)
            rows = max(1, (size.lines or 24) - 1)
            visible = frame_at(index / fps, cols, rows)
            if start is None:
                start = time.monotonic()
            if size != previous_size:
                output.write("\x1b[48;2;0;0;0m\x1b[2J")
                previous_size = size
            output.write("\x1b[1;1H" + ansi_frame(*visible))
            output.flush()

            elapsed = time.monotonic() - start
            # Skip overdue frames so rendering delays do not slow the scene.
            index = max(index + 1, int(elapsed * fps))
            next_frame = index / fps if duration is None else min(index / fps, duration)
            delay = next_frame - elapsed
            if delay > 0:
                time.sleep(delay)
    except KeyboardInterrupt:
        pass
    finally:
        output.write("\x1b[0m" + leave + "\x1b[?25h")
        output.flush()
