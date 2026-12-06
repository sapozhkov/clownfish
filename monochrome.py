"""Achromatic terminal treatments for the clownfish aquarium."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Tone:
    shadow: float
    highlight: float
    glyphs: str = ""  # Ordered by optical weight, with no blank cells.


@dataclass(frozen=True)
class Style:
    title: str
    skin: Tone
    band: Tone
    outline: Tone
    fins: Tone
    water: Tone
    anemone: Tone
    reef: Tone
    particles: Tone
    spotlight: bool = False
    anemone_rim: Tone | None = None


_STYLES = {
    1: Style(
        "Silver",
        skin=Tone(.25, .76), band=Tone(.79, 1), outline=Tone(.40, .85),
        fins=Tone(.39, .81), water=Tone(.11, .34), anemone=Tone(.15, .65),
        reef=Tone(.15, .52), particles=Tone(.27, .80),
    ),
    2: Style(
        "White stripes",
        skin=Tone(.17, .43, ".:;i"), band=Tone(.91, 1, "#@"), outline=Tone(.28, .75),
        fins=Tone(.34, .77), water=Tone(.12, .27, ".:"), anemone=Tone(.19, .54, ".:;o"),
        reef=Tone(.14, .38, ".:;"), particles=Tone(.19, .65, ".+*"),
    ),
    3: Style(
        "Linocut",
        skin=Tone(.72, 1, "#%&@"), band=Tone(.26, .42, ".:,"), outline=Tone(.62, .95),
        fins=Tone(.50, .96), water=Tone(.12, .35, ".,"), anemone=Tone(.42, .81, ";=+#"),
        reef=Tone(.29, .61, ".:+#"), particles=Tone(.29, .70, ".+"),
    ),
    4: Style(
        "Hatching",
        skin=Tone(.40, .73, "-~=+"), band=Tone(.78, 1, "=H"), outline=Tone(.60, 1),
        fins=Tone(.57, .94), water=Tone(.21, .43, ".'-"), anemone=Tone(.22, .68, "/=x"),
        reef=Tone(.17, .57, ".-="), particles=Tone(.32, .78, ".+"),
    ),
    5: Style(
        "Stipple",
        skin=Tone(.56, .84, ".:;o"), band=Tone(.85, 1, "oO0"), outline=Tone(.38, .72),
        fins=Tone(.40, .76), water=Tone(.18, .34, "."), anemone=Tone(.34, .72, ".:oO"),
        reef=Tone(.23, .52, ".:o"), particles=Tone(.37, .76, "ox*"),
    ),
    6: Style(
        "Overhead beam",
        skin=Tone(.28, .85), band=Tone(.84, 1), outline=Tone(.37, .88),
        fins=Tone(.42, .89), water=Tone(.20, .84), anemone=Tone(.20, .94),
        reef=Tone(.14, .68), particles=Tone(.35, 1), spotlight=True,
    ),
    7: Style(
        "X-ray",
        skin=Tone(.20, .41, ".:"), band=Tone(.72, .92, "+*"), outline=Tone(.86, 1),
        fins=Tone(.65, 1), water=Tone(.11, .23, "."), anemone=Tone(.16, .34, ".:"),
        reef=Tone(.17, .34, ".:"), particles=Tone(.30, .71, ".+"), anemone_rim=Tone(.43, .77),
    ),
    8: Style(
        "White reef",
        skin=Tone(.35, .64, ":;x"), band=Tone(.83, 1, "#@"), outline=Tone(.35, .74),
        fins=Tone(.36, .74), water=Tone(.21, .38, "."), anemone=Tone(.48, 1, "oO0@"),
        reef=Tone(.27, .71, ":;*"), particles=Tone(.32, .85, ".o+"),
    ),
    9: Style(
        "Mosaic",
        skin=Tone(.54, .76, "xXMW"), band=Tone(.88, 1, "%@"), outline=Tone(.46, .86),
        fins=Tone(.42, .84), water=Tone(.11, .26, ".+"), anemone=Tone(.30, .72, "+xXH"),
        reef=Tone(.28, .65, ".+xX"), particles=Tone(.30, .68, "+X"),
    ),
    10: Style(
        "Phosphor",
        skin=Tone(.26, .61, ".+x"), band=Tone(.76, 1, "+#*"), outline=Tone(.49, .89),
        fins=Tone(.56, .91), water=Tone(.20, .51, ".+*"), anemone=Tone(.23, .91, ".+*"),
        reef=Tone(.16, .48, ".+*"), particles=Tone(.42, 1, "+*"),
    ),
}
STYLES = {number: style.title for number, style in _STYLES.items()}


def _glyph_ids(symbols):
    return np.array([ord(symbol) - 32 for symbol in symbols])


_FISH_OUTLINE = _glyph_ids("_-()/\\|")
_SCENE_STROKE = _glyph_ids("_-()/\\|~")
_PREY = Tone(.57, 1)


def _unit(values, start, end):
    return np.clip((values - start) / (end - start), 0.0, 1.0)


def render_mono(chars, ink, owner, style):
    """Return a new character grid and gray RGB ink for one style number.

    The owner grid holds water, fish body, fins, anemone, reef, particles,
    and prey in that order (0 through 6). Z-order is already resolved.
    """
    look = _STYLES[style]
    output = chars.copy()
    gray = np.zeros(chars.shape, dtype=ink.dtype)
    active = chars != 0
    red, green, blue = np.moveaxis(ink, -1, 0)
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue

    def draw(mask, tone, value, glyph_mask=None):
        gray[mask] = tone.shadow + (tone.highlight - tone.shadow) * value[mask]
        if tone.glyphs:
            fill = mask if glyph_mask is None else mask & glyph_mask
            ranks = np.rint(value[fill] * (len(tone.glyphs) - 1)).astype(int)
            output[fill] = _glyph_ids(tone.glyphs)[ranks]

    scene_fill = ~np.isin(chars, _SCENE_STROKE)
    for tag, tone, source_range in (
        (0, look.water, (.10, .47)),
        (2, look.fins, (.15, .87)),
        (3, look.anemone, (.08, .57)),
        (4, look.reef, (.05, .52)),
        (5, look.particles, (.08, .63)),
        (6, _PREY, (.20, .92)),
    ):
        draw(active & (owner == tag), tone, _unit(luminance, *source_range), scene_fill)

    body = active & (owner == 1)
    outline = body & np.isin(chars, _FISH_OUTLINE)
    # Blue separates the pale bands from orange skin even in side light.
    white = blue >= .65
    # Keep the original small glyphs and darker values at the pupil and band rims.
    marking = red < .39
    fill = body & ~outline & ~marking
    draw(fill & ~white, look.skin, _unit(luminance, .19, .60))
    draw(fill & white, look.band, _unit(luminance, .65, 1))
    draw(body & marking & ~outline, Tone(.15, .37), _unit(luminance, .12, .32))
    draw(outline, look.outline, _unit(luminance, .20, .85))

    if look.anemone_rim is not None:
        rims = active & (owner == 3) & ~scene_fill
        draw(rims, look.anemone_rim, _unit(luminance, .08, .57))

    if look.spotlight:
        rows, cols = chars.shape
        y, x = np.linspace(0, 1, rows)[:, None], np.linspace(0, 1, cols)[None, :]
        beam = np.exp(-((x - (.17 + .62 * y)) / .16) ** 2)
        floor = np.where(body | (owner == 2) | (owner == 6), .78, .34)
        gray *= floor + (1 - floor) * beam
        rays = active & (owner == 0) & ~scene_fill
        gray[rays] += .46 * beam[rays] * (1 - gray[rays])

    return output, np.repeat(gray[..., None], 3, axis=-1)
