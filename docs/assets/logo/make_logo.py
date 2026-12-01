#!/usr/bin/env python3
"""Write the TND logo files: SVG masters, and PNGs rendered from them with rsvg-convert.

    python3 docs/assets/logo/make_logo.py

The TND mark is a graphics card, drawn with the IturAI mark's stroke, caps and colours. Three
request lines (teal, copper, blue) enter through the I/O bracket; the die window shows the paged KV
pool, where each request owns a different number of pages (2, 3, 1) and the dim pages are free; the
fan's blades turn in the three colours and the PCIe fingers are copper. The README banner is a single SVG: the mark, the name, the slogan, and
"by IturAI" with the company mark, on a gradient card with a dot grid and soft glows. The geometry
below is the whole design; change it here and re-run.

Outputs, next to this file:
  tnd-mark.svg / .png        the mark alone, an ink that reads on light and dark pages
  tnd-logo-dark.svg / .png   the README banner for dark pages
  tnd-logo-light.svg / .png  the README banner for light pages
  iturai-dark.svg / .png     the IturAI company mark + wordmark for dark pages
  iturai-light.svg / .png    the same for light pages
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The TND mark: a graphics card, drawn as a child of the IturAI mark. Its three request lines
# (teal, copper, blue) enter through the I/O bracket the way IturAI's signal lines do: teal drops in
# from above, copper runs straight, blue rises from below. The card's die window shows the paged
# KV pool: each request owns a different number of pages (2, 3 and 1); the dim pages are free. The
# fan's blades turn in the three colours, and the PCIe fingers along the bottom edge are copper.
MARK_W, MARK_H = 300, 160
PINS_IN = [("teal", "M 6 30 H 18 L 34 52 H 44"),
           ("copper", "M 6 80 H 44"),
           ("blue", "M 6 130 H 18 L 34 108 H 44")]
BRACKET = (44, 12, 12, 136, 4)             # x, y, w, h, rx: the I/O bracket
CARD = (56, 22, 236, 112, 18)              # the card body
WINDOW = (74, 36, 88, 84, 12)              # the die window
PAGE, PAGE_GAP, PAGE_R = 20, 6, 4
PAGE_X0, PAGE_Y0 = 85, 45                  # (88 - 3*20 - 2*6) / 2 = 8 inside the window, plus its stroke
PAGES = [("teal", 2), ("copper", 3), ("blue", 1)]
FAN = (230, 78, 42)                        # cx, cy, r
FAN_BLADE = "M 0 -9 C 13 -14 24 -26 20 -38 C 9 -37 2 -25 0 -9 Z"
FINGERS = (104, 134, 7, 4, 12, 9)          # x0, y, w, gap, h, count

THEMES = {
    "mark": dict(ink="#6e7781", die=None, free_op=0.28),
    "dark": dict(ink="#e6edf3", die="#111a2b", free_op=0.20, bg0="#0f1a30", bg1="#0a0e17",
                 dots="#c9d1d9", dots_op=0.07, text="#f0f4f8", sub="#9aa7b8", kicker="#01A99F",
                 glow_op=0.30, by="#8b98a9", iturai_ink="#F6F6F4"),
    "light": dict(ink="#191B1E", die="#ffffff", free_op=0.16, bg0="#ffffff", bg1="#eef3f8",
                  dots="#191B1E", dots_op=0.06, text="#191B1E", sub="#57606a", kicker="#00857e",
                  glow_op=0.16, by="#6e7781", iturai_ink="#191B1E"),
}

WORDMARK = "TensorNativeDriver"
SLOGAN = "Any model. Any GPU. It configures itself."
KICKER = "EVERY LAYER MAPPED TO ITS FASTEST KERNEL, ON EVERY GPU"
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
BANNER_FONT = f"Inter, {FONT}"

# The banner: one card that carries the mark, the name, the slogan, and IturAI as the maker.
BAN_W, BAN_H, BAN_R = 1160, 300, 28
MARK_SCALE = 1.15
MARK_X = 56
TEXT_X = MARK_X + MARK_W * MARK_SCALE + 40


def mark_parts(t: dict) -> list[str]:
    """The mark's SVG elements in its own MARK_W x MARK_H units."""
    colour = {"teal": ITURAI_TEAL, "copper": ITURAI_COPPER, "blue": ITURAI_BLUE}
    ink = t["ink"]
    fill = t["die"] or "none"
    out = ['<g fill="none" stroke-width="12" stroke-linecap="round" stroke-linejoin="round">']
    for c, d in PINS_IN:
        out.append(f'<path d="{d}" stroke="{colour[c]}"/>')
    out.append("</g>")
    x0, y, w, gap, h, n = FINGERS
    for i in range(n):
        out.append(f'<rect x="{x0 + i * (w + gap)}" y="{y}" width="{w}" height="{h}" rx="1.5" fill="{ITURAI_COPPER}"/>')
    x, y, w, h, rx = BRACKET
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{ink}"/>')
    x, y, w, h, rx = CARD
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{ink}" stroke-width="8"/>')
    x, y, w, h, rx = WINDOW
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="none" stroke="{ink}" stroke-width="5"/>')
    for row, (c, used) in enumerate(PAGES):
        for col in range(3):
            px = PAGE_X0 + col * (PAGE + PAGE_GAP)
            py = PAGE_Y0 + row * (PAGE + PAGE_GAP)
            if col < used:
                out.append(f'<rect x="{px}" y="{py}" width="{PAGE}" height="{PAGE}" rx="{PAGE_R}" fill="{colour[c]}"/>')
            else:
                out.append(f'<rect x="{px}" y="{py}" width="{PAGE}" height="{PAGE}" rx="{PAGE_R}" fill="{ink}" '
                           f'fill-opacity="{t["free_op"]}"/>')
    cx, cy, r = FAN
    out.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{ink}" stroke-width="6"/>')
    order = ["teal", "copper", "blue"] * 2
    out.append(f'<g transform="translate({cx} {cy})">')
    for i, c in enumerate(order):
        out.append(f'<path d="{FAN_BLADE}" fill="{colour[c]}" transform="rotate({i * 60})"/>')
    out.append(f'<circle r="9" fill="{ink}"/></g>')
    return out


def iturai_inline(x: float, y: float, height: float, ink: str) -> list[str]:
    """The IturAI mark + wordmark (the same paths as `iturai_svg`) placed at (x, y), ``height`` tall."""
    s = height / ITURAI_H
    out = [f'<g transform="translate({x} {y}) scale({s:.4f}) translate(-2 {-ITURAI_Y0})">',
           '<g fill="none" stroke-width="12" stroke-linecap="round" stroke-linejoin="round">']
    for d, colour, extra in ITURAI_PATHS:
        out.append(f'<path d="{d}" stroke="{ink if colour == "ink" else colour}"{extra}/>')
    out.append("</g>")
    out.append(f'<text x="{238 + ITURAI_GAP}" y="113" font-family="{BANNER_FONT}" font-size="{ITURAI_FONT_SIZE}" '
               f'font-weight="600" letter-spacing="-2.76" fill="{ink}">Itur<tspan fill="{ITURAI_BLUE}">A</tspan>'
               f'<tspan fill="{ITURAI_COPPER}">I</tspan></text>')
    out.append("</g>")
    return out


def svg(theme: str, with_text: bool) -> str:
    t = THEMES[theme]
    if not with_text:
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {MARK_W} {MARK_H}" width="{MARK_W}" '
                 f'height="{MARK_H}" role="img" aria-label="TensorNativeDriver mark">', "<title>TensorNativeDriver</title>"]
        parts += mark_parts(t)
        parts.append("</svg>")
        return "\n".join(parts) + "\n"
    w, h, r = BAN_W, BAN_H, BAN_R
    mark_y = (h - MARK_H * MARK_SCALE) / 2
    glow_cx, glow_cy = MARK_X + 120 * MARK_SCALE, h / 2
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
             f'aria-label="TensorNativeDriver, by IturAI: {SLOGAN}">', f"<title>TensorNativeDriver by IturAI</title>",
             "<defs>",
             f'<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{t["bg0"]}"/>'
             f'<stop offset="1" stop-color="{t["bg1"]}"/></linearGradient>',
             f'<pattern id="dots" width="24" height="24" patternUnits="userSpaceOnUse">'
             f'<circle cx="3" cy="3" r="1.4" fill="{t["dots"]}" fill-opacity="{t["dots_op"]}"/></pattern>',
             f'<radialGradient id="glowA"><stop offset="0" stop-color="{ITURAI_TEAL}" stop-opacity="{t["glow_op"]}"/>'
             f'<stop offset="1" stop-color="{ITURAI_TEAL}" stop-opacity="0"/></radialGradient>',
             f'<radialGradient id="glowB"><stop offset="0" stop-color="{ITURAI_BLUE}" stop-opacity="{t["glow_op"] * 0.8:.2f}"/>'
             f'<stop offset="1" stop-color="{ITURAI_BLUE}" stop-opacity="0"/></radialGradient>',
             f'<radialGradient id="glowC"><stop offset="0" stop-color="{ITURAI_COPPER}" stop-opacity="{t["glow_op"] * 0.5:.2f}"/>'
             f'<stop offset="1" stop-color="{ITURAI_COPPER}" stop-opacity="0"/></radialGradient>',
             f'<linearGradient id="edge" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{ITURAI_TEAL}" stop-opacity="0.75"/>'
             f'<stop offset="0.55" stop-color="{ITURAI_BLUE}" stop-opacity="0.55"/>'
             f'<stop offset="1" stop-color="{ITURAI_COPPER}" stop-opacity="0.65"/></linearGradient>',
             f'<clipPath id="card"><rect width="{w}" height="{h}" rx="{r}"/></clipPath>',
             "</defs>",
             f'<rect width="{w}" height="{h}" rx="{r}" fill="url(#bg)"/>',
             '<g clip-path="url(#card)">',
             f'<rect width="{w}" height="{h}" fill="url(#dots)"/>',
             f'<ellipse cx="{glow_cx}" cy="{glow_cy}" rx="300" ry="220" fill="url(#glowA)"/>',
             f'<ellipse cx="{glow_cx + 140}" cy="{h + 40}" rx="360" ry="200" fill="url(#glowB)"/>',
             f'<ellipse cx="{w - 120}" cy="-30" rx="380" ry="200" fill="url(#glowC)"/>',
             "</g>",
             f'<rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="{r - 1}" fill="none" stroke="url(#edge)" stroke-width="2"/>',
             f'<g transform="translate({MARK_X} {mark_y}) scale({MARK_SCALE})">']
    parts += mark_parts(t)
    parts.append("</g>")
    parts.append(f'<text x="{TEXT_X}" y="{h / 2 - 8}" font-family="{BANNER_FONT}" font-size="66" font-weight="700" '
                 f'letter-spacing="-1.6" fill="{t["text"]}">{WORDMARK}</text>')
    parts.append(f'<text x="{TEXT_X + 2}" y="{h / 2 + 38}" font-family="{BANNER_FONT}" font-size="28" '
                 f'fill="{t["sub"]}">{SLOGAN}</text>')
    parts.append(f'<text x="{TEXT_X + 2}" y="{h / 2 + 84}" font-family="{BANNER_FONT}" font-size="15" font-weight="600" '
                 f'letter-spacing="3" fill="{t["kicker"]}">{KICKER}</text>')
    # the maker, top right: "by" + the IturAI mark and wordmark
    by_h = 30
    by_w = ITURAI_W * by_h / ITURAI_H
    bx, by = w - 40 - by_w, 30
    parts.append(f'<text x="{bx - 12}" y="{by + by_h * 0.72}" text-anchor="end" font-family="{BANNER_FONT}" font-size="17" '
                 f'fill="{t["by"]}">by</text>')
    parts += iturai_inline(bx, by, by_h, t["iturai_ink"])
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


# The IturAI company mark, as the company site draws it (viewBox 2 26 236 108): three signal lines
# (teal, copper, blue) enter a triangle, an E inside it, three lines leave. Paths copied verbatim.
# On the site the triangle and the E are warm white on a dark page; the light variant draws them in
# the page's ink instead, or they would vanish on GitHub's white theme.
# The colours are IturAI's own, sampled from the company logo: teal, copper, blue and the ink.
ITURAI_TEAL, ITURAI_COPPER, ITURAI_BLUE = "#01A99F", "#DB6E23", "#0351E1"
ITURAI_INK = {"dark": "#F6F6F4", "light": "#191B1E"}
ITURAI_PATHS = [
    ("M 10 34 H 40 L 62 56 H 112", ITURAI_TEAL, ""),
    ("M 10 80 H 112", ITURAI_COPPER, ""),
    ("M 10 126 H 40 L 62 104 H 112", ITURAI_BLUE, ""),
    ("M 112 22 L 176 80 L 112 138 Z", "ink", ""),
    ("M 152 46 H 134 V 74 H 146 V 86 H 134 V 114 H 152", "ink", ' stroke-linecap="square" stroke-linejoin="miter"'),
    ("M 146 44 L 206 62", ITURAI_TEAL, ""),
    ("M 148 80 H 230", ITURAI_COPPER, ""),
    ("M 146 116 L 206 98", ITURAI_BLUE, ""),
]
# The site sets the wordmark at 1.5rem beside a 1.75rem-high mark with a 0.625rem gap. In the mark's
# 108-unit height that is a 92-unit font and a 39-unit gap.
ITURAI_FONT_SIZE, ITURAI_GAP, ITURAI_W = 92, 39, 504
# The site's box (y 26..134) cuts the triangle's tips: it spans y 22..138 plus half the 12-unit
# stroke. Here the box is y 14..146 so the whole triangle shows.
ITURAI_Y0, ITURAI_H = 14, 132


def iturai_svg(theme: str) -> str:
    ink = ITURAI_INK[theme]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="2 {ITURAI_Y0} {ITURAI_W} {ITURAI_H}" '
             f'width="{ITURAI_W}" height="{ITURAI_H}" '
             f'role="img" aria-label="IturAI" fill="none">', "<title>IturAI</title>",
             '<g stroke-width="12" stroke-linecap="round" stroke-linejoin="round">']
    for d, colour, extra in ITURAI_PATHS:
        parts.append(f'<path d="{d}" stroke="{ink if colour == "ink" else colour}"{extra}/>')
    parts.append("</g>")
    x = 238 + ITURAI_GAP
    parts.append(f'<text x="{x}" y="113" font-family="Inter, {FONT}" font-size="{ITURAI_FONT_SIZE}" font-weight="600" '
                 f'letter-spacing="-2.76" fill="{ink}">Itur<tspan fill="{ITURAI_BLUE}">A</tspan>'
                 f'<tspan fill="{ITURAI_COPPER}">I</tspan></text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> int:
    files = {"tnd-mark": svg("mark", False), "tnd-logo-dark": svg("dark", True), "tnd-logo-light": svg("light", True),
             "iturai-dark": iturai_svg("dark"), "iturai-light": iturai_svg("light")}
    render = shutil.which("rsvg-convert")
    for name, body in files.items():
        (HERE / f"{name}.svg").write_text(body, encoding="utf-8")
        if render:
            subprocess.run([render, "-w", "1296", "-o", str(HERE / f"{name}.png"), str(HERE / f"{name}.svg")], check=True)
        print(name)
    if not render:
        print("rsvg-convert not found: wrote SVG only", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
