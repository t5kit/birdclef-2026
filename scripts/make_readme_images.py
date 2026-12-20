"""Draw the README images (banner, pipeline diagram, results chart, social preview) as SVG.

A development tool (not part of the package). Uses only the standard library and no
competition data: the "spectrogram" in the banner is a made-up pattern, and the chart shows
the leaderboard scores from experiments/strategy.md.

  uv run python scripts/make_readme_images.py            # writes docs/images/*.svg

The social preview (GitHub wants PNG or JPG, 1280x640) is rendered from its SVG, e.g. with
Chrome:

  chrome --headless --hide-scrollbars --window-size=1280,640 \\
    --screenshot=docs/images/social-preview.png docs/images/social-preview.svg
"""

from __future__ import annotations

import math
import random
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"

# Banner colors
BG_A, BG_B = "#0b2230", "#0f3d48"
INK, INK_2, ACCENT = "#ffffff", "#b7d3d9", "#3fd0b0"

# Chart / diagram colors (light surface)
SURFACE, BORDER = "#ffffff", "#e3e3e3"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#ececec"
SERIES = ["#257de0", "#f47230"]  # categorical slots 1-2, validated pair

# Leaderboard (late submissions), from experiments/strategy.md
EXPS = ["exp000", "exp001", "exp002", "exp003", "exp004", "exp006"]
CHANGES = [
    "log-mel stats",
    "Perch v2",
    "+ Perch logits",
    "+ smoothing",
    "+ soundscapes ×10",
    "+ priors",
]
PUBLIC = [0.71515, 0.84125, 0.89814, 0.91216, 0.92031, 0.92696]
PRIVATE = [0.70493, 0.83585, 0.90323, 0.92246, 0.92273, 0.92483]


def svg(w: int, h: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" font-family="{FONT}">\n{body}\n</svg>\n'
    )


def text(x, y, s, size, fill, *, weight=400, anchor="start", extra=""):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
        f'fill="{fill}" text-anchor="{anchor}" {extra}>{s}</text>'
    )


def mix(c1: str, c2: str, t: float) -> str:
    a = [int(c1[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b, strict=True))


def fake_spectrogram(x0, y0, w, h, *, cell=9, seed=7) -> str:
    """A decorative time-frequency pattern: a few made-up chirps and trills, not real audio."""
    rng = random.Random(seed)
    cols, rows = int(w // cell), int(h // cell)
    calls = []
    for _ in range(9):
        start = rng.uniform(0, cols - 8)
        calls.append(
            {
                "t0": start,
                "t1": start + rng.uniform(4, 14),
                "f0": rng.uniform(0.25, 0.9) * rows,
                "slope": rng.uniform(-1.2, 1.2),
                "trill": rng.choice([0, 0, 1]),
                "amp": rng.uniform(0.6, 1.0),
            }
        )
    parts = []
    for c in range(cols):
        for r in range(rows):
            v = 0.055 * rng.random()
            for k in calls:
                if k["t0"] <= c <= k["t1"]:
                    if k["trill"] and int(c) % 2:
                        continue
                    f = k["f0"] + k["slope"] * (c - k["t0"])
                    v += k["amp"] * math.exp(-(((r - f) / 0.9) ** 2))
                    v += 0.35 * k["amp"] * math.exp(-(((r - f * 0.55) / 0.8) ** 2))
            v = min(v, 1.0)
            if v < 0.05:
                continue
            color = mix(ACCENT, "#e8fff8", max(0.0, v - 0.6) / 0.4) if v > 0.6 else ACCENT
            y = y0 + h - (r + 1) * cell
            parts.append(
                f'<rect x="{x0 + c * cell:.0f}" y="{y:.0f}" width="{cell - 2}" '
                f'height="{cell - 2}" rx="1.5" fill="{color}" opacity="{0.15 + 0.85 * v:.2f}"/>'
            )
    # 5-second segment boundaries
    seg = w / 12
    for i in range(1, 12):
        x = x0 + i * seg
        parts.append(
            f'<line x1="{x:.1f}" y1="{y0 - 6}" x2="{x:.1f}" y2="{y0 + h + 6}" stroke="{INK_2}" '
            'stroke-opacity="0.25" stroke-dasharray="3 5"/>'
        )
    return "\n".join(parts)


def background(w, h) -> str:
    return (
        '<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0" stop-color="{BG_A}"/><stop offset="1" stop-color="{BG_B}"/>'
        f'</linearGradient></defs><rect width="{w}" height="{h}" fill="url(#bg)"/>'
    )


def pill(x, y, label, size, *, h=None) -> str:
    h = h or size * 2
    w = len(label) * size * 0.58 + size * 1.6
    return (
        f'<rect x="{x}" y="{y}" width="{w:.0f}" height="{h}" rx="{h / 2}" fill="{ACCENT}" '
        f'fill-opacity="0.16" stroke="{ACCENT}" stroke-opacity="0.6"/>'
        + text(x + w / 2, y + h / 2 + size * 0.36, label, size, INK, weight=600, anchor="middle")
    )


def banner() -> str:
    w, h = 1280, 320
    body = [
        background(w, h),
        fake_spectrogram(660, 52, 580, 216),
        text(56, 120, "birdclef-2026", 58, INK, weight=700),
        text(58, 164, "A reproducible solution pipeline", 24, INK_2),
        text(58, 196, "for BirdCLEF+ 2026 on Kaggle", 24, INK_2),
        text(58, 238, "Perch v2 · logistic regression · site / hour priors · CPU-only", 17, INK_2),
        pill(56, 256, "private LB 0.925 · public LB 0.927", 15, h=32),
    ]
    return svg(w, h, "\n".join(body))


def social() -> str:
    w, h = 1280, 640
    body = [
        background(w, h),
        fake_spectrogram(80, 400, 1120, 180, cell=10, seed=11),
        text(80, 170, "birdclef-2026", 88, INK, weight=700),
        text(84, 232, "A reproducible solution pipeline for BirdCLEF+ 2026", 32, INK_2),
        text(84, 284, "Perch v2 · logistic regression · site / hour priors · CPU-only", 24, INK_2),
        pill(80, 318, "private LB 0.925 · public LB 0.927", 22, h=46),
    ]
    return svg(w, h, "\n".join(body))


def arrow(x1, y1, x2, y2) -> str:
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{TEXT_2}" '
        'stroke-width="2" marker-end="url(#arrow)"/>'
    )


def pipeline() -> str:
    w, h = 1200, 330
    boxes = [
        ("Soundscape", "1 min, 32 kHz", "12 windows of 5 s"),
        ("Perch v2", "ONNX Runtime, CPU", "embedding + logits"),
        ("Classifier", "logistic regression", "+ Perch logits × 8"),
        ("Smoothing", "neighbour windows", "+ file-level max"),
        ("Priors", "site and hour", "from the file name"),
        ("Submission", "234 species", "every 5 s"),
    ]
    m, gap, top, bh = 24, 24, 64, 104
    bw = (w - 2 * m - gap * (len(boxes) - 1)) / len(boxes)
    body = [
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{TEXT_2}"/></marker></defs>',
        f'<rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="12" fill="{SURFACE}" stroke="{BORDER}"/>',
        text(
            m,
            40,
            "How exp006 predicts (inference: CPU only, about 47 min for 600 files)",
            19,
            TEXT,
            weight=600,
        ),
    ]
    xs = []
    for i, (title, l1, l2) in enumerate(boxes):
        x = m + i * (bw + gap)
        xs.append(x)
        hl = i in (2, 4)
        body.append(
            f'<rect x="{x:.1f}" y="{top}" width="{bw:.1f}" height="{bh}" rx="10" '
            f'fill="{"#eef5fd" if hl else "#f6f6f6"}" stroke="{SERIES[0] if hl else "#cfcfcf"}" stroke-width="1.5"/>'
        )
        cx = x + bw / 2
        body.append(text(cx, top + 34, title, 19, TEXT, weight=700, anchor="middle"))
        body.append(text(cx, top + 62, l1, 16, TEXT_2, anchor="middle"))
        body.append(text(cx, top + 86, l2, 16, TEXT_2, anchor="middle"))
        if i:
            body.append(arrow(x - gap + 2, top + bh / 2, x - 3, top + bh / 2))
    # Training, feeding the classifier and the priors
    ty, th = 222, 84
    tx0, tx1 = xs[2], xs[4] + bw
    body.append(
        f'<rect x="{tx0:.1f}" y="{ty}" width="{tx1 - tx0:.1f}" height="{th}" rx="10" fill="{SURFACE}" '
        f'stroke="{SERIES[0]}" stroke-width="1.5" stroke-dasharray="6 4"/>'
    )
    body.append(text(tx0 + 18, ty + 32, "Training (local CPU)", 17, TEXT, weight=700))
    body.append(
        text(tx0 + 18, ty + 60, "train_audio + labeled soundscapes (weight 10)", 16, TEXT_2)
    )
    for i in (2, 4):
        cx = xs[i] + bw / 2
        body.append(arrow(cx, ty - 2, cx, top + bh + 4))
    return svg(w, h, "\n".join(body))


def results() -> str:
    w, h = 1200, 520
    left, right, top, bottom = 96, 190, 96, 104
    lo, hi = 0.70, 0.95
    pw, ph = w - left - right, h - top - bottom

    def px(i):
        return left + pw * i / (len(EXPS) - 1)

    def py(v):
        return top + ph * (hi - v) / (hi - lo)

    body = [
        f'<rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="12" fill="{SURFACE}" stroke="{BORDER}"/>',
        text(32, 44, "Kaggle leaderboard, late submissions (ROC-AUC)", 21, TEXT, weight=600),
    ]
    # legend
    lx = 32
    for name, color in zip(["public", "private"], SERIES, strict=True):
        body.append(
            f'<line x1="{lx}" y1="68" x2="{lx + 24}" y2="68" stroke="{color}" stroke-width="2"/>'
        )
        body.append(
            f'<circle cx="{lx + 12}" cy="68" r="5" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>'
        )
        body.append(text(lx + 32, 74, name, 17, TEXT_2))
        lx += 120
    # grid and y axis
    for k in range(6):
        v = lo + 0.05 * k
        y = py(v)
        body.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" stroke="{GRID}"/>'
        )
        body.append(text(left - 14, y + 6, f"{v:.2f}", 16, TEXT_2, anchor="end"))
    # x axis labels
    for i, (e, c) in enumerate(zip(EXPS, CHANGES, strict=True)):
        body.append(text(px(i), h - bottom + 38, e, 17, TEXT, weight=600, anchor="middle"))
        body.append(text(px(i), h - bottom + 62, c, 15, TEXT_2, anchor="middle"))
    # series
    for vals, color in zip([PUBLIC, PRIVATE], SERIES, strict=True):
        pts = " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(vals))
        body.append(
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        for i, v in enumerate(vals):
            body.append(
                f'<circle cx="{px(i):.1f}" cy="{py(v):.1f}" r="5" fill="{color}" '
                f'stroke="{SURFACE}" stroke-width="2"/>'
            )
    # direct labels at the end (selective: last point only)
    xe = px(len(EXPS) - 1) + 16
    body.append(text(xe, py(PUBLIC[-1]) - 4, f"public {PUBLIC[-1]:.3f}", 17, TEXT, weight=600))
    body.append(text(xe, py(PRIVATE[-1]) + 20, f"private {PRIVATE[-1]:.3f}", 17, TEXT, weight=600))
    return svg(w, h, "\n".join(body))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in [
        ("banner", banner),
        ("pipeline", pipeline),
        ("results", results),
        ("social-preview", social),
    ]:
        (OUT / f"{name}.svg").write_text(fn(), encoding="utf-8")
        print(OUT.relative_to(OUT.parents[1]) / f"{name}.svg")


if __name__ == "__main__":
    main()
