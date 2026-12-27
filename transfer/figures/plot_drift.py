"""Regenerate the single-column archival timing plot with Python and ReportLab."""

import json
from itertools import product
from pathlib import Path
from statistics import mean, median

import reportlab
from reportlab.lib.colors import HexColor, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


TRANSFER = Path(__file__).resolve().parents[1]
INPUT = TRANSFER / "analysis/replay/pilot_raw.json"
OUTPUT = TRANSFER / "manuscript_v3/sllm_v3/figures/drift.pdf"
WINDOWS = ((3, 10), (11, 20), (21, 30), (31, 40), (41, 50))
SIZES = ("0.6b", "1.7b", "4b")
ALGORITHMS = ("grpo", "ppo", "dapo")
VARIANTS = ("s1", "s2", "s3", "n4", "n16", "p64", "p256", "len1k", "len4k")


def window_means(run):
    # Use raw step seconds (field 0), including checkpoint time. Field 2 is
    # the weight synchronization time. Apply the stall filter per run.
    limit = max(10, 5 * median(row[2] for row in run.values()))
    valid = {int(i): row[0] for i, row in run.items() if row[2] <= limit}
    return [mean(t for i, t in valid.items() if lo <= i <= hi) for lo, hi in WINDOWS]


def median_gaps():
    runs = json.loads(INPUT.read_text())
    gaps = {"tail": [], "sorted": []}
    # Keep the three default seeds separate and exclude the extra rerun.
    for size, algo, variant in product(SIZES, ALGORITHMS, VARIANTS):
        times = {
            arm: window_means(runs[f"{size}-{algo}-{arm}-{variant}"])
            for arm in ("sync", "tail", "sorted")
        }
        for arm in gaps:
            gaps[arm].append([100 * (t / s - 1) for t, s in zip(times[arm], times["sync"])])
    assert all(len(rows) == 81 for rows in gaps.values())
    return {arm: list(map(median, zip(*rows))) for arm, rows in gaps.items()}


def plot(gaps):
    fonts = Path(reportlab.__file__).parent / "fonts"
    for name, file in (("Vera", "Vera.ttf"), ("VeraBold", "VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / file)))

    # PDF points. The plot is drawn at its final ICML column width.
    width, height = 3.25 * 72, 136
    c = Canvas(str(OUTPUT), pagesize=(width, height), invariant=True, initialFontName="Vera")
    c.setTitle("Median update time gap relative to Sync")
    ink, grey = "#20303A", "#54626A"
    colors = {"tail": "#006966", "sorted": "#B24D16"}
    xs = [29 + i * 40 for i in range(len(WINDOWS))]

    def y(value):
        return 34 + 8.2 * value

    def label(x, baseline, text, color=ink, size=8.3, bold=False, align="left"):
        c.setFont("VeraBold" if bold else "Vera", size)
        c.setFillColor(HexColor(color))
        draw = {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}
        draw[align](x, baseline, text)

    label(1, height - 8, "Median update time gap vs. Sync (%)", bold=True)
    for tick in (10, 5, 0):
        label(15, y(tick) - 3, str(tick), grey, align="right")
        c.setStrokeColor(HexColor("#D4DCE0" if tick else "#717F86"))
        c.setLineWidth(0.5 if tick else 0.8)
        c.setDash([] if tick else [3, 2])
        c.line(19, y(tick), 194, y(tick))
    c.setDash([])
    label(199, y(0) - 3, "Sync", grey)
    for x, (lo, hi) in zip(xs, WINDOWS):
        label(x, 14.5, f"{lo}-{hi}", align="center")
    label(109, 3.8, "Training updates", align="center")

    c.setLineJoin(1)
    c.setLineCap(1)
    curves = {arm: [(x, y(v)) for x, v in zip(xs, gaps[arm])] for arm in ("sorted", "tail")}
    for arm, points in curves.items():
        color = colors[arm]
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(1.5)
        path = c.beginPath()
        path.moveTo(*points[0])
        for point in points[1:]:
            path.lineTo(*point)
        c.drawPath(path)
        label(199, points[-1][1] + 1, arm.title(), color, bold=True)
        label(199, points[-1][1] - 9, f"{gaps[arm][-1]:+.1f}%", color)

    # Nest the circle inside the open square where the curves coincide.
    for arm, points in curves.items():
        color = colors[arm]
        c.setStrokeColor(HexColor(color))
        for x, yy in points:
            if arm == "sorted":
                c.setFillColor(white)
                c.setLineWidth(1.1)
                c.rect(x - 3, yy - 3, 6, 6, fill=1)
            else:
                c.setFillColor(HexColor(color))
                c.setStrokeColor(white)
                c.setLineWidth(0.6)
                c.circle(x, yy, 2.25, fill=1)
    label(xs[0] + 6, y(gaps["tail"][0]) - 3, f"{gaps['tail'][0]:+.1f}%", colors["tail"])
    c.showPage()
    c.save()


if __name__ == "__main__":
    plot(median_gaps())
