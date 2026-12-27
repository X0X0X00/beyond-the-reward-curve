"""Plot the formal R versus S length estimates with Python and ReportLab."""

import json
from math import expm1
from pathlib import Path

import reportlab
from reportlab.lib.colors import HexColor, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


TRANSFER = Path(__file__).resolve().parents[1]
INPUT = TRANSFER / "analysis/a19/local/output/A"
OUTPUT = TRANSFER / "manuscript_v3/sllm_v3/figures/selection.pdf"
WINDOWS = ((1, 10), (11, 20), (21, 50))


def estimates():
    # Amendment 19, sections 0, 3 and 4. Training averages log mean length
    # over updates. Greedy validation uses the log of mean length at update 50.
    primary = json.loads((INPUT / "primary.json").read_text())
    secondary = json.loads((INPUT / "secondary.json").read_text())
    rows = [secondary[f"train{a}_{b}"]["rs"]["all"] for a, b in WINDOWS]
    rows.append(primary["rs"]["main"]["all"])
    # Back-transform both endpoints of the pooled 95% t interval separately.
    assert all(row["df"] == 24 and row["lo"] < row["mean"] < row["hi"] for row in rows)
    return [tuple(100 * expm1(row[k]) for k in ("mean", "lo", "hi")) for row in rows]


def plot(rows):
    fonts = Path(reportlab.__file__).parent / "fonts"
    for name, file in (("Vera", "Vera.ttf"), ("VeraBold", "VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / file)))

    width, height = 3.25 * 72, 136
    c = Canvas(str(OUTPUT), pagesize=(width, height), invariant=True, initialFontName="Vera")
    c.setTitle("Response length under first-finish R relative to Sync")
    ink, grey = "#20303A", "#54626A"
    train, greedy = "#006966", "#B24D16"

    def label(x, y, text, color=ink, bold=False, align="left"):
        c.setFont("VeraBold" if bold else "Vera", 8.3)
        c.setFillColor(HexColor(color))
        draw = {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}
        draw[align](x, y, text)

    def x(percent):
        return 129 + 1.6 * percent

    label(1, height - 8, "Response length, first-finish R vs. Sync (%)", bold=True)
    label(1, 112, "Accepted training responses", train, bold=True)
    label(1, 40, "Greedy validation responses", greedy, bold=True)
    for tick in (-40, -20, 0, 20, 40):
        c.setStrokeColor(HexColor("#D4DCE0" if tick else "#717F86"))
        c.setLineWidth(0.5 if tick else 0.9)
        for bottom, top in ((52, 105), (15, 33)):
            c.line(x(tick), bottom, x(tick), top)
        label(x(tick), 3.8, str(tick), grey, align="center")

    names = [f"Updates {a}-{b}" for a, b in WINDOWS] + ["Update 50"]
    for name, center, (mean, lo, hi) in zip(names, (96, 78, 60, 24), rows):
        color = greedy if name == "Update 50" else train
        label(1, center - 3, name)
        label(233, center - 3, f"{mean:+.1f}%", color, bold=True, align="right")
        c.setFillColor(HexColor(color))
        c.rect(min(x(0), x(mean)), center - 5.5, abs(x(mean) - x(0)), 11, stroke=0, fill=1)
        # A narrow white outline keeps whiskers legible across the bar edge.
        for stroke, line_width in ((white, 2.1), (HexColor("#15232C"), 1.1)):
            c.setLineWidth(line_width)
            c.setStrokeColor(stroke)
            c.line(x(lo), center, x(hi), center)
            for end in (lo, hi):
                c.line(x(end), center - 3, x(end), center + 3)
    c.showPage()
    c.save()


if __name__ == "__main__":
    plot(estimates())
