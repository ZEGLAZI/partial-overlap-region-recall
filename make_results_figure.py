"""Plot the frozen identification and shared-target recall-bound results.

No experiment is run.  The CSV files are read without modification.  Panel (a)
uses all five CARD populations and all six recorded anchor prefixes.  Panel (b)
uses the original anchor order, IoU 0.50, and all 21 recorded prefixes.
"""
from collections import Counter
import csv
from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parent
CARD_GROUPS = {"B1", "B23", "ITALY", "E4E68", "STRESS"}
INK = HexColor("#233940")
GRID = HexColor("#DCE3E5")
TEAL = HexColor("#006D61")
BLUE = HexColor("#33568F")
ORANGE = HexColor("#A34B21")
BAND = HexColor("#DCEEEA")


def load_records():
    with (ROOT / "experiment/results/anchor_prefix_regions.csv").open(newline="") as f:
        records = [r for r in csv.DictReader(f) if r["group"] in CARD_GROUPS]
    expected = {
        0: (36, 0), 1: (193, 0), 2: (316, 31),
        5: (520, 131), 10: (718, 287), 20: (828, 469),
    }
    card = []
    for anchors in sorted({int(r["anchors"]) for r in records}):
        subset = [r for r in records if int(r["anchors"]) == anchors]
        assert len(subset) == 849
        assert len({(r["group"], r["key"], r["component"]) for r in subset}) == 849
        states = Counter(r["status"] for r in subset)
        assert not set(states) - {"hit", "miss", "ambiguous"}
        assert all(int(r["compatible"]) > 0 for r in subset)
        determined = states["hit"] + states["miss"]
        unique = sum(int(r["compatible"]) == 1 for r in subset)
        assert (determined, unique) == expected[anchors]
        card.append((anchors, determined, unique))
    with (ROOT / "experiment/results/paired_ranking_bounds.csv").open(newline="") as f:
        paired = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    assert [r["anchors"] for r in paired] == list(range(21))
    assert all(r["targets"] == 64 and r["observed"] == 17 for r in paired)
    assert all(r["paired_low"] <= r["observed"] <= r["paired_high"] for r in paired)
    assert next(r["anchors"] for r in paired if r["paired_low"] > 0) == 7
    assert (paired[-1]["paired_low"], paired[-1]["paired_high"]) == (6, 18)
    return card, paired


def make():
    card, paired = load_records()
    out = ROOT / "figures/recall_certification.pdf"
    pdf = canvas.Canvas(str(out), pagesize=(566, 260), pageCompression=1)
    pdf.setTitle("Identification and attainable recall bounds from partial overlap records")

    def text(x, y, value, size=8.5, colour=INK, bold=False, align="left"):
        pdf.setFillColor(colour)
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        {"left": pdf.drawString, "center": pdf.drawCentredString,
         "right": pdf.drawRightString}[align](x, y, value)

    def line(x1, y1, x2, y2, colour=GRID, width=.6, dash=None):
        pdf.setStrokeColor(colour)
        pdf.setLineWidth(width)
        pdf.setDash(dash or [])
        pdf.line(x1, y1, x2, y2)
        pdf.setDash([])

    def marker(x, y, colour, square=False, radius=2.3):
        pdf.setFillColor(colour)
        pdf.setStrokeColor(colour)
        if square:
            pdf.rect(x-radius, y-radius, 2*radius, 2*radius, stroke=0, fill=1)
        else:
            pdf.circle(x, y, radius, stroke=0, fill=1)

    def connect(points, colour, dash=None, width=1.5):
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            line(x1, y1, x2, y2, colour, width, dash)

    bottom, top = 69, 204
    left_a, right_a = 42, 244
    left_b, right_b = 335, 550
    xa = lambda n: left_a + (right_a-left_a)*n/20
    ya = lambda n: bottom + (top-bottom)*n/900
    xb = lambda n: left_b + (right_b-left_b)*n/20
    yb = lambda n: bottom + (top-bottom)*(n+100)/165

    text(8, 246, "(a) Decision and location identification", 10, bold=True)
    text(8, 230, "CARD: 849 region occurrences, IoU 0.50", 8.6)
    text(305, 246, "(b) Bounds on the recall difference", 10, bold=True)
    text(305, 230, "Disparity - Selective Search: 64 components", 8.6)
    text(left_a, 213, "Number of occurrences", 8.4)
    text(left_b, 213, "Recall difference (percentage points)", 8.4)

    for tick in (0, 200, 400, 600, 800):
        line(left_a, ya(tick), right_a, ya(tick))
        text(left_a-7, ya(tick)-3, str(tick), 8, align="right")
    line(left_a, bottom, left_a, top, INK, .65)
    line(left_a, bottom, right_a, bottom, INK, .65)
    for tick in (0, 2, 5, 10, 15, 20):
        line(xa(tick), bottom-3, xa(tick), bottom, INK, .65)
        text(xa(tick), bottom-14, str(tick), 8, align="center")

    decided = [(xa(a), ya(n)) for a, n, _ in card]
    unique = [(xa(a), ya(n)) for a, _, n in card]
    connect(decided, TEAL)
    connect(unique, BLUE, [4, 2])
    for x, y in decided:
        marker(x, y, TEAL)
    for x, y in unique:
        marker(x, y, BLUE, square=True)
    text(right_a+5, ya(828)-3, "828", 8.5, TEAL, bold=True)
    text(right_a+5, ya(469)-3, "469", 8.5, BLUE, bold=True)
    text((left_a+right_a)/2, 39, "Number of recorded anchors", 8.8, align="center")
    line(14, 23, 35, 23, TEAL, 1.5)
    marker(24.5, 23, TEAL)
    text(42, 20, "Hit/miss decision determined", 8.5)
    line(14, 9, 35, 9, BLUE, 1.5, [4, 2])
    marker(24.5, 9, BLUE, square=True)
    text(42, 6, "Target rectangle uniquely identified", 8.5)

    for tick in (-100, -50, 0, 50):
        line(left_b, yb(tick), right_b, yb(tick))
        text(left_b-7, yb(tick)-3, str(tick), 8, align="right")

    lower = [(xb(r["anchors"]), yb(100*r["paired_low"]/r["targets"])) for r in paired]
    upper = [(xb(r["anchors"]), yb(100*r["paired_high"]/r["targets"])) for r in paired]
    outline = lower + upper[::-1]
    path = pdf.beginPath()
    path.moveTo(*outline[0])
    for point in outline[1:]:
        path.lineTo(*point)
    path.close()
    pdf.setFillColor(BAND)
    pdf.drawPath(path, stroke=0, fill=1)
    # This shading joins deterministic bounds at integer anchor prefixes;
    # it is not a confidence interval or a distribution over target locations.
    connect(lower, TEAL, width=1.2)
    connect(upper, TEAL, width=1.2)
    for point in lower + upper:
        marker(*point, TEAL, radius=1.5)
    line(left_b, yb(0), right_b, yb(0), INK, .85, [2, 2])
    line(left_b, yb(100*17/64), right_b, yb(100*17/64), ORANGE, 1.35, [5, 2])
    line(left_b, bottom, left_b, top, INK, .65)
    line(left_b, bottom, right_b, bottom, INK, .65)
    for tick in (0, 5, 10, 15, 20):
        line(xb(tick), bottom-3, xb(tick), bottom, INK, .65)
        text(xb(tick), bottom-14, str(tick), 8, align="center")
    # Mark the first prefix whose attainable interval excludes zero.
    first_x, first_y = lower[7]
    pdf.setFillColor(white)
    pdf.setStrokeColor(TEAL)
    pdf.setLineWidth(1.2)
    pdf.circle(first_x, first_y, 3.2, stroke=1, fill=1)
    line(first_x, first_y-4, first_x+15, 119, TEAL, .8)
    text(first_x+18, 117, "First strict ordering", 8, TEAL)
    text(first_x+18, 105, "at 7 anchors", 8, TEAL, bold=True)
    text((left_b+right_b)/2, 39, "Number of recorded anchors", 8.8, align="center")
    pdf.setFillColor(BAND)
    pdf.setStrokeColor(TEAL)
    pdf.setLineWidth(.9)
    pdf.rect(307, 18, 20, 8, stroke=1, fill=1)
    text(334, 20, "Attainable lower and upper bounds", 8.5)
    line(307, 9, 327, 9, ORANGE, 1.35, [5, 2])
    text(334, 6, "Withheld annotations: +26.6 points", 8.5)
    pdf.showPage()
    pdf.save()
    print(out)
    print("CARD (anchors, determined, unique):", card)
    print("Gap at 7 anchors:", (100*2/64, 100*19/64))
    print("Gap at 20 anchors:", (100*6/64, 100*18/64))


if __name__ == "__main__":
    make()
