import argparse
import re
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
TIMELINE = ROOT / "assets" / "timeline.svg"

FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
BACKGROUND = "#0d1117"
INK = "#efefef"
MUTED = "#9c9c9c"
GRID = "#2b3038"

WIDTH = 1000
LEFT, RIGHT = 24, 976
START, END = 2019, 2027
ROW_HEIGHT = 23

LANES = [
    ("Language-supervised", "#338ced", [
        "CLIP", "CoCa", "OpenCLIP", "SigLIP", "MetaCLIP", "AIMv2", "SigLIP 2",
        "Perception Encoder", "TIPSv2", "SdLIP",
    ]),
    ("Self-supervised", "#e76624", [
        "MoCo", "SimCLR", "DINO", "MAE", "I-JEPA", "DINOv2", "Web-SSL", "DINOv3",
        "LeJEPA", "LingBot-Vision",
    ]),
    ("Multi-teacher", "#00a888", [
        "AM-RADIO", "Theia", "RADIOv2.5", "DUNE", "C-RADIOv4", "EUPE",
    ]),
    ("Segmentation, geometry", "#d28e05", [
        "CroCo v2", "SAM", "DUSt3R", "SAM 2", "VGGT", "SAM 3", "Sapiens2",
    ]),
    ("Video", "#e24d8b", [
        "TimeSformer", "VideoMAE", "X-CLIP", "V-JEPA", "InternVideo2", "V-JEPA 2",
        "PE-AV", "V-JEPA 2.1", "LeVJEPA", "CausalViT",
    ]),
    ("Retrieval and matching", "#bc98ff", [
        "DELG", "AnyLoc", "SALAD", "XFeat", "VLM2Vec-V2", "Qwen3-VL-Embedding",
        "WeMM-Embedding-Omni",
    ]),
]


def text(x, y, content, color=INK, size=13, weight=400, anchor="start"):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(content))}</text>'
    )


def dot(x, y, color):
    return (
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" '
        f'stroke="{BACKGROUND}" stroke-width="2"/>'
    )


def x_position(date):
    return LEFT + (date - START) / (END - START) * (RIGHT - LEFT)


def paper_date(name, readme):
    pattern = rf"^- \[{re.escape(name)}\]\(https://arxiv\.org/abs/(\d\d)(\d\d)\."
    match = re.search(pattern, readme, re.MULTILINE)
    if not match:
        sys.exit(f"{name} is not in README.md")
    year, month = map(int, match.groups())
    return 2000 + year + (month - 0.5) / 12


def draw_lane(title, color, papers, top):
    shapes = [text(LEFT, top, title, size=14, weight=600)]
    rows = []
    for date, name in sorted(papers):
        x = x_position(date)
        width = 7.3 * len(name) + 24
        if x + width > RIGHT + 6:
            start, end = x - width, x + 8
            label_x, anchor = x - 10, "end"
        else:
            start, end = x - 8, x + width
            label_x, anchor = x + 10, "start"

        row = next((i for i, taken in enumerate(rows) if taken <= start), len(rows))
        if row == len(rows):
            rows.append(end)
        rows[row] = end

        y = top + 20 + row * ROW_HEIGHT
        shapes += [dot(x, y, color), text(label_x, y + 4.5, name, anchor=anchor)]
    return shapes, top + 44 + len(rows) * ROW_HEIGHT


def draw_timeline(readme):
    lanes = []
    y = 78
    for title, color, names in LANES:
        papers = [(paper_date(name, readme), name) for name in names]
        shapes, y = draw_lane(title, color, papers, y)
        lanes += shapes
    height = y - 14

    body = [text(LEFT, 22, f"Vision encoders, {START} to {END - 1}", size=17, weight=600)]
    for year in range(START, END + 1):
        x = x_position(year)
        body.append(
            f'<path d="M{x:.1f} 48.0L{x:.1f} {height - 14:.1f}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        if year < END:
            body.append(text(x_position(year + 0.5), 44, year, MUTED, anchor="middle"))

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
        f'width="{WIDTH}" height="{height}" font-family="{FONT}" role="img">'
        '<title>Timeline of vision encoders</title>'
        f'<rect width="{WIDTH}" height="{height}" fill="{BACKGROUND}"/>'
        f'{"".join(body + lanes)}</svg>\n'
    )


def main():
    parser = argparse.ArgumentParser(description="Draw the timeline from the dates in README.md.")
    parser.add_argument("--check", action="store_true", help="Check the timeline without writing")
    args = parser.parse_args()

    timeline = draw_timeline(README.read_text(encoding="utf-8"))
    if args.check:
        current = TIMELINE.read_text(encoding="utf-8") if TIMELINE.is_file() else None
        if current != timeline:
            sys.exit("Run python3 scripts/make_figures.py to update timeline.svg")
    else:
        TIMELINE.write_text(timeline, encoding="utf-8")


if __name__ == "__main__":
    main()
