import argparse
import sys
from html import escape

if __package__:
    from . import catalog
else:
    import catalog

ASSETS = catalog.ROOT / "assets"
TIMELINES = {
    ASSETS / "timeline.svg": 1000,
    ASSETS / "timeline-mobile.svg": 420,
}

FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
BACKGROUND = "#0d1117"
INK = "#efefef"
MUTED = "#9c9c9c"
GRID = "#2b3038"

MARGIN = 24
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


def x_position(date, width):
    return MARGIN + (date - START) / (END - START) * (width - 2 * MARGIN)


def timeline_dates(papers):
    dates = {}
    for paper in papers:
        date = catalog.paper_date(paper)
        if len(date) == 6:
            year, month = divmod(int(date), 100)
            dates[paper["name"]] = year + (month - 0.5) / 12
    return dates


def place_label(row_ends, start, end):
    for row, right_edge in enumerate(row_ends):
        if right_edge <= start:
            row_ends[row] = end
            return row
    row_ends.append(end)
    return len(row_ends) - 1


def draw_lane(title, color, papers, top, width):
    shapes = [text(MARGIN, top, title, size=14, weight=600)]
    row_ends = []
    for date, name in sorted(papers):
        x = x_position(date, width)
        length = 7.3 * len(name) + 24
        if x + length > width - MARGIN + 6:
            start, end = x - length, x + 8
            label_x, anchor = x - 10, "end"
        else:
            start, end = x - 8, x + length
            label_x, anchor = x + 10, "start"

        row = place_label(row_ends, start, end)
        y = top + 20 + row * ROW_HEIGHT
        shapes += [dot(x, y, color), text(label_x, y + 4.5, name, anchor=anchor)]
    return shapes, top + 44 + len(row_ends) * ROW_HEIGHT


def draw_timeline(dates, width):
    lanes = []
    y = 78
    for title, color, names in LANES:
        try:
            papers = [(dates[name], name) for name in names]
        except KeyError as error:
            sys.exit(f"Missing arXiv date for {error.args[0]} in README.md")
        shapes, y = draw_lane(title, color, papers, y, width)
        lanes += shapes
    height = y - 14

    body = [text(MARGIN, 22, f"Vision encoders, {START} to {END - 1}", size=17, weight=600)]
    for year in range(START, END + 1):
        x = x_position(year, width)
        body.append(
            f'<path d="M{x:.1f} 48.0L{x:.1f} {height - 14:.1f}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        if year < END:
            body.append(text(x_position(year + 0.5, width), 44, year, MUTED, anchor="middle"))

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" font-family="{FONT}" role="img">'
        '<title>Timeline of vision encoders</title>'
        f'<rect width="{width}" height="{height}" fill="{BACKGROUND}"/>'
        f'{"".join(body + lanes)}</svg>\n'
    )


def main():
    parser = argparse.ArgumentParser(description="Draw the timelines from the dates in README.md.")
    parser.add_argument("--check", action="store_true", help="Check the timelines without writing")
    args = parser.parse_args()

    readme = catalog.README.read_text(encoding="utf-8")
    dates = timeline_dates(catalog.read_papers(readme))
    for path, width in TIMELINES.items():
        timeline = draw_timeline(dates, width)
        if args.check:
            current = path.read_text(encoding="utf-8") if path.is_file() else None
            if current != timeline:
                sys.exit(f"Run python3 scripts/make_figures.py to update {path.name}")
        else:
            path.write_text(timeline, encoding="utf-8")


if __name__ == "__main__":
    main()
