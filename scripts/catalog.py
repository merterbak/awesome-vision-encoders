import argparse
import csv
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
CATALOG = ROOT / "catalog.csv"

COLUMNS = [
    "name", "year", "topic", "paper", "code", "weights", "description",
    "code_archived", "weights_gated", "base_model", "official",
]

PAPER = re.compile(
    r"#### (?P<name>.+?) \((?P<year>\d{4})\) · "
    r"\[Paper\]\((?P<paper>https://[^\s)]+)\)"
    r"(?: · \[Code(?P<archived> \(archived\))?\]\((?P<code>https://[^\s)]+)\))?"
    r"(?: · \[(?P<weights_label>Weights(?: \(gated\))?|Adapter)\]"
    r"\((?P<weights>https://[^\s)]+)\))?"
    r"(?: · \[Base model\]\((?P<base_model>https://[^\s)]+)\))?"
    r"(?: · \[Official\]\((?P<official>https://[^\s)]+)\))?"
    r"\n\n(?P<description>.+\.)"
    r'(?:\n\n<details>\n<summary>ℹ️ <i>More Information</i></summary>\n\n'
    r"[^<\n]+(?:\n\n[^<\n]+)*\n\n</details>)?"
)
ARXIV = re.compile(r"https://arxiv\.org/abs/(\d{4})\.\d{5}")


def parse_paper(entry):
    match = PAPER.fullmatch(entry)
    if not match:
        raise ValueError("check the paper entry format")

    paper = match.groupdict()
    archived = paper.pop("archived")
    weights_label = paper.pop("weights_label")
    base = paper["base_model"]
    is_adapter = weights_label == "Adapter"
    if is_adapter != bool(base) or (is_adapter and base == paper["weights"]):
        raise ValueError("pair each Adapter with a distinct Base model")

    if paper["code"]:
        paper["code_archived"] = bool(archived)
    if paper["weights"]:
        paper["weights_gated"] = weights_label == "Weights (gated)"
    return paper


def paper_date(paper):
    arxiv = ARXIV.fullmatch(paper["paper"])
    return "20" + arxiv[1] if arxiv else paper["year"]


def read_papers(readme):
    start = readme.find("## Language-Supervised Encoders\n")
    end = readme.find("\n## Libraries\n", start)
    if start < 0 or end < 0:
        sys.exit("Cannot identify the paper list")

    papers = []
    names = set()
    urls = set()
    last_date = {}
    topic = None
    line = readme.count("\n", 0, start) + 1
    for section in re.split(r"\n(?=#)", readme[start:end]):
        location = f"README.md:{line}"
        line += section.count("\n") + 1
        if not section.startswith("#### "):
            if "[Paper](" in section or "arxiv.org/abs/" in section:
                sys.exit(f"{location}: check the paper entry format")
            topic = section.splitlines()[0].lstrip("# ")
            continue

        try:
            paper = parse_paper(section.strip())
        except ValueError as error:
            sys.exit(f"{location}: {error}")

        name, url = paper["name"], paper["paper"]
        if name.casefold() in names:
            sys.exit(f"{location}: duplicate name {name}")
        if url in urls:
            sys.exit(f"{location}: duplicate paper {url}")
        names.add(name.casefold())
        urls.add(url)

        date = paper_date(paper)
        previous = last_date.get(topic, "")
        if not date.startswith(paper["year"]) or date < previous[:len(date)]:
            sys.exit(f"{location}: check date and order for {name}")
        last_date[topic] = max(previous, date)
        paper["topic"] = topic
        papers.append(paper)

    if not papers:
        sys.exit("No papers found in README.md")
    return papers


def to_csv(papers):
    output = io.StringIO()
    writer = csv.DictWriter(output, COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(papers)
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description="Build catalog.csv from README.md.")
    parser.add_argument("--check", action="store_true", help="Verify the catalog and paper count")
    args = parser.parse_args()

    readme = README.read_text(encoding="utf-8")
    papers = read_papers(readme)
    catalog = to_csv(papers)
    updated, links = re.subn(r"\d+ papers in CSV", f"{len(papers)} papers in CSV", readme)
    if links != 1:
        sys.exit("Expected one catalog link with a paper count")

    if args.check:
        current = CATALOG.read_text(encoding="utf-8") if CATALOG.is_file() else None
        if readme != updated or current != catalog:
            sys.exit("Run python3 scripts/catalog.py and commit the updated files")
    else:
        CATALOG.write_text(catalog, encoding="utf-8")
        if readme != updated:
            README.write_text(updated, encoding="utf-8")
    print(f"{len(papers)} papers")


if __name__ == "__main__":
    main()
