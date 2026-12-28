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
    "code_archived", "weights_gated", "base_model",
]

PAPER = re.compile(
    r"#### (?P<name>.+) \((?P<year>\d{4})\)\n\n"
    r"(?P<description>.+\.)\n\n"
    r"\[!\[Paper(?: on PubMed)?\]\]\((?P<paper>https://[^)]+)\)"
    r"(?: \[!\[(?P<code_label>Code|Archived code|Code on Hugging Face)\]\]"
    r"\((?P<code>https://[^)]+)\))?"
    r"(?: \[!\[(?P<weights_label>Weights|Gated weights|Weights on GitHub|Adapter)\]\]"
    r"\((?P<weights>https://[^)]+)\))?"
    r"(?: \[!\[Base model\]\]\((?P<base_model>https://[^)]+)\))?"
)
ARXIV = re.compile(r"https://arxiv\.org/abs/(\d{4})\.\d{5}")


def parse_paper(entry):
    match = PAPER.fullmatch(entry)
    if not match:
        raise ValueError("check the paper entry format")

    paper = match.groupdict()
    code_label = paper.pop("code_label")
    weights_label = paper.pop("weights_label")
    base = paper["base_model"]
    is_adapter = weights_label == "Adapter"
    if is_adapter != bool(base) or (is_adapter and base == paper["weights"]):
        raise ValueError("pair each Adapter with a distinct Base model")

    if paper["code"]:
        paper["code_archived"] = code_label == "Archived code"
    if paper["weights"]:
        paper["weights_gated"] = weights_label == "Gated weights"
    return paper


def paper_date(paper):
    arxiv = ARXIV.fullmatch(paper["paper"])
    return "20" + arxiv[1] if arxiv else paper["year"]


def check_paper(paper, earlier):
    name, url, date = paper["name"], paper["paper"], paper_date(paper)
    latest = ""
    for other in earlier:
        if other["name"].casefold() == name.casefold():
            raise ValueError(f"duplicate name {name}")
        if other["paper"] == url:
            raise ValueError(f"duplicate paper {url}")
        if other["topic"] == paper["topic"]:
            latest = max(latest, paper_date(other))

    if not date.startswith(paper["year"]) or date < latest[:len(date)]:
        raise ValueError(f"check date and order for {name}")


def read_papers(readme):
    start = readme.find("\n## Language-Supervised Encoders\n") + 1
    end = readme.find("\n## Libraries\n", start)
    if not start or end < 0:
        sys.exit("Cannot identify the paper list")

    papers = []
    topic = None
    line = readme.count("\n", 0, start) + 1
    for section in re.split(r"\n(?=#)", readme[start:end]):
        try:
            if section.startswith("#### "):
                paper = parse_paper(section.strip())
                paper["topic"] = topic
                check_paper(paper, papers)
                papers.append(paper)
            elif "[![" in section or "arxiv.org/abs/" in section:
                raise ValueError("check the paper entry format")
            else:
                topic = section.splitlines()[0].lstrip("# ")
        except ValueError as error:
            sys.exit(f"README.md:{line}: {error}")
        line += section.count("\n") + 1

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
