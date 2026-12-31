"""Write data.json from the leaderboard tables in bergson's docs.

Reads docs/leaderboard.rst from EleutherAI/bergson (main by default) and
joins its per-document, per-token and per-span tables by method name.
"""

import argparse
import json
import re
from pathlib import Path
from urllib.request import urlopen

REPO = "EleutherAI/bergson"
DOC = "docs/leaderboard.rst"
HERE = Path(__file__).resolve().parent

# First match wins
FAMILY_RULES = [
    (r"^(MAGIC|Unrolled Gauss-Newton)", "magic"),
    (r"^(TrackStar|TRAK)|P-SIFT", "projected"),
    (r"^(Projected gradient|Gradient )", "rawgrad"),
    (r"^(BM25|Activation similarity)|semantic search|SAE feature|LLM judge", "nongrad"),
    (r"EKFAC|KFAC|Shampoo|SOURCE|LiSSA", "influence"),
]

# Adam is the default, so only the rows without its correction say so
ALIASES = {
    "EKFAC + ASTRA": "EKFAC-ASTRA",
    "SOURCE": "SOURCE (no optimizer correction)",
    "SOURCE (Adam, EKFAC)": "SOURCE",
}

VALUE = re.compile(r"(-?[\d.]+) \[(-?[\d.]+), (-?[\d.]+)\]")


def fetch(url: str) -> str:
    with urlopen(url) as response:
        return response.read().decode()


def list_tables(rst: str) -> list[list[list[str]]]:
    """Every list-table in the page, as rows of cell text with the header first."""
    tables = []
    for block in rst.split(".. list-table::")[1:]:
        rows = []
        for line in block.splitlines()[1:]:
            if line and not line.startswith(" "):
                break
            if m := re.match(r"   \* - (.*)", line):
                rows.append([m[1].strip()])
            elif m := re.match(r"     - (.*)", line):
                rows[-1].append(m[1].strip())
        tables.append(rows)
    return tables


def method_name(cell: str) -> str:
    name = re.sub(r"`([^<`]+?) <[^>]+>`_", r"\1", cell).replace("``", "")
    return ALIASES.get(name) or name.replace(" (Adam)", "").replace("(Adam, ", "(")


def rounded(match: re.Match) -> str:
    """The number to two significant figures, as 1M or 130K."""
    n = float(f"{int(match[0]):.2g}")
    return f"{n / 1e6:g}M" if n >= 1e6 else f"{n / 1e3:g}K"


def column_key(header: str, table: int) -> str:
    if "LDS" in header:
        return "lds"
    if "natural" in header:
        return "span_natural"
    if "64-token" in header:
        return "span_64"
    if "QLD" in header:
        return ["qld", "token"][table]
    raise ValueError(f"Unknown column {header!r}")


def family(name: str) -> str:
    for pattern, key in FAMILY_RULES:
        if re.search(pattern, name):
            return key
    raise ValueError(f"No family for {name!r}: add it to FAMILY_RULES")


def parse(rst: str) -> list[dict]:
    methods = {}
    for i, (header, *rows) in enumerate(list_tables(rst)):
        keys = [column_key(h, i) for h in header[1:]]
        for cell, *values in rows:
            name = method_name(cell)
            row = methods.setdefault(name, {"name": name, "family": family(name)})
            for key, value in zip(keys, values, strict=True):
                if key in row:
                    raise ValueError(f"Two {key} values for {name!r}")
                if m := VALUE.fullmatch(value):
                    row[key] = [float(x) for x in m.groups()]
                elif value != "Not measured":
                    raise ValueError(f"Can't read {value!r} for {name!r}")
    for row in methods.values():
        name = row["name"]
        row["name"] = re.sub(r"\d{5,}", lambda m: f"{int(m[0]):,}", name)
        row["label"] = re.sub(r"\d{5,}", rounded, name)
    return list(methods.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="main", help="bergson branch or commit")
    ref = parser.parse_args().ref
    head = json.loads(fetch(f"https://api.github.com/repos/{REPO}/commits/{ref}"))
    sha = head["sha"]
    methods = parse(fetch(f"https://raw.githubusercontent.com/{REPO}/{sha}/{DOC}"))
    data = {"commit": sha, "date": head["commit"]["committer"]["date"][:10]}
    lines = ",\n".join("  " + json.dumps(m) for m in methods)
    text = json.dumps(data)[:-1] + f', "methods": [\n{lines}\n]}}\n'
    (HERE / "data.json").write_text(text)
    print(f"Wrote {len(methods)} methods from {REPO}@{sha[:8]}")
