"""Export reviewable PNG and CSV files from the executed notebook and viewer."""

import base64
import csv
import json
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Project_Diffusion_Adversarial_Examples.ipynb"

FIGURES = {
    2: ("01-sample-digits",),
    10: ("02-forward-noise", "03-ddim-reconstruction"),
    15: ("04-fgsm-sanity-check",),
    17: ("05-fgsm-strength-comparison",),
    22: ("06-attack-method-comparison",),
    25: ("07-diffusion-development-sweep",),
    27: ("08-target-hit-preserved", "09-target-hit-changed"),
    41: ("10-blind-audit-grid",),
    44: ("11-holdout-purification-comparison",),
}

TABLES = {
    17: ("development-fgsm",),
    25: ("development-diffusion",),
    34: (
        "development-defense-t20-w2",
        "development-defense-t20-w4",
        "development-defense-t30-w2",
        "development-defense-t30-w4",
    ),
    39: ("holdout-attacks", "holdout-defenses"),
}


class TableParser(HTMLParser):
    """Read the rendered DataFrame rows, dropping the index column."""

    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in {"td", "th"} and self.row is not None:
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row[1:])
            self.row = None


def values(cells, index, mime):
    for output in cells[index]["outputs"]:
        data = output.get("data", {})
        if mime in data:
            yield "".join(data[mime])


def write_csv(name, rows):
    with (ROOT / "results" / f"{name}.csv").open("w", newline="") as file:
        csv.writer(file, lineterminator="\n").writerows(rows)


def export_audit(cells):
    import ast

    audit_source = "".join(cells[42]["source"])
    human_labels = next(
        ast.literal_eval(node.value)
        for node in ast.parse(audit_source).body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "human_labels" for target in node.targets)
    )
    viewer = (ROOT / "Diffusion_on_Digits.html").read_text()
    data, _ = json.JSONDecoder().raw_decode(viewer.split("const data = ", 1)[1])
    rows = [
        ["audit_index", "holdout_index", "human_digit", "original_digit",
         "target", "victim_on_diffusion_edit", "svm_on_diffusion_edit"]
    ]
    for position, (index, reading) in enumerate(zip(data["audit"], human_labels, strict=True)):
        sample = data["samples"][index]
        rows.append([position, index, reading, sample["y"], sample["target"],
                     sample["pred"][2], sample["ref"]])
    write_csv("holdout-audit-labels", rows)


def main():
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    for index, names in FIGURES.items():
        for name, encoded in zip(names, values(cells, index, "image/png"), strict=True):
            (ROOT / "figures" / f"{name}.png").write_bytes(base64.b64decode(encoded, validate=True))
    for index, names in TABLES.items():
        for name, html in zip(names, values(cells, index, "text/html"), strict=True):
            parser = TableParser()
            parser.feed(html)
            write_csv(name, parser.rows)
    export_audit(cells)


if __name__ == "__main__":
    main()
