"""Export reviewable PNG and CSV files from the executed notebook and viewer."""

import base64
import csv
import json
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Project_Diffusion_Adversarial_Examples.ipynb"

# Cells are found by their metadata id, not by position, so inserting cells does not break the export.
# "project-reviewed-NNN" is the cell that was at position NNN in the first reviewed notebook.
FIGURES = {
    "project-reviewed-002": ("01-sample-digits",),
    "project-reviewed-010": ("02-forward-noise", "03-ddim-reconstruction"),
    "project-reviewed-015": ("04-fgsm-sanity-check",),
    "project-reviewed-017": ("05-fgsm-strength-comparison",),
    "project-reviewed-022": ("06-attack-method-comparison",),
    "project-reviewed-025": ("07-diffusion-development-sweep",),
    "project-reviewed-027": ("08-target-hit-preserved", "09-target-hit-changed"),
    "project-reviewed-041": ("10-blind-audit-grid",),
    "project-reviewed-044": ("11-holdout-purification-comparison",),
}

TABLES = {
    "project-reviewed-017": ("development-fgsm",),
    "project-reviewed-025": ("development-diffusion",),
    "project-reviewed-034": (
        "development-defense-t20-w2",
        "development-defense-t20-w4",
        "development-defense-t30-w2",
        "development-defense-t30-w4",
    ),
    "project-reviewed-039": ("holdout-attacks", "holdout-defenses"),
    "fgsm-defense-code": ("holdout-defenses-fgsm", "holdout-recovery-diffusion-vs-fgsm"),
}

AUDIT_CELL = "project-reviewed-042"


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


def values(cells, cell_id, mime):
    for output in cells[cell_id]["outputs"]:
        data = output.get("data", {})
        if mime in data:
            yield "".join(data[mime])


def write_csv(name, rows):
    with (ROOT / "results" / f"{name}.csv").open("w", newline="") as file:
        csv.writer(file, lineterminator="\n").writerows(rows)


def export_audit(cells):
    import ast

    audit_source = "".join(cells[AUDIT_CELL]["source"])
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
    cells = {cell["metadata"]["id"]: cell for cell in json.loads(NOTEBOOK.read_text())["cells"]}
    (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    for cell_id, names in FIGURES.items():
        for name, encoded in zip(names, values(cells, cell_id, "image/png"), strict=True):
            (ROOT / "figures" / f"{name}.png").write_bytes(base64.b64decode(encoded, validate=True))
    for cell_id, names in TABLES.items():
        for name, html in zip(names, values(cells, cell_id, "text/html"), strict=True):
            parser = TableParser()
            parser.feed(html)
            write_csv(name, parser.rows)
    export_audit(cells)


if __name__ == "__main__":
    main()
