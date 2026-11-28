"""Step 9: build the blind annotation website for the human audit.

Reads outputs/audit/audit_sheet.csv (pair_id, summary, argument; no model scores), fills the pairs into
audit_site_template.html and writes a self-contained page, outputs/audit/site/retention_audit.html,
published as a claude.ai Artifact.

On the page each annotator labels every pair (covered 0/1/2, distorted 0/1, notes). Labels are saved to
the artifact's own database, one record per annotator at labels/<annotator id>: annotators cannot read
each other's records (independent labelling), the owner can read all of them, and Claude reads them
back with the ArtifactData tool for audit.py (python main.py analyze --labels <file>).

Run by main.py (analyze stage).
"""
import json
from pathlib import Path

import pandas as pd

from .common import AUDIT

OUT = AUDIT / "site" / "retention_audit.html"
TEMPLATE_FILE = Path(__file__).with_name("audit_site_template.html")   # the page; the pairs are filled in below


def clean(text: str) -> str:
    """Remove zero-width spaces and collapse all whitespace to single spaces.

    Args:
        text (str): The text to clean.

    Returns:
        str: The cleaned text.
    """
    return " ".join(str(text).replace("\u200b", "").split())


def main() -> None:
    """Fill the 60 audit pairs into the page template and save outputs/audit/site/retention_audit.html."""
    sheet = pd.read_csv(AUDIT / "audit_sheet.csv").sort_values("pair_id")
    pairs = [dict(id=row.pair_id, summary=clean(row.summary), argument=clean(row.argument))
             for row in sheet.itertuples()]
    data = json.dumps(pairs, ensure_ascii=False).replace("<", "\\u003c")
    html = TEMPLATE_FILE.read_text(encoding="utf-8").replace("__PAIRS_JSON__", data).replace("__N__", str(len(pairs)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({len(pairs)} pairs, {len(html) / 1024:.0f} KB)")
