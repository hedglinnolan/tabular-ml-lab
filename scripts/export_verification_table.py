#!/usr/bin/env python
"""Write the verification table, and the R script, from the Technical FAQ registry.

The table lists, for every number the app reports, the function or object that
computes it, whether that is a published package or the application's own code,
and how it was verified. It is written from `ml/technical_faq` (each entry's
`rows`), the same registry the Theory Reference page renders, so the page and
any published table cannot disagree.

Usage (from the repository root)
--------------------------------
    python scripts/export_verification_table.py
        writes docs/technical_faq/verification_table.csv and .md
    python scripts/export_verification_table.py --r-script
        also writes tests/r/technical_faq_examples.R (the worked examples' R code)
    python scripts/export_verification_table.py --pin <file>
        reads the output of `Rscript --vanilla tests/r/technical_faq_examples.R`
        saved in <file> and writes ml/technical_faq/r_values.json
    python scripts/export_verification_table.py --out-dir <dir>
        writes the table somewhere else

`tests/test_the_technical_faq_examples_agree.py` fails when the committed
table or R script differs from what this script writes.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml import technical_faq as faq  # noqa: E402

DEFAULT_OUT = Path("docs") / "technical_faq"
COLUMNS = ("Number reported", "Function or object", "Package or custom", "Verification method",
           "Technical FAQ entry")


def table_rows():
    for e, row in faq.verification_rows():
        yield (e.title, row.obj, row.package, row.method, f"#{e.anchor}")


def table_csv() -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLUMNS)
    for r in table_rows():
        w.writerow(r)
    return buf.getvalue()


def _md_cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def table_markdown() -> str:
    lines = [
        "# Verification table",
        "",
        "Written by `scripts/export_verification_table.py` from `ml/technical_faq`, the registry "
        "the Technical FAQ on the Theory Reference page renders. Do not edit it directly.",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "---|" * len(COLUMNS),
    ]
    for r in table_rows():
        lines.append("| " + " | ".join(_md_cell(c) for c in r) + " |")
    return "\n".join(lines) + "\n"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def pin(output_file: Path) -> Path:
    version, values = faq.parse_r_output(output_file.read_text(encoding="utf-8-sig"))
    if not values:
        raise SystemExit(f"No values found in {output_file}")
    expected = {e.anchor: {v.name for v in e.example.values}
                for e in faq.ENTRIES if e.example is not None}
    missing = [f"{a}: {n}" for a, names in expected.items() for n in names
               if n not in values.get(a, {})]
    if missing:
        raise SystemExit("R printed no value for: " + "; ".join(missing))
    data = {"r_version": version, "script": str(faq.R_SCRIPT_PATH).replace("\\", "/"),
            "values": {a: {n: values[a][n] for n in sorted(names)}
                       for a, names in expected.items()}}
    write_text(faq.R_VALUES_PATH, json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return faq.R_VALUES_PATH


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=ROOT / DEFAULT_OUT)
    ap.add_argument("--r-script", action="store_true", help="also write the R script")
    ap.add_argument("--pin", type=Path, help="R output to pin in r_values.json")
    args = ap.parse_args(argv)

    if args.pin:
        print(f"wrote {pin(args.pin)}")
        return 0
    csv_path = args.out_dir / "verification_table.csv"
    md_path = args.out_dir / "verification_table.md"
    write_text(csv_path, table_csv())
    write_text(md_path, table_markdown())
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    if args.r_script:
        r_path = ROOT / faq.R_SCRIPT_PATH
        write_text(r_path, faq.r_script())
        print(f"wrote {r_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
