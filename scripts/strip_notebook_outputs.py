#!/usr/bin/env python3
"""Git clean filter: strip outputs from a Jupyter notebook read on stdin.

Working copies keep their outputs; only what git stores is stripped.
Enable once per clone (from the repository root):

    git config filter.strip-notebook-outputs.clean "python3 scripts/strip_notebook_outputs.py"

`.gitattributes` maps `*.ipynb` to this filter. Clones without the config
simply store notebooks unchanged. Input that is not valid notebook JSON is
passed through untouched, so the filter can never corrupt a file.
"""
import json
import sys


def strip(nb):
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        meta = cell.get("metadata", {})
        meta.pop("execution", None)          # per-cell timing added by some front ends
    return nb


def main():
    raw = sys.stdin.buffer.read()
    try:
        nb = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        sys.stdout.buffer.write(raw)
        return
    out = json.dumps(strip(nb), indent=1, ensure_ascii=False) + "\n"
    sys.stdout.buffer.write(out.encode("utf-8"))


if __name__ == "__main__":
    main()
