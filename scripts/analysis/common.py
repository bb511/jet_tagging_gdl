"""What the analysis scripts share: the repository root on sys.path, and a CSV writer.

The scripts in this directory are run as scripts, so Python puts this directory first on
the import path and a plain ``import common`` finds this file; the tests, which load a
script by path, put it there themselves. The lines below also put the repository root on
the path, for the imports from ``src``.
"""

import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def write_csv(path: Path, rows: list[dict[str, object]], header: list[str]) -> None:
    """Rewrite *path* from the rows: unlike a results table, it is never appended to."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
