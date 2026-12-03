import csv
from pathlib import Path


def collect_results(results_root=None):
    results_root = Path(results_root or Path(__file__).resolve().parent / "results")
    rows = []
    for path in results_root.rglob("aligned_summary.csv"):
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


if __name__ == "__main__":
    rows = collect_results()
    print(f"rows={len(rows)}")
