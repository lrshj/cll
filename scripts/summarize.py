from pathlib import Path
import json
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from amr_cil.reporting.summary import summarize_runs


def main() -> None:
    runs = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (PROJECT_ROOT / "outputs").glob("*/summary.json")
    ]
    summary = summarize_runs(runs)
    report_dir = PROJECT_ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(report_dir / "method_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
