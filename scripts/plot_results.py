from pathlib import Path
import json
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from amr_cil.reporting.plots import (
    plot_accuracy_curve,
    plot_accuracy_matrix,
    plot_snr_accuracy,
    plot_task_metric,
)


def main() -> None:
    output_root = PROJECT_ROOT / "outputs"
    report_dir = PROJECT_ROOT / "reports" / "figures"
    report_dir.mkdir(parents=True, exist_ok=True)
    task_rows = []
    snr_rows = []
    for metrics_path in output_root.glob("*/task_metrics.json"):
        summary = json.loads(
            (metrics_path.parent / "summary.json").read_text(encoding="utf-8")
        )
        method = f"{summary['method']}_{summary['head']}"
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        for row in payload["tasks"]:
            task_rows.append({**row, "method": method})
        final = payload["tasks"][-1]
        for snr, accuracy in final["per_snr_accuracy"].items():
            snr_rows.append(
                {"method": method, "snr": float(snr), "accuracy": accuracy}
            )
    if not task_rows:
        raise ValueError("no task_metrics.json files found under outputs")
    frame = pd.DataFrame(task_rows)
    for suffix in ("pdf", "png"):
        plot_accuracy_curve(frame, report_dir / f"accuracy_curve.{suffix}")
        plot_task_metric(
            frame,
            "forgetting",
            report_dir / f"forgetting_curve.{suffix}",
            "Average forgetting",
        )
        plot_task_metric(
            frame,
            "current_accuracy",
            report_dir / f"new_class_accuracy.{suffix}",
            "New-class accuracy",
        )
        plot_snr_accuracy(
            pd.DataFrame(snr_rows),
            report_dir / f"snr_accuracy.{suffix}",
        )

    matrix_path = next(output_root.glob("*/accuracy_matrix.csv"), None)
    if matrix_path is not None:
        for suffix in ("pdf", "png"):
            plot_accuracy_matrix(
                pd.read_csv(matrix_path),
                report_dir / f"accuracy_matrix.{suffix}",
            )


if __name__ == "__main__":
    main()
