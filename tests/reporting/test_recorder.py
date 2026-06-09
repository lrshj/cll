import json

import pandas as pd

from amr_cil.reporting.recorder import RunRecorder


def test_run_recorder_writes_json_and_csv(tmp_path):
    recorder = RunRecorder(tmp_path)

    recorder.write_json("summary.json", {"accuracy": 0.8})
    recorder.write_csv("rows.csv", [{"task": 0, "accuracy": 0.8}])

    assert json.loads((tmp_path / "summary.json").read_text()) == {"accuracy": 0.8}
    assert pd.read_csv(tmp_path / "rows.csv").to_dict("records") == [
        {"task": 0, "accuracy": 0.8}
    ]
