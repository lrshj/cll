from pathlib import Path
import json

import pandas as pd


class RunRecorder:
    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_json(self, name: str, payload: dict) -> None:
        destination = self.output_dir / name
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(destination)

    def write_csv(self, name: str, rows: list[dict]) -> None:
        destination = self.output_dir / name
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        pd.DataFrame(rows).to_csv(temporary, index=False)
        temporary.replace(destination)
