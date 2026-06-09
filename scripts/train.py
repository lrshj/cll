from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import hydra
from hydra.utils import get_original_cwd

from amr_cil.engine.experiment import run_cil_experiment
from amr_cil.engine.factories import build_method, build_model
from amr_cil.engine.setup import load_or_create_experiment_data
from amr_cil.utils.preflight import validate_experiment_config
from amr_cil.utils.seed import seed_everything


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg) -> None:
    validate_experiment_config(cfg)
    seed_everything(cfg.seed)
    root = Path(get_original_cwd())
    protocol_root = _resolve(root, cfg.protocol_root)
    experiment_data = load_or_create_experiment_data(cfg, protocol_root)
    experiences = tuple(experiment_data.scenario.experiences())
    model = build_model(cfg, experiment_data.protocol, experiences[0].new_classes)
    method = build_method(cfg)
    output_dir = _resolve(root, cfg.output_root) / (
        f"{cfg.method.name}_{cfg.head.name}_seed{cfg.seed}"
    )
    summary = run_cil_experiment(
        cfg,
        experiences,
        model,
        method,
        experiment_data.protocol,
        output_dir,
    )
    print(summary)


def _resolve(root: Path, path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


if __name__ == "__main__":
    main()
