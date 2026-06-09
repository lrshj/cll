from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from hydra import compose, initialize_config_dir


ROOT_DIR = Path(__file__).parents[1]
CONFIG_DIR = ROOT_DIR / "configs"


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


def test_root_config_composes_with_expected_protocol():
    cfg = compose_config()

    assert cfg.dataset.name == "radioml2016"
    assert cfg.dataset.label_mapping == {
        "BPSK": 0,
        "QPSK": 1,
        "8PSK": 2,
        "PAM4": 3,
        "QAM16": 4,
        "QAM64": 5,
    }
    assert cfg.scenario.name == "class_incremental"
    assert [task.name for task in cfg.scenario.tasks] == [
        "task_1",
        "task_2",
        "task_3",
    ]
    assert [list(task.classes) for task in cfg.scenario.tasks] == [
        ["BPSK", "QPSK"],
        ["8PSK", "PAM4"],
        ["QAM16", "QAM64"],
    ]
    assert cfg.model.name == "cnn1d"
    assert cfg.head.name == "fixed"
    assert cfg.method.factory._target_ == "amr_cil.methods.finetune.FineTune"
    assert cfg.training.batch_size == 128


def test_dynamic_head_config_composes():
    cfg = compose_config("head=dynamic")

    assert cfg.head.name == "dynamic"
    assert cfg.scenario.name == "class_incremental"
    assert cfg.method.factory._target_ == "amr_cil.methods.finetune.FineTune"


def test_pytest_is_a_development_dependency():
    with (ROOT_DIR / "pyproject.toml").open("rb") as pyproject_file:
        pyproject = tomllib.load(pyproject_file)

    assert "pytest" not in pyproject["project"]["dependencies"]
    assert "pytest" in pyproject["project"]["optional-dependencies"]["dev"]
    assert (
        "tomli; python_version < '3.11'"
        in pyproject["project"]["optional-dependencies"]["dev"]
    )


def test_gitignore_excludes_generated_files():
    ignored_patterns = set(
        (ROOT_DIR / ".gitignore").read_text(encoding="utf-8").splitlines()
    )

    assert {
        "__pycache__/",
        "*.py[cod]",
        ".pytest_cache/",
        "outputs/",
        "protocols/",
        "*.egg-info/",
    } <= ignored_patterns
