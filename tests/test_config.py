from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from hydra import compose, initialize_config_dir
import pytest


ROOT_DIR = Path(__file__).parents[1]
CONFIG_DIR = ROOT_DIR / "configs"


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


def test_root_config_composes_with_expected_protocol():
    cfg = compose_config()

    assert cfg.dataset.name == "radioml2016"
    assert cfg.dataset.iq_layout == "NLC"
    assert cfg.dataset.train_x == "C:/code/iq_osr/dataset/rml2016/radio11CTrainX.npy"
    assert cfg.dataset.train_y == "C:/code/iq_osr/dataset/rml2016/radio11CTrainSnrY.npy"
    assert cfg.dataset.test_x == "C:/code/iq_osr/dataset/rml2016/radio11CTestX.npy"
    assert cfg.dataset.test_y == "C:/code/iq_osr/dataset/rml2016/radio11CTestSnrY.npy"
    assert cfg.dataset.label_mapping == {
        "WBFM": 0,
        "QPSK": 1,
        "QAM64": 2,
        "QAM16": 3,
        "PAM4": 4,
        "GFSK": 5,
        "CPFSK": 6,
        "BPSK": 7,
        "8PSK": 8,
        "AM-SSB": 9,
        "AM-DSB": 10,
    }
    assert list(cfg.dataset.snr_levels) == list(range(-20, 20, 2))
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


@pytest.mark.parametrize(
    ("method_name", "target"),
    [
        ("finetune", "amr_cil.methods.finetune.FineTune"),
        ("joint_training", "amr_cil.methods.joint_training.JointTraining"),
        (
            "experience_replay",
            "amr_cil.methods.experience_replay.ExperienceReplay",
        ),
        ("derpp", "amr_cil.methods.derpp.DERPP"),
        ("ewc", "amr_cil.methods.ewc.EWC"),
        ("lwf", "amr_cil.methods.lwf.LwF"),
    ],
)
def test_all_baseline_method_configs_compose(method_name, target):
    cfg = compose_config(f"method={method_name}")

    assert cfg.method.name == method_name
    assert cfg.method.factory._target_ == target


def test_er_and_derpp_configs_use_same_replay_budget():
    er = compose_config("method=experience_replay")
    derpp = compose_config("method=derpp")

    assert er.method.factory.capacity == derpp.method.factory.capacity
    assert er.method.factory.replay_batch_size == derpp.method.factory.replay_batch_size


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
