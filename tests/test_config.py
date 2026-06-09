from pathlib import Path

from hydra import compose, initialize_config_dir


def test_root_config_composes():
    config_dir = Path(__file__).parents[1] / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name="config")

    assert cfg.dataset.name == "radioml2016"
    assert cfg.scenario.name == "class_incremental"
    assert cfg.model.name == "cnn1d"
    assert cfg.head.name == "fixed"
    assert cfg.training.batch_size == 128
