import torch

from amr_cil.engine.checkpoint import load_checkpoint, save_checkpoint


def test_checkpoint_restores_model_and_method_state(tmp_path):
    model = torch.nn.Linear(2, 2)
    original = model.weight.detach().clone()
    path = tmp_path / "task.pt"
    save_checkpoint(
        path,
        model=model,
        method_state={"value": 7},
        task_id=1,
        protocol_fingerprint="abc",
    )
    with torch.no_grad():
        model.weight.zero_()

    payload = load_checkpoint(path, model, expected_protocol_fingerprint="abc")

    assert torch.equal(model.weight, original)
    assert payload["method"] == {"value": 7}
    assert payload["task_id"] == 1


def test_checkpoint_rejects_protocol_mismatch(tmp_path):
    model = torch.nn.Linear(2, 2)
    path = tmp_path / "task.pt"
    save_checkpoint(path, model, {}, 0, protocol_fingerprint="first")

    try:
        load_checkpoint(path, model, expected_protocol_fingerprint="other")
    except ValueError as error:
        assert "fingerprint" in str(error)
    else:
        raise AssertionError("protocol mismatch must be rejected")
