import torch

from amr_cil.methods.ewc import EWC


def test_ewc_penalty_is_zero_before_parameters_change():
    model = torch.nn.Linear(2, 2)
    method = EWC(lambda_ewc=10.0)
    method.previous_parameters = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }
    method.fisher = {
        name: torch.ones_like(parameter) for name, parameter in model.named_parameters()
    }

    assert method.parameter_penalty(model).item() == 0.0


def test_ewc_penalty_uses_only_old_rows_after_dynamic_head_expansion():
    old = torch.nn.Linear(2, 2)
    expanded = torch.nn.Linear(2, 3)
    with torch.no_grad():
        expanded.weight[:2].copy_(old.weight)
        expanded.bias[:2].copy_(old.bias)
        expanded.weight[2].fill_(100)
        expanded.bias[2].fill_(100)
    method = EWC(lambda_ewc=1.0)
    method.previous_parameters = {
        name: parameter.detach().clone() for name, parameter in old.named_parameters()
    }
    method.fisher = {
        name: torch.ones_like(parameter) for name, parameter in old.named_parameters()
    }

    assert method.parameter_penalty(expanded).item() == 0.0
