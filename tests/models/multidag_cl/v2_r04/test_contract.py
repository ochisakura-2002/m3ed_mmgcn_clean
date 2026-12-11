import pytest
import torch

from models.multidag_cl.deep_integrated_003.model import DeepIntegrated003
from models.experimental.v2_r04.model import ADDED_PARAMETERS, PARAMETERS, R04, build_model
from scripts.runtime.multidag_cl_chain04.integration import PTrack
from scripts.runtime.multidag_cl_v2_r04.online import build_interface
from scripts.runtime.multidag_cl_v2_r04.qualification import (
    initial_gradients, mixed_derivatives, nonzero_j, numerical_qualification, online_qualification, source_gradients,
)


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_fp64_math_and_source_gradients():
    device = torch.device("cpu")
    report = numerical_qualification(device)
    assert all(report["zero_support"].values())
    assert mixed_derivatives(device)["current_same_other"] == -.5
    assert source_gradients(device)["injection_o"]["allowed_and_observed"] == [0, 1, 2, 3]
    assert initial_gradients(device)["shared_preclip_gradients_bitwise"]


def test_online_with_learnable_injections_and_frozen_off():
    off, on = build_model(enabled=False), nonzero_j(R04())
    assert type(off) is DeepIntegrated003
    assert type(build_interface(off)) is PTrack
    assert tuple(sum(p.numel() for p in model.parameters()) for model in (on, on.deployment())) == PARAMETERS
    assert sum(p.numel() for p in on.parameters()) - sum(p.numel() for p in off.parameters()) == ADDED_PARAMETERS
    report = online_qualification(on)
    assert report["path_parity"]["required_pass"]
    assert report["domain"]["persistent_numeric_bytes"] == 12336
    incompatible = [(on, off.state_dict()), (on, on.deployment().state_dict()),
                    (on, {**on.state_dict(), "P_C": on.P_C.double()}),
                    (on, {**on.state_dict(), "J_S": torch.full_like(on.J_S, float("nan"))})]
    for target, state in incompatible:
        with pytest.raises(ValueError, match="checkpoint"):
            target.load_state_dict(state)
