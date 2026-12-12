import pytest
import torch


@pytest.fixture(autouse=True)
def cpu_seed():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(44)
