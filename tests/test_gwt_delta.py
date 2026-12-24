"""Small CPU-only codec tests; no model training, inference or network access."""

import copy

import pytest
import torch
from torch import nn

from scripts.gwt_delta import apply_delta, encode_delta, payload_bytes


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class SmallModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.arange(24, dtype=torch.float32).reshape(4, 6) / 16)
        self.bias = nn.Parameter(torch.zeros(4))
        self.register_buffer("count", torch.tensor(7, dtype=torch.int64))
        self.register_buffer("scratch", torch.tensor([1.0, 2.0]), persistent=False)
        self.marker = "base"


def changed_pair():
    base = SmallModule()
    parent = copy.deepcopy(base)
    with torch.no_grad():
        parent.weight.add_(torch.linspace(-0.37, 0.51, parent.weight.numel()).reshape(parent.weight.shape))
        parent.bias.add_(torch.tensor([-0.25, 0.0, 0.125, 0.5]))
    parent.marker = "parent"
    parent.parent_only = {"cache": torch.ones(2), "optimizer": "not exported"}
    return base, parent


def expect_rejected(call):
    with pytest.raises((TypeError, ValueError)):
        call()


def test_round_trip_error_bound_base_unchanged_and_no_parent_state():
    base, parent = changed_pair()
    original = {name: value.clone() for name, value in base.state_dict().items()}
    base.weight.grad = torch.ones_like(base.weight)
    package = encode_delta(base, parent)
    result = apply_delta(base, package)
    assert result is not base and result is not parent
    assert result.marker == "base" and not hasattr(result, "parent_only")
    assert result.weight.grad is None and torch.equal(base.weight.grad, torch.ones_like(base.weight))
    assert torch.equal(result.scratch, base.scratch)
    for name, value in base.state_dict().items():
        assert torch.equal(value, original[name])
    for entry in package["parameters"]:
        name = entry["name"]
        old, target = dict(base.named_parameters())[name], dict(parent.named_parameters())[name]
        actual = dict(result.named_parameters())[name]
        tolerance = torch.finfo(torch.float32).eps * (old.abs() + target.abs() + 1) * 2
        assert bool(((actual - target).abs() <= entry["scale"] / 2 + tolerance).all())
        assert actual.data_ptr() != old.data_ptr()
        assert entry["scale"].dtype == torch.float32 and entry["scale"].shape == torch.Size([])
        assert entry["values"].dtype == torch.int8
        assert entry["values"].device.type == entry["scale"].device.type == "cpu"


def test_zero_delta_is_exact_including_signed_zero():
    base = nn.Linear(3, 2)
    with torch.no_grad():
        base.weight[0, 0] = -0.0
    package = encode_delta(base, copy.deepcopy(base))
    result = apply_delta(base, package, shuffle_seed=5)
    for entry in package["parameters"]:
        assert entry["scale"].item() == 1.0
        assert int(torch.count_nonzero(entry["values"])) == 0
    for name, old in base.named_parameters():
        actual = dict(result.named_parameters())[name]
        assert torch.equal(old.detach().reshape(-1).view(torch.uint8), actual.detach().reshape(-1).view(torch.uint8))


def test_scalar_empty_and_subnormal_parameters():
    base = nn.Module()
    base.register_parameter("scalar", nn.Parameter(torch.tensor(0.0)))
    base.register_parameter("empty", nn.Parameter(torch.empty(0, 2)))
    parent = copy.deepcopy(base)
    with torch.no_grad():
        parent.scalar.copy_(torch.nextafter(torch.tensor(0.0), torch.tensor(1.0)))
    package = encode_delta(base, parent)
    result = apply_delta(base, package, shuffle_seed=17)
    assert torch.equal(result.scalar, parent.scalar)
    assert result.empty.shape == (0, 2)
    assert payload_bytes(package) == 1 + 4 + 4


def test_shuffle_preserves_each_tensor_distribution_is_repeatable_and_private():
    base = nn.Module()
    base.register_parameter("weight", nn.Parameter(torch.zeros(8, 8)))
    base.register_parameter("bias", nn.Parameter(torch.zeros(17)))
    parent = copy.deepcopy(base)
    with torch.no_grad():
        parent.weight.copy_(torch.arange(-32, 32, dtype=torch.float32).reshape(8, 8) / 64)
        parent.bias.copy_(torch.arange(-8, 9, dtype=torch.float32) / 16)
    package = encode_delta(base, parent)
    saved_values = [entry["values"].clone() for entry in package["parameters"]]
    random_state = torch.random.get_rng_state().clone()
    direct = apply_delta(base, package)
    shuffled = apply_delta(base, package, shuffle_seed=123)
    repeated = apply_delta(base, package, shuffle_seed=123)
    assert torch.equal(torch.random.get_rng_state(), random_state)
    for name, parameter in direct.named_parameters():
        actual = dict(shuffled.named_parameters())[name]
        assert torch.equal(parameter.flatten().sort().values, actual.flatten().sort().values)
        assert torch.equal(actual, dict(repeated.named_parameters())[name])
    assert not torch.equal(shuffled.weight, direct.weight)
    assert all(torch.equal(entry["values"], saved) for entry, saved in zip(package["parameters"], saved_values))


def test_weights_only_round_trip_and_payload_vs_actual_file_size(tmp_path):
    base, parent = changed_pair()
    package = encode_delta(base, parent)
    path = tmp_path / "delta.pt"
    torch.save(package, path)
    loaded = torch.load(path, weights_only=True, map_location="cpu")
    assert torch.equal(apply_delta(base, loaded).weight, apply_delta(base, package).weight)
    logical_bytes = sum(parameter.numel() + 4 for parameter in base.parameters())
    assert payload_bytes(loaded) == logical_bytes
    assert path.stat().st_size > logical_bytes
    print(f"delta payload tensor+scale bytes={logical_bytes}; torch.save file bytes={path.stat().st_size}")


def test_cpu_float32_payload_ignores_global_allocation_defaults():
    base, parent = changed_pair()
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with torch.device("meta"):
            package = encode_delta(base, parent)
            zero_package = encode_delta(base, base)
            result = apply_delta(base, package, shuffle_seed=123)
    finally:
        torch.set_default_dtype(previous_dtype)
    for entry in package["parameters"] + zero_package["parameters"]:
        assert entry["scale"].dtype == torch.float32
        assert entry["scale"].device.type == entry["values"].device.type == "cpu"
    assert result.weight.device.type == "cpu" and result.weight.dtype == torch.float32


@pytest.mark.parametrize("change", ["name", "shape", "dtype", "buffer", "nonpersistent", "buffer_dtype", "alias"])
def test_encode_rejects_incompatible_parent(change):
    base, parent = changed_pair()
    if change == "name":
        parent.register_parameter("extra", nn.Parameter(torch.zeros(1)))
    elif change == "shape":
        parent.weight = nn.Parameter(torch.zeros(1, 24))
    elif change == "dtype":
        parent.weight = nn.Parameter(parent.weight.double())
    elif change == "buffer":
        parent.count.add_(1)
    elif change == "nonpersistent":
        parent.scratch.add_(1)
    elif change == "buffer_dtype":
        parent.count = parent.count.to(torch.int32)
    else:
        base.alias = base.weight
        parent.alias = nn.Parameter(parent.weight.detach().clone())
    expect_rejected(lambda: encode_delta(base, parent))


@pytest.mark.parametrize("where", ["base_parameter", "parent_parameter", "base_buffer", "parent_buffer"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_encode_rejects_nonfinite_model_values(where, value):
    base, parent = changed_pair()
    model = base if where.startswith("base") else parent
    with torch.no_grad():
        tensor = model.scratch if where.endswith("buffer") else model.weight
        tensor.flatten()[0] = value
    expect_rejected(lambda: encode_delta(base, parent))


@pytest.mark.parametrize("change", ["parameter", "buffer", "nonpersistent"])
def test_apply_rejects_different_base_contents(change):
    base, parent = changed_pair()
    package = encode_delta(base, parent)
    other = copy.deepcopy(base)
    with torch.no_grad():
        if change == "parameter":
            other.weight.add_(0.001)
        elif change == "buffer":
            other.count.add_(1)
        else:
            other.scratch.add_(1)
    expect_rejected(lambda: apply_delta(other, package))


@pytest.mark.parametrize("change", ["top_fields", "format", "hash", "entries", "duplicate", "name", "shape",
                                     "broadcast", "dtype", "values_dtype", "scale_shape", "scale_dtype",
                                     "scale_nan", "scale_inf", "scale_zero", "scale_negative", "decode_inf"])
def test_apply_and_size_reject_malformed_package(change):
    base, parent = changed_pair()
    package = encode_delta(base, parent)
    entry = package["parameters"][0]
    if change == "top_fields":
        package["optimizer"] = {}
    elif change == "format":
        package["format"] = "unknown"
    elif change == "hash":
        package["base_sha256"] = "x" * 64
    elif change == "entries":
        package["parameters"] = tuple(package["parameters"])
    elif change == "duplicate":
        package["parameters"].append(copy.deepcopy(entry))
    elif change == "name":
        entry["name"] = "missing"
    elif change == "shape":
        entry["shape"] = [1, entry["values"].numel()]
    elif change == "broadcast":
        entry["shape"] = [1]
        entry["values"] = torch.zeros(1, dtype=torch.int8)
    elif change == "dtype":
        entry["dtype"] = "float64"
    elif change == "values_dtype":
        entry["values"] = entry["values"].float()
    elif change == "scale_shape":
        entry["scale"] = entry["scale"].reshape(1)
    elif change == "scale_dtype":
        entry["scale"] = entry["scale"].double()
    elif change == "decode_inf":
        entry["scale"] = torch.tensor(torch.finfo(torch.float32).max)
        entry["values"].fill_(127)
    else:
        value = {"scale_nan": float("nan"), "scale_inf": float("inf"),
                 "scale_zero": 0.0, "scale_negative": -1.0}[change]
        entry["scale"] = torch.tensor(value)
    expect_rejected(lambda: apply_delta(base, package))
    if change not in {"name", "broadcast", "decode_inf"}:
        expect_rejected(lambda: payload_bytes(package))


@pytest.mark.parametrize("seed", [True, 1.5, "4", -(2 ** 63) - 1, 2 ** 64])
def test_apply_rejects_invalid_shuffle_seed(seed):
    base, parent = changed_pair()
    expect_rejected(lambda: apply_delta(base, encode_delta(base, parent), shuffle_seed=seed))


def test_parameter_aliases_survive_and_extra_state_is_rejected():
    base, parent = changed_pair()
    base.alias, parent.alias = base.weight, parent.weight
    package = encode_delta(base, parent)
    result = apply_delta(base, package)
    assert result.alias is result.weight
    assert len(package["parameters"]) == 2

    class ExtraState(nn.Module):
        def get_extra_state(self):
            return {"fast_state": 1}

    expect_rejected(lambda: encode_delta(ExtraState(), ExtraState()))


def test_float32_subtraction_overflow_is_rejected():
    base = nn.Linear(1, 1, bias=False)
    parent = copy.deepcopy(base)
    with torch.no_grad():
        base.weight.fill_(-torch.finfo(torch.float32).max)
        parent.weight.fill_(torch.finfo(torch.float32).max)
    expect_rejected(lambda: encode_delta(base, parent))
