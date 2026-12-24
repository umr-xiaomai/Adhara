"""Numerical diagnostics are relative to the learned increment, not base size."""

import copy

import pytest
import torch

from scripts.bench_gwt_delta import main, parameter_error


def test_parameter_error_reports_exact_full_and_base_delta():
    base = torch.nn.Linear(2, 2)
    parent = copy.deepcopy(base)
    with torch.no_grad():
        parent.weight.add_(0.25)
    assert parameter_error(base, parent, parent) == dict(max_abs=0, l2=0, relative_to_learned_delta_l2=0)
    error = parameter_error(base, parent, base)
    assert error["max_abs"] == pytest.approx(0.25)
    assert error["relative_to_learned_delta_l2"] == pytest.approx(1.0)


def test_missing_input_does_not_create_output(tmp_path):
    output = tmp_path / "absent"
    with pytest.raises(FileNotFoundError):
        main([str(tmp_path / "missing"), "--out", str(output)])
    assert not output.exists()
