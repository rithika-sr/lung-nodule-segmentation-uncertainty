import pytest
import torch

from models import get_model
from uncertainty import MonteCarloDropout, analyze_uncertainty_statistics, visualize_uncertainty


def run_mc(dropout_rate, n_samples=8):
    model = get_model(init_features=4, dropout_rate=dropout_rate)
    mc = MonteCarloDropout(model, device="cpu", n_samples=n_samples)
    x = torch.randn(2, 1, 16, 16, 16)
    return x, *mc.predict_with_uncertainty(x)


def test_mc_dropout_returns_mean_and_variance_per_voxel():
    x, mean, var = run_mc(dropout_rate=0.3)
    assert mean.shape == x.shape and var.shape == x.shape
    assert mean.min() >= 0 and mean.max() <= 1
    assert var.min() >= 0
    assert var.max() > 0  # dropout makes the passes differ


def test_without_dropout_there_is_no_epistemic_variance():
    _, _, var = run_mc(dropout_rate=0.0)
    assert torch.allclose(var, torch.zeros_like(var))


def test_evaluate_uncertainty_concatenates_batches():
    model = get_model(init_features=4)
    mc = MonteCarloDropout(model, device="cpu", n_samples=3)
    batches = [(torch.randn(2, 1, 16, 16, 16), torch.zeros(2, 1, 16, 16, 16), torch.zeros(2, 1)) for _ in range(3)]
    results = mc.evaluate_uncertainty(batches)
    assert {k: v.shape[0] for k, v in results.items()} == {
        "images": 6, "masks": 6, "predictions": 6, "uncertainties": 6,
    }


def test_uncertainty_statistics_split_correct_and_incorrect_voxels():
    predictions = torch.tensor([0.9, 0.8, 0.2, 0.7])
    masks = torch.tensor([1.0, 1.0, 0.0, 0.0])  # last voxel is wrong
    uncertainties = torch.tensor([0.01, 0.02, 0.03, 0.20])
    stats = analyze_uncertainty_statistics(uncertainties, predictions, masks)
    assert stats["mean_uncertainty_correct"] == pytest.approx(0.02)
    assert stats["mean_uncertainty_incorrect"] == pytest.approx(0.20)
    assert stats["mean_uncertainty_incorrect"] > stats["mean_uncertainty_correct"]


def test_visualization_renders_a_figure(tmp_path):
    vol = torch.rand(1, 8, 8, 8)
    fig = visualize_uncertainty(vol, vol > 0.5, vol, vol * 0.1, slice_idx=4, save_path=tmp_path / "u.png")
    assert (tmp_path / "u.png").stat().st_size > 0
    assert len(fig.axes) >= 6

