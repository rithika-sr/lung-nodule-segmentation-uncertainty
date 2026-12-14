import pytest
import torch

from models import get_model
from utils import CombinedLoss, DiceLoss, dice_coefficient, iou_score, load_checkpoint, save_checkpoint


def masks_with_overlap():
    """Prediction and target with 4 voxels each, 2 of them shared."""
    pred = torch.zeros(1, 1, 4, 4, 4)
    target = torch.zeros(1, 1, 4, 4, 4)
    pred[0, 0, 0, 0, :4] = 0.9
    target[0, 0, 0, 0, 2:4] = 1
    target[0, 0, 0, 1, :2] = 1
    return pred, target


def test_perfect_prediction_scores_one():
    target = torch.zeros(1, 1, 4, 4, 4)
    target[0, 0, 1:3, 1:3, 1:3] = 1
    assert dice_coefficient(target, target) == pytest.approx(1.0)
    assert iou_score(target, target) == pytest.approx(1.0)


def test_partial_overlap_matches_hand_computed_values():
    pred, target = masks_with_overlap()
    # dice = (2*2 + 1) / (4 + 4 + 1), iou = (2 + 1) / (6 + 1), with smooth = 1
    assert dice_coefficient(pred, target) == pytest.approx(5 / 9)
    assert iou_score(pred, target) == pytest.approx(3 / 7)


def test_threshold_binarizes_predictions():
    pred, target = masks_with_overlap()
    assert dice_coefficient(pred * 0.5, target) < dice_coefficient(pred, target)


def test_dice_loss_is_zero_for_a_perfect_soft_prediction():
    target = torch.zeros(1, 1, 4, 4, 4)
    target[0, 0, :2] = 1
    assert DiceLoss()(target, target).item() == pytest.approx(0.0, abs=1e-6)
    assert DiceLoss()(1 - target, target).item() > 0.9


def test_combined_loss_weights_dice_and_bce():
    pred, target = masks_with_overlap()
    pred = pred.clamp(0.05, 0.95)
    dice, bce = DiceLoss()(pred, target), torch.nn.BCELoss()(pred, target)
    loss = CombinedLoss(dice_weight=0.3, bce_weight=0.7)(pred, target)
    assert loss.item() == pytest.approx((0.3 * dice + 0.7 * bce).item())


def test_checkpoint_round_trip(tmp_path):
    model = get_model(init_features=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(model, optimizer, epoch=3, loss=0.25, filepath=path)

    restored = get_model(init_features=4)
    epoch, loss = load_checkpoint(restored, torch.optim.Adam(restored.parameters()), path)
    assert (epoch, loss) == (3, 0.25)
    for a, b in zip(model.state_dict().values(), restored.state_dict().values()):
        assert torch.equal(a, b)
