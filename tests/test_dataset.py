import numpy as np
import pytest
import torch

from dataset import LUNA16Dataset


@pytest.fixture
def processed_dir(tmp_path):
    """Tiny synthetic stand-in for the preprocessed LUNA16 patches (not real CT data)."""
    rng = np.random.default_rng(0)
    np.save(tmp_path / "positive_patches.npy", rng.normal(size=(6, 8, 8, 8)).astype(np.float32))
    np.save(tmp_path / "positive_masks.npy", (rng.random((6, 8, 8, 8)) > 0.8).astype(np.float32))
    np.save(tmp_path / "negative_patches.npy", rng.normal(size=(4, 8, 8, 8)).astype(np.float32))
    return tmp_path


def test_split_sizes_follow_the_fractions(processed_dir):
    sizes = {m: len(LUNA16Dataset(processed_dir, mode=m)) for m in ("train", "val", "test")}
    assert sizes == {"train": 7, "val": 1, "test": 2}


def test_items_have_a_channel_axis_and_a_label(processed_dir):
    patch, mask, label = LUNA16Dataset(processed_dir, mode="train")[0]
    assert patch.shape == (1, 8, 8, 8) and mask.shape == (1, 8, 8, 8)
    assert label.shape == (1,) and label.item() in (0.0, 1.0)
    assert patch.dtype == torch.float32


def test_negative_patches_get_empty_masks(processed_dir):
    ds = LUNA16Dataset(processed_dir, mode="train", train_split=1.0, val_split=0.0)
    for i in range(len(ds)):
        _, mask, label = ds[i]
        if label.item() == 0:
            assert mask.sum() == 0


def test_unknown_mode_is_rejected(processed_dir):
    with pytest.raises(ValueError):
        LUNA16Dataset(processed_dir, mode="holdout")
