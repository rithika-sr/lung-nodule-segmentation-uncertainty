import torch

from models import count_parameters, get_model


def tiny_model(dropout_rate=0.2):
    return get_model(in_channels=1, out_channels=1, init_features=4, dropout_rate=dropout_rate)


def test_output_matches_input_volume_and_is_a_probability():
    model = tiny_model().eval()
    x = torch.randn(2, 1, 32, 32, 32)
    with torch.no_grad():
        y = model(x)
    assert y.shape == x.shape
    assert y.min() >= 0 and y.max() <= 1


def test_odd_sized_volumes_are_padded_back_to_input_size():
    model = tiny_model().eval()
    x = torch.randn(1, 1, 34, 34, 34)
    with torch.no_grad():
        assert model(x).shape == x.shape


def test_count_parameters_counts_trainable_weights():
    model = tiny_model()
    assert count_parameters(model) == sum(p.numel() for p in model.parameters())
    for p in model.encoder1.parameters():
        p.requires_grad = False
    assert count_parameters(model) < sum(p.numel() for p in model.parameters())


def test_eval_mode_is_deterministic_until_dropout_is_enabled():
    model = tiny_model().eval()
    x = torch.randn(1, 1, 16, 16, 16)
    with torch.no_grad():
        assert torch.equal(model(x), model(x))
        model.enable_dropout()
        assert not torch.equal(model(x), model(x))


def test_enable_dropout_keeps_batchnorm_in_eval_mode():
    model = tiny_model().eval()
    model.enable_dropout()
    batchnorms = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm3d)]
    dropouts = [m for m in model.modules() if isinstance(m, torch.nn.Dropout3d)]
    assert batchnorms and not any(m.training for m in batchnorms)
    assert dropouts and all(m.training for m in dropouts)
