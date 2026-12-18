import pandas as pd
import pytest
from scripts.modeling.data.integrity import grouped_holdout, resolve_graph_paths


def test_transitive_split():
    df = pd.DataFrame(dict(split_group=list("aabcd"), parent_record_id=list("12345"),
                           uniprot_id=list("xxyyz"), aptamer_sequence_model=list("ACcGT")))
    train, val = grouped_holdout(df, 42)
    assert sorted([len(train), len(val)]) == [1, 4]
    assert set(val.parent_record_id) == set(grouped_holdout(df.iloc[::-1], 42)[1].parent_record_id)
    with pytest.raises(ValueError):
        grouped_holdout(df.iloc[:4], 42)
    with pytest.raises(ValueError):
        grouped_holdout(df.assign(split_group=""), 42)


def test_graph_resolution(tmp_path):
    local = tmp_path / "graphs" / "fixture.pt"
    local.parent.mkdir()
    local.touch()
    df = pd.DataFrame({"graph_path": [r"obsolete\graphs\fixture.pt"]})
    assert resolve_graph_paths(df, tmp_path).graph_path.iloc[0] == str(local)
    assert df.graph_path.iloc[0].startswith("obsolete")
    local.unlink()
    with pytest.raises(FileNotFoundError):
        resolve_graph_paths(df, tmp_path)


def test_preference_holdout_survives_refresh():
    from scripts.modeling.data.integrity import preference_holdout
    df = pd.DataFrame({"sample_id": ["a", "b", "a", "c", "b"]})
    train, val = preference_holdout(df, 42)
    assert not set(train.sample_id) & set(val.sample_id)
    refreshed, _ = preference_holdout(df.iloc[::-1], 43, set(val.sample_id))
    assert set(refreshed.sample_id) == set(train.sample_id)
    with pytest.raises(ValueError):
        preference_holdout(val, 42)


def test_composition_gradient_and_mask():
    import torch
    from scripts.modeling.losses.generator_losses import structural_regularization_loss
    x = torch.zeros(2, 3, 8)
    x[:, :, 1] = 4
    x.requires_grad_()
    loss = structural_regularization_loss(x, torch.tensor([[1, 7, 0], [0, 0, 0]]))
    loss.backward()
    assert x.grad[0, 0, 1] > 0
    assert x.grad[0, 0, 2] < 0
    assert not x.grad[:, 1:].any() and not x.grad[1].any()
    assert structural_regularization_loss(x, torch.zeros(2, 3, dtype=torch.long)) == 0


def test_parent_marginal_nll():
    import math
    import torch
    from scripts.modeling.losses.parent_marginal import parent_marginal_nll
    x = torch.tensor([0.1, 0.5, 0.8]).log().requires_grad_()
    loss = parent_marginal_nll(x, torch.tensor([1, 1, 7]))
    assert loss.item() == pytest.approx(-(math.log(.3)+math.log(.8))/2)
    loss.backward()
    assert torch.allclose(x.grad, torch.tensor([-1/12, -5/12, -.5]))
    duplicate = parent_marginal_nll(x[[2, 0, 1, 2]], torch.tensor([7, 1, 1, 7]))
    assert duplicate.item() == pytest.approx(loss.item())
    assert torch.isfinite(parent_marginal_nll(x.detach()-5000, torch.tensor([1, 1, 7])))
    with pytest.raises(ValueError):
        parent_marginal_nll(x, torch.tensor([1]))
