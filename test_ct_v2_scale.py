import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts.run_ct_v2_scale import ScaleModel, components, weights, subset, CFG


def test_nested_whole_series():
    ids = np.repeat(np.arange(40).astype(str), 3)
    fold = {"name": "G4", "train": list(range(120))}
    previous = set()
    for pct in CFG["percent"]:
        selected = subset(fold, ids, 42, pct)
        assert previous < set(selected)
        assert np.all(np.unique(ids[selected], return_counts=True)[1] == 3)
        previous = set(selected)
    assert len(previous) == len(ids)
    np.testing.assert_allclose(weights(["a", "a", "b"]), [.25, .25, .5])


@pytest.mark.parametrize("family", ["graph", "mlp"])
def test_whole_track_permutation(family):
    torch.manual_seed(42)
    model = ScaleModel(family)
    a = torch.ones(2, 3, 5, dtype=torch.bool)
    a[0, 1:, 1:] = False
    p = a[..., None] & a[..., None, :] & ~torch.eye(5, dtype=torch.bool)
    x = torch.rand(2, 3, 5, 3)
    region = torch.nn.functional.one_hot(torch.randint(5, a.shape), 5).float() * a[..., None]
    b = dict(alive=a, known=a, pairs=p, distance=torch.cdist(x, x) * p, region=region)
    parts, z = components(model, b)
    parts.mean().backward()
    assert parts.shape == (2, 3) and model.direction.grad.norm() > 0
    order = [4, 0, 2, 1, 3]
    moved = {k: v[:, :, order][:, :, :, order] if k in ("distance", "pairs") else v[:, :, order]
             for k, v in b.items()}
    torch.testing.assert_close(components(model, moved), (parts, z), atol=1e-6, rtol=1e-5)
