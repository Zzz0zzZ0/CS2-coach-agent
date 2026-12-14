import numpy as np
import pytest

pytest.importorskip("torch")
from scripts.topo_utility.information import relative


def test_distances_mask_and_order():
    rng = np.random.default_rng(42)
    c, t = rng.normal(size=(2, 4, 3, 5, 3))
    a, b = rng.random((2, 4, 3, 5)) > .4
    a[..., 0] = b[..., 0] = True
    x = relative(c, a, t, b)
    assert x.shape == (4, 30) and np.isfinite(x).all()
    c[~a] = np.nan
    t[~b] = 9999
    np.testing.assert_allclose(x, relative(c, a, t, b))
    p = [3, 4, 1, 2, 0]
    np.testing.assert_allclose(x, relative(c[:, :, p], a[:, :, p], t, b))
    np.testing.assert_allclose(x, relative(c, a, t[:, :, p], b[:, :, p]))


def test_known_distances():
    c = np.zeros((1, 3, 5, 3))
    a = np.zeros(c.shape[:-1], dtype=bool)
    a[..., 0] = True
    t = c.copy()
    t[..., 0, 0] = [5, 4, 2]
    x = relative(c, a, t, a)
    np.testing.assert_array_equal(x, np.repeat([[5, 4, 2, -1, -2]], 6, axis=1))
    with pytest.raises(ValueError):
        relative(c, a, t, ~np.ones_like(a))
