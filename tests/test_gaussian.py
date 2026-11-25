from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianpaintbrush.gaussian import Gaussian
from gaussianpaintbrush.geometry import local_frame, normalize


def sample(**changes):
    parameters = dict(
        centre=np.array([1., 2., 3.]), orientation=local_frame([1, 2, 3]),
        su=0.2, sv=0.2, epsilon=0.05 * 0.2, colour=(0.2, 0.4, 0.8),
        peak_opacity=0.7, triangle_index=4, barycentric=np.array([0.2, 0.3, 0.5]),
        reference_normal=normalize([1, 2, 3]),
    )
    parameters.update(changes)
    return Gaussian(**parameters)


def test_gaussian_preserves_attributes_and_derives_covariance():
    gaussian = sample()
    assert_allclose(gaussian.centre, [1, 2, 3])
    assert gaussian.triangle_index == 4
    assert gaussian.peak_opacity == 0.7
    assert_allclose(gaussian.orientation[:, 2], gaussian.reference_normal)
    assert_allclose(np.linalg.eigvalsh(gaussian.covariance), [0.0001, 0.04, 0.04])
    covariance = gaussian.covariance
    covariance[:] = 0
    assert np.all(np.linalg.eigvalsh(gaussian.covariance) > 0)


def test_gaussian_copies_and_protects_inputs():
    centre = np.array([1., 2., 3.])
    orientation = local_frame([1, 2, 3])
    gaussian = sample(centre=centre, orientation=orientation)
    centre[:] = 0
    orientation[:] = 0
    assert_allclose(gaussian.centre, [1, 2, 3])
    assert_allclose(gaussian.orientation.T @ gaussian.orientation, np.eye(3), atol=1e-14)
    with pytest.raises(ValueError):
        gaussian.orientation[0, 0] = 0
    with pytest.raises(FrozenInstanceError):
        gaussian.su = 1


@pytest.mark.parametrize("changes", [
    {"centre": [0, np.nan, 0]}, {"orientation": np.eye(2)}, {"su": 0},
    {"epsilon": 0.3}, {"colour": [0, 2, 0]}, {"peak_opacity": -0.1},
    {"peak_opacity": np.nan}, {"triangle_index": -1}, {"triangle_index": 1.5},
    {"barycentric": [0, 0, 0]}, {"barycentric": [-0.1, 0.5, 0.6]},
    {"reference_normal": [0, 0, 0]},
])
def test_invalid_gaussian_rejected(changes):
    with pytest.raises(ValueError):
        sample(**changes)


def test_tangent_opacity_in_world_units():
    gaussian = sample(su=0.1, sv=0.25)
    radius = np.arange(4)
    expected = gaussian.peak_opacity * np.array([1, 0.60653066, 0.13533528, 0.01110900])
    for sign in (-1, 1):
        for qu, qv in [(sign * radius * gaussian.su, 0), (0, sign * radius * gaussian.sv)]:
            alpha = gaussian.tangent_opacity(qu, qv)
            assert_allclose(alpha, expected, atol=1e-8)
            assert np.all(np.diff(alpha) < 0)
    assert_allclose(gaussian.tangent_opacity(gaussian.su, -gaussian.sv),
                    gaussian.peak_opacity * np.exp(-1))
