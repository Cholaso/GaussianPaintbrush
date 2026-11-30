"""Numerical painting tests deliberately avoid importing PyVista or VTK."""

from dataclasses import dataclass, replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianpaintbrush.gaussian import AlignmentMode
from gaussianpaintbrush.painting import BrushSettings, StrokeSampler


@dataclass
class Hit:
    position: np.ndarray
    triangle_index: int = 0
    normal: object = (0, 0, 1)
    barycentric: object = (0.2, 0.3, 0.5)


def plane(x, y):
    return Hit(np.array([x / 100, y / 100, 0.]))


def stroke(events, settings=BrushSettings(0.1), pick=plane):
    sampler = StrokeSampler(10)
    result = sampler.begin((0, 0), pick, settings)
    for x in events:
        result.extend(sampler.move((x, 0), pick, settings))
    return sampler, result


def test_brush_snapshots_colour_and_convention():
    colour = [0.2, 0.4, 0.6]
    settings = BrushSettings(0.2, colour=colour, opacity=0.4, sampling_density=4)
    colour[:] = [1, 1, 1]
    assert settings.colour == (0.2, 0.4, 0.6)
    assert settings.spacing == 0.05
    sample = settings.gaussian(plane(10, 10))
    assert_allclose([sample.su, sample.sv, sample.epsilon], [0.2, 0.2, 0.01])
    assert sample.peak_opacity == 0.4


@pytest.mark.parametrize("changes", [
    {"size": 0}, {"size": -1}, {"size": np.nan}, {"size": np.inf},
    {"sampling_density": 0}, {"sampling_density": -1},
    {"sampling_density": np.nan}, {"sampling_density": np.inf},
    {"opacity": -0.1}, {"opacity": 1.1}, {"opacity": np.inf}, {"opacity": np.nan},
    {"colour": [-1, 0, 0]}, {"colour": [0, 1.1, 0]},
    {"colour": [np.nan, 0, 0]}, {"colour": [0, np.inf, 0]}, {"colour": [0, 0]},
])
def test_invalid_brush(changes):
    with pytest.raises(ValueError):
        replace(BrushSettings(0.1), **changes)


def test_initial_stationary_and_minimum_spacing():
    sampler, samples = stroke([0, 0, 1, 2, 3, 4, 5, 6])
    assert len(samples) == 2
    assert_allclose([s.centre[0] for s in samples], [0, 0.05], atol=1e-12)
    assert sampler.active and sampler.last_accepted is not None
    assert sampler.accumulated_distance == pytest.approx(0.01)


def test_density_and_event_frequency():
    for density in (0.5, 2, 5):
        settings = BrushSettings(0.1, sampling_density=density)
        _, fast = stroke([100], settings)
        _, slow = stroke(np.linspace(0, 100, 401), settings)
        assert len(fast) == len(slow)
        assert_allclose([s.centre for s in fast], [s.centre for s in slow], atol=1e-11)
        assert_allclose(np.diff([s.centre[0] for s in fast]), settings.spacing, atol=1e-11)
    assert len(stroke([100], BrushSettings(0.1, sampling_density=5))[1]) > len(
        stroke([100], BrushSettings(0.1, sampling_density=0.5))[1])


def test_subpixel_refinement_and_actual_curved_intersections():
    settings = BrushSettings(0.1, sampling_density=2)

    def curved(x, y):
        t = x * 0.5
        return Hit(np.array([np.sin(t), 0, np.cos(t)]),
                   normal=np.array([np.sin(t), 0, np.cos(t)]))

    _, fast = stroke([2], settings, curved)
    _, slow = stroke(np.linspace(0, 2, 201), settings, curved)
    assert len(fast) > 15
    assert abs(len(fast) - len(slow)) <= 1
    for sample in fast:
        assert_allclose(np.linalg.norm(sample.centre), 1, atol=1e-14)
    assert_allclose([s.centre for s in fast[:15]], [s.centre for s in slow[:15]], atol=1e-4)


def test_end_and_reset():
    sampler, samples = stroke([6])
    sampler.end()
    assert not sampler.active
    assert sampler.previous_cursor is sampler.previous_hit is sampler.last_accepted is None
    assert sampler.accumulated_distance == 0
    assert sampler.move((20, 0), plane, BrushSettings(0.1)) == []
    assert len(sampler.begin((6, 0), plane, BrushSettings(0.1))) == 1


def test_failed_hits_break_continuity_and_reentry_places_dab():
    def gap(x, y):
        return None if 4 <= x <= 8 else plane(x, y)

    sampler, samples = stroke([3, 6], pick=gap)
    assert sampler.previous_hit is sampler.last_accepted is None
    assert sampler.accumulated_distance == 0
    samples += sampler.move((10, 0), gap, BrushSettings(0.1))
    assert_allclose([s.centre[0] for s in samples], [0, 0.09])
    empty = StrokeSampler(10)
    assert empty.begin((5, 0), gap, BrushSettings(0.1)) == []
    assert empty.move((5, 0), gap, BrushSettings(0.1)) == []


@pytest.mark.parametrize("kind", ["depth", "normal", "region"])
def test_discontinuities_restart_without_bridging(kind):
    def pick(x, y):
        hit = plane(x, y)
        if x >= 3:
            if kind == "depth":
                hit.position[2] = 1
            if kind == "normal":
                hit.normal = (0, 0, -1)
            hit.triangle_index = 1
        return hit

    sampler = StrokeSampler(10, lambda a, b: a.triangle_index == b.triangle_index
                            if kind == "region" else True)
    settings = BrushSettings(0.1)
    samples = sampler.begin((0, 0), pick, settings)
    samples += sampler.move((4, 0), pick, settings)
    assert len(samples) == 2
    assert_allclose(samples[1].centre[:2], [0.03, 0])
    assert sampler.accumulated_distance == pytest.approx(0.01)


def test_existing_samples_and_alignment_are_independent_of_brush():
    settings = BrushSettings(0.1)
    sample = settings.gaussian(Hit(np.array([1., 2., 3.]), normal=(1, 0, 0)))
    centre, frame, normal, weights = (a.copy() for a in
        (sample.centre, sample.orientation, sample.reference_normal, sample.barycentric))
    updated = replace(settings, size=0.4, colour=(0, 0, 1), opacity=0.2)
    second = updated.gaussian(plane(2, 2))
    assert sample.su == 0.1 and second.su == 0.4
    assert sample.colour == settings.colour and sample.peak_opacity == settings.opacity
    for mode in (AlignmentMode.SURFACE_ALIGNED, AlignmentMode.FIXED_ORIENTATION,
                 AlignmentMode.SURFACE_ALIGNED):
        expected = frame if mode == AlignmentMode.SURFACE_ALIGNED else np.eye(3)
        assert_allclose(sample.effective_orientation(mode), expected)
        assert_allclose(sample.effective_covariance(mode), expected @ np.diag(
            [sample.su**2, sample.sv**2, sample.epsilon**2]) @ expected.T)
        for actual, original in zip((sample.centre, sample.orientation,
                                    sample.reference_normal, sample.barycentric),
                                   (centre, frame, normal, weights)):
            assert_allclose(actual, original)
