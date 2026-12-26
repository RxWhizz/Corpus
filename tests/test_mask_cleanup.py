"""Clean-up of model masks: keep the particle, drop what is not the particle."""

import cv2
import numpy as np
import pytest

from corpus.segmentation import clean_instance_mask, fill_holes, largest_component


def disc(center, radius, shape=(200, 200)):
    canvas = np.zeros(shape, np.uint8)
    cv2.circle(canvas, center, radius, 1, cv2.FILLED)
    return canvas.astype(bool)


def test_loose_fragments_are_removed():
    particle = disc((70, 70), 40)
    mask = particle | disc((170, 170), 8)
    assert np.array_equal(largest_component(mask), particle)


def test_holes_are_filled():
    particle = disc((100, 100), 40)
    assert np.array_equal(fill_holes(particle & ~disc((100, 100), 10)), particle)


def test_thin_bridge_and_its_fragment_are_cut():
    particle = disc((60, 100), 40)
    mask = particle | disc((165, 100), 12)
    mask[99:102, 95:160] = True
    cleaned = clean_instance_mask(mask)
    assert not cleaned[:, 110:].any()
    assert cleaned.sum() == pytest.approx(particle.sum(), rel=0.02)


def test_clean_particle_keeps_its_diameter():
    particle = disc((100, 100), 50)
    assert clean_instance_mask(particle).sum() == pytest.approx(particle.sum(), rel=0.01)


@pytest.mark.parametrize("center", [(100, 0), (100, 199), (0, 100), (199, 100)])
def test_particle_cut_by_the_border_is_not_eroded_there(center):
    particle = disc(center, 50)
    cleaned = clean_instance_mask(particle)
    assert cleaned.sum() == pytest.approx(particle.sum(), rel=0.01)
    assert cleaned.shape == particle.shape


def test_thin_rod_survives():
    rod = np.zeros((200, 200), bool)
    rod[96:104, 40:160] = True
    assert clean_instance_mask(rod).sum() == pytest.approx(rod.sum(), rel=0.05)


def test_opening_that_would_erase_the_particle_is_discarded():
    line = np.zeros((100, 200), bool)
    line[50, 10:190] = True
    assert np.array_equal(clean_instance_mask(line, 0.9), line)


def test_empty_mask_stays_empty():
    assert not clean_instance_mask(np.zeros((20, 20))).any()


def test_invalid_input_is_rejected():
    with pytest.raises(ValueError):
        clean_instance_mask(np.zeros((4, 4, 3)))
    with pytest.raises(ValueError):
        clean_instance_mask(np.zeros((4, 4)), 1.0)
