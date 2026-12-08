import numpy as np
import pytest

from docrestore.data.degrade import DAMAGE_NAMES, GLOBAL_DAMAGES, MAX_GLOBAL, damage


@pytest.fixture
def pages():
    rng = np.random.default_rng(0)
    clean = np.full((256, 384), 255, np.uint8)
    for y in range(20, 240, 24):                       # fake text lines
        clean[y:y + 10, 20:360] = np.where(rng.random((10, 340)) < 0.5, 20, 255)
    return clean, clean[::-1].copy()


@pytest.mark.parametrize("name", DAMAGE_NAMES)
def test_each_damage_alone(pages, name):
    clean, other = pages
    out, applied = damage(clean, other, np.random.default_rng(1), only=[name])
    assert applied == [name]
    assert out.shape == clean.shape and out.dtype == np.uint8
    assert not np.array_equal(out, clean), f"{name} did not change the page"


def test_random_damage_respects_global_limit(pages):
    clean, other = pages
    rng = np.random.default_rng(2)
    for _ in range(50):
        _, applied = damage(clean, other, rng)
        assert sum(a in GLOBAL_DAMAGES for a in applied) <= MAX_GLOBAL


def test_damage_is_reproducible(pages):
    clean, other = pages
    a, na = damage(clean, other, np.random.default_rng(7))
    b, nb = damage(clean, other, np.random.default_rng(7))
    assert na == nb and np.array_equal(a, b)
