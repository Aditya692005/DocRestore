import numpy as np
import pytest

from docrestore import PATCH
from docrestore.baselines import BASELINES
from docrestore.inference import FunctionRestorer, Restorer, estimate_text_height, restore_page, to_gray


class Identity(Restorer):
    name = "identity"

    def predict(self, batch):
        assert batch.shape[1:] == (PATCH, PATCH, 1) and batch.dtype == np.float32
        return batch


@pytest.mark.parametrize("shape", [(100, 70), (128, 128), (300, 517), (1024, 768)])
def test_identity_model_reproduces_any_page_size(shape):
    page = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
    out = restore_page(Identity().predict, page)
    assert out.shape == page.shape
    assert np.abs(out.astype(int) - page).max() <= 1      # blending an identity map is exact up to rounding


def test_no_overlap_mode():
    page = np.random.default_rng(1).integers(0, 256, (256, 256), dtype=np.uint8)
    assert np.array_equal(restore_page(Identity().predict, page, stride=PATCH), page)


def test_restore_accepts_rgb_and_rescales():
    rgb = np.random.default_rng(2).integers(0, 256, (200, 300, 3), dtype=np.uint8)
    out = Identity().restore(rgb, max_side=150)
    assert out.shape == (200, 300)


def test_to_gray_variants():
    assert to_gray(np.zeros((5, 5, 3), np.uint8)).shape == (5, 5)
    assert to_gray(np.zeros((5, 5, 4), np.uint8)).shape == (5, 5)


def test_text_height_estimate():
    page = np.full((400, 400), 255, np.uint8)
    for y in range(20, 380, 30):
        for x in range(20, 380, 14):
            page[y:y + 12, x:x + 8] = 0                    # 12 px tall "letters"
    assert estimate_text_height(page) == pytest.approx(12, abs=1)
    assert estimate_text_height(np.full((100, 100), 255, np.uint8)) is None


@pytest.mark.parametrize("name", list(BASELINES))
def test_baselines_keep_shape(name):
    page = np.random.default_rng(3).integers(0, 256, (120, 90), dtype=np.uint8)
    out = FunctionRestorer(BASELINES[name], name).restore(page)
    assert out.shape == page.shape and out.dtype == np.uint8
