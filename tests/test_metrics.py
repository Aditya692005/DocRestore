import numpy as np

from docrestore import metrics


def test_psnr_identical_images_is_capped_not_infinite():
    img = np.full((32, 32), 200, np.uint8)
    assert metrics.psnr(img, img) == metrics.PSNR_CAP


def test_dataset_psnr_finite_even_with_identical_patches():
    # the original notebook reported 'inf' because one patch was unchanged
    refs = np.random.default_rng(0).random((10, 8, 8)).astype(np.float32)
    preds = refs.copy()
    preds[1:] += 0.05
    assert np.isfinite(metrics.dataset_psnr(preds, refs))


def test_psnr_known_value():
    a = np.zeros((10, 10), np.uint8)
    b = np.full((10, 10), 255, np.uint8)
    assert abs(metrics.psnr(a, b)) < 1e-9          # MSE = 255^2 -> 0 dB


def test_char_and_word_accuracy():
    assert metrics.char_accuracy("hello  world\n", "hello world") == 1.0
    assert metrics.char_accuracy("", "abc") == 0.0
    assert metrics.word_accuracy("the cat sat", "the cat sat on") == 0.75


def test_binarization_scores_perfect_and_inverted():
    gt = np.full((64, 64), 255, np.uint8)
    gt[20:40, 10:50] = 0
    s = metrics.binarization_scores(gt, gt)
    assert s["fm"] == 100 and s["pfm"] == 100 and s["drd"] == 0 and s["psnr"] == metrics.PSNR_CAP
    bad = metrics.binarization_scores(255 - gt, gt)
    assert bad["fm"] == 0 and bad["drd"] > 0


def test_drd_weights_normalised():
    w = metrics._drd_weights(5)
    assert abs(w.sum() - 1) < 1e-9 and w[2, 2] == 0
