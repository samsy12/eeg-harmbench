"""The site-removal criterion, overlap and between-site share."""
import numpy as np
import pytest

from eegharmbench import selection as sel


def test_site_acc_is_high_with_a_site_effect_and_near_chance_without():
    rng = np.random.default_rng(0); n = 60; site = np.repeat(np.arange(3), n); subject = np.arange(3 * n)
    noise = rng.standard_normal((3 * n, 8))
    assert sel.site_acc(noise + 3 * np.eye(3, 8)[site], site, subject) > 0.95
    assert sel.site_acc(noise, site, subject) == pytest.approx(1 / 3, abs=0.12)


def test_folds_keep_the_recordings_of_a_subject_together():
    """Two rows per subject that are identical up to noise: decoding the subject's site must not profit from the twin."""
    rng = np.random.default_rng(1); n = 90; subject = np.repeat(np.arange(n), 2); site = np.repeat(rng.integers(0, 3, n), 2)
    X = np.repeat(rng.standard_normal((n, 6)), 2, axis=0) + 0.01 * rng.standard_normal((2 * n, 6))
    assert sel.site_acc(X, site, subject) < 0.5


def test_overlap_known_answers():
    site = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    assert sel.overlap_of(np.array([1., 2, 3, 4, 5, 6, 7, 8]), site) == 0.0            # disjoint ranges
    assert sel.overlap_of(np.array([1., 2, 3, 8, 1, 4, 5, 8]), site) == 1.0            # the same range
    assert sel.overlap_of(np.array([1., 2, 3, 4, 3, 4, 5, 6]), site) == 0.5            # common range [3, 4]: four of eight


def test_between_site_share_known_answers():
    site = np.array([0, 0, 1, 1])
    assert sel.share_of(np.array([1., 1, 3, 3]), site) == pytest.approx(1.0)
    assert sel.share_of(np.array([1., 3, 1, 3]), site) == pytest.approx(0.0)
    assert sel.share_of(np.array([0., 2, 2, 4]), site) == pytest.approx(0.5)           # within 4, total 8
