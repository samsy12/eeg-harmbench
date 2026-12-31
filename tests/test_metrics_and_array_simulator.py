"""The self-test that was run when the metric suites and the array simulator were first written (September 2026).

Its printed output was kept:
    none     : {'resid_discrep': 7.036, 'structure_r': 0.217, 'site_acc': 0.992, 'perm_acc': 0.25}
    destroyer: {'resid_discrep': 1.001, 'structure_r': 0.038, 'site_acc': 0.275, 'perm_acc': 0.217}
    traveling none/destroyer rank_r: 0.496 / 0.095
The quantities that do not depend on how a cross-validation splits its folds are compared with those numbers; the two
decoding accuracies are compared loosely, because fold assignment differs between versions of numpy and scikit-learn.
"""
import numpy as np
import pytest

from eegharmbench import metrics as met
from eegharmbench.simulator import arrays as core


@pytest.fixture(scope="module")
def selftest():
    rng = np.random.default_rng(0); fs = 250; nsub = 30; nch = 8
    sites = core.make_sites(4, 0, include_wearable_modes=True)
    feats = {s["site"]: [] for s in sites}
    for i in range(nsub):
        amp = 1e-6 * (2 + i * 0.15); t = np.arange(fs * 60) / fs
        X = amp * np.sin(2 * np.pi * 10 * t)[None, :] * np.ones((nch, 1))
        X = X + 2e-6 * np.stack([core._pink(len(t), rng) for _ in range(nch)])
        for s in sites:
            Xc = core.corrupt(X, fs, s, np.random.default_rng(100 + i * 10 + s["site"]))
            seg = Xc[:, :fs * 30]
            f = np.fft.rfftfreq(seg.shape[1], 1 / fs); P = np.abs(np.fft.rfft(seg, axis=1)) ** 2
            feats[s["site"]].append([np.log10(P[:, (f >= 8) & (f < 13)].mean()), np.log10(P[:, (f >= 1) & (f < 4)].mean()), np.log10(P[:, (f >= 20) & (f < 40)].mean())])
    truth = np.array(feats[0]); H = []; site_l = []; grp = []
    for s in sites:
        H.append(np.array(feats[s["site"]])); site_l += [s["site"]] * nsub; grp += list(range(nsub))
    H = np.vstack(H); site_l = np.array(site_l); grp = np.array(grp); T = np.vstack([truth] * len(sites))
    return dict(none=met.single_cohort(H, T, site_l, grp), dest=met.single_cohort(met.destroyer(H), T, site_l, grp),
                trav_none=met.traveling(H, grp, site_l), trav_dest=met.traveling(met.destroyer(H), grp, site_l))


def test_ground_truth_metrics_equal_the_kept_output(selftest):
    assert round(selftest["none"]["resid_discrep"], 3) == 7.036
    assert round(selftest["none"]["structure_r"], 3) == 0.217
    assert round(selftest["dest"]["resid_discrep"], 3) == 1.001
    assert round(selftest["dest"]["structure_r"], 3) == 0.038
    assert round(selftest["trav_none"]["rank_r"], 3) == 0.496
    assert round(selftest["trav_dest"]["rank_r"], 3) == 0.095


def test_site_decoding_is_near_the_kept_output(selftest):
    assert selftest["none"]["site_acc"] == pytest.approx(0.992, abs=0.03)
    assert selftest["dest"]["site_acc"] == pytest.approx(0.275, abs=0.10)
    assert selftest["none"]["perm_acc"] == pytest.approx(0.25, abs=0.10)


def test_the_destroyer_wins_site_removal_and_fails_against_truth(selftest):
    """The three assertions of the original self-test."""
    assert selftest["dest"]["site_acc"] <= selftest["none"]["site_acc"] + 0.05
    assert selftest["dest"]["structure_r"] < 0.2 < selftest["none"]["structure_r"]
    assert selftest["trav_dest"]["rank_r"] < 0.2 < selftest["trav_none"]["rank_r"]


def test_identity_site_changes_nothing():
    rng = np.random.default_rng(3); X = rng.standard_normal((4, 2000)) * 1e-6
    site0 = core.make_sites(3, 0)[0]
    assert site0["site"] == 0 and np.array_equal(core.corrupt(X, 250, site0, np.random.default_rng(0)), X)


def test_preserve_effect_is_the_paired_effect_size():
    a = np.array([3.0, 4.0, 6.0]); b = np.array([1.0, 1.0, 2.0]); d = a - b
    assert met.preserve_effect(None, None, a, b) == pytest.approx(d.mean() / d.std(), rel=1e-6)
