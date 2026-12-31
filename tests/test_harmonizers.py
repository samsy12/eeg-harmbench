"""The harmonization methods on synthetic data with known site effects."""
import numpy as np
import pytest

from eegharmbench import harmonizers as h


def data(seed=0, n_per_site=80, n_sites=3, p=12, shift=2.0, scale=(1.0, 1.6, 0.7)):
    """Features = biology + an additive and multiplicative effect of the site; sites balanced in biology."""
    rng = np.random.default_rng(seed); n = n_per_site * n_sites
    site = np.repeat(np.arange(n_sites), n_per_site); age = rng.uniform(20, 70, n)
    load = rng.standard_normal(p); B = np.outer((age - 45) / 15, load) + rng.standard_normal((n, p))
    add = shift * rng.standard_normal((n_sites, p)); mul = np.array(scale)[:, None] * np.ones((n_sites, p))
    X = B * mul[site] + add[site]
    return X, B, site, age


def site_means_spread(X, site):
    return float(np.mean([np.var([X[site == s, j].mean() for s in np.unique(site)]) for j in range(X.shape[1])]))


def test_site_zscore_gives_every_site_the_pooled_mean_and_sd():
    X, _, site, _ = data(); H = h.h_sz(X, site)
    for s in np.unique(site):
        assert np.allclose(H[site == s].mean(0), X.mean(0), atol=1e-6)
        assert np.allclose(H[site == s].std(0), X.std(0), rtol=1e-6)
    assert h.site_zscore is h.h_sz


def test_pc_removal_removes_k_directions():
    X, _, _, _ = data(); H = h.h_pc(X, k=3)
    Z = (H - H.mean(0)) / X.std(0)
    assert np.linalg.matrix_rank(Z, tol=1e-8) == X.shape[1] - 3
    assert h.remove_pcs is h.h_pc


@pytest.mark.parametrize("method", ["combat", "fit_apply"])
def test_combat_removes_site_location_and_scale(method):
    X, B, site, _ = data(); E0 = np.zeros((len(X), 0))
    H = h.combat(X, site) if method == "combat" else h.combat_apply(h.combat_fit(X, site, E0), X, site, E0)
    assert site_means_spread(H, site) < 0.01 * site_means_spread(X, site)
    sds = np.array([H[site == s].std(0) for s in np.unique(site)])
    assert (sds.max(0) / sds.min(0)).mean() < 1.15 < (np.array([X[site == s].std(0) for s in np.unique(site)]).max(0) / np.array([X[site == s].std(0) for s in np.unique(site)]).min(0)).mean()
    r = np.mean([np.corrcoef(H[:, j], B[:, j])[0, 1] for j in range(X.shape[1])])
    assert r > 0.95                                                 # biology balanced over sites is kept


def test_combat_without_shrinkage_standardizes_each_site_exactly():
    X, _, site, _ = data(seed=1); E0 = np.zeros((len(X), 0))
    f = h.combat_fit(X, site, E0, eb=False); H = h.combat_apply(f, X, site, E0)
    for s in np.unique(site):
        Zs = (H[site == s] - f["grand"]) / np.sqrt(f["vp"])
        assert np.allclose(Zs.mean(0), 0, atol=1e-9) and np.allclose(Zs.var(0, ddof=1), 1, rtol=1e-9)


def test_mean_only_leaves_the_scale_alone():
    X, _, site, _ = data(seed=2); E0 = np.zeros((len(X), 0))
    H = h.combat_apply(h.combat_fit(X, site, E0, mean_only=True), X, site, E0)
    for s in np.unique(site):
        assert np.allclose(H[site == s].std(0), X[site == s].std(0), rtol=1e-9)


def test_fit_on_training_rows_applies_to_held_out_rows_and_refuses_an_unseen_site():
    X, _, site, _ = data(seed=3); E0 = np.zeros((len(X), 0)); tr = np.arange(len(X)) % 2 == 0
    f = h.combat_fit(X[tr], site[tr], E0[tr]); H = h.combat_apply(f, X[~tr], site[~tr], E0[~tr])
    assert site_means_spread(H, site[~tr]) < 0.15 * site_means_spread(X[~tr], site[~tr])
    with pytest.raises(ValueError):
        h.combat_apply(f, X[:5], np.full(5, 99), E0[:5])


def test_a_covariate_confounded_with_site_is_protected_only_when_it_is_given():
    """Sites differ in age; without the covariate ComBat removes the age effect that lies between sites."""
    rng = np.random.default_rng(4); n = 100; site = np.repeat(np.arange(3), n)
    age = np.concatenate([rng.uniform(20, 35, n), rng.uniform(35, 50, n), rng.uniform(50, 65, n)])
    X = np.outer((age - 42) / 12, np.ones(10)) + 0.5 * rng.standard_normal((3 * n, 10)) + rng.standard_normal((3, 10))[site]
    C = ((age - age.mean()) / age.std())[:, None]
    r_plain = np.mean([np.corrcoef(h.combat(X, site)[:, j], age)[0, 1] for j in range(10)])
    r_cov = np.mean([np.corrcoef(h.combat(X, site, C)[:, j], age)[0, 1] for j in range(10)])
    assert r_cov > 0.85 and r_plain < 0.5 and r_cov - r_plain > 0.4


def test_combat_gam_and_covbat_run_and_remove_site_means():
    X, _, site, age = data(seed=5); extra = np.zeros((len(X), 0))
    assert site_means_spread(h.combat_gam(X, site, age, extra), site) < 0.02 * site_means_spread(X, site)
    assert site_means_spread(h.covbat(X, site, extra), site) < 0.02 * site_means_spread(X, site)
    assert h.spl_fit(age)(age).shape == (len(age), 6)              # five knots, cubic, no constant column


def test_covbat_brings_the_sites_covariances_together():
    rng = np.random.default_rng(6); n = 300; p = 8; site = np.repeat(np.arange(2), n)
    A = rng.standard_normal((p, p)); X = np.vstack([rng.standard_normal((n, p)), rng.standard_normal((n, p)) @ (np.eye(p) + 0.6 * A)])
    E0 = np.zeros((2 * n, 0)); gap = lambda H: np.linalg.norm(np.cov(H[site == 0].T) - np.cov(H[site == 1].T))
    assert gap(h.covbat(X, site, E0)) < 0.8 * gap(h.combat_apply(h.combat_fit(X, site, E0), X, site, E0))


def test_nch_removes_what_measured_controls_carry():
    rng = np.random.default_rng(7); n = 150; site = np.repeat(np.arange(3), n); p = 10
    B = rng.standard_normal((3 * n, p)); W = rng.standard_normal((3 * n, 2)) + np.array([[0, 0], [1.5, -1], [3, 1]])[site]
    X = B + W @ rng.standard_normal((2, p))
    H = h.nch(X, site, W)
    assert np.mean([np.corrcoef(H[:, j], B[:, j])[0, 1] for j in range(p)]) > 0.99
    m = h.nch_fit(X, W, site, ridge=1e-6); H2 = h.nch_apply(X, W, m)
    assert np.mean([np.corrcoef(H2[:, j], B[:, j])[0, 1] for j in range(p)]) > 0.99
    assert site_means_spread(H, site) < 0.05 * site_means_spread(X, site)


def test_missing_control_values_take_the_mean_of_their_site():
    W = np.array([[1.0], [3.0], [np.nan], [10.0], [np.inf], [20.0]]); site = np.array([0, 0, 0, 1, 1, 1])
    out, n_bad = h.clean_controls(W, site)
    assert n_bad == 2 and out[2, 0] == 2.0 and out[4, 0] == 15.0
    out, _ = h.clean_controls(W, site, impute="all"); assert out[2, 0] == out[4, 0] == pytest.approx(8.5)
    out, _ = h.clean_controls(np.array([[0.0], [np.e], [np.e ** 2], [np.e ** 3]]), np.array([0, 0, 1, 1]), log=True, impute="clip")
    assert out[:, 0] == pytest.approx([1.0, 1.0, 2.0, 3.0])        # log of zero: censored at the lowest finite value


def test_neurocombat_wrapper_agrees_with_our_combat():
    pytest.importorskip("neuroCombat")
    X, _, site, _ = data(seed=8)
    assert np.abs(h.qc(X, site) - h.combat(X, site)).max() / X.std() < 5e-3
