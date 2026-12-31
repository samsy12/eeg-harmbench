"""The simulator of the paper: site parameters, seeds and per-recording jitter. Functions that need mne are tested
where mne and fooof are installed and skipped elsewhere."""
import zlib

import numpy as np
import pytest

from eegharmbench.simulator import v1, v3

# The site parameters of seed 0 as the first run printed them (27 August 2026), to the printed precision.
KEPT = {1: ("linked_T", 0.921, 0.5, 45.0, 200, 0.23, 1.22, 60.0, 1.82, 0.15, 480),
        2: ("Cz", 1.221, 0.5, 45.0, 500, 0.20, 1.29, 60.0, 2.19, 0.04, 120),
        3: ("average", 1.044, 1.0, 35.0, 250, 0.96, 0.04, 50.0, 2.01, 0.13, 120),
        4: ("average", 0.973, 0.5, 45.0, 500, 1.97, 1.03, 60.0, 2.07, 0.08, 240)}
KEYS = ("ref", "gain", "hp", "lp", "fs", "noise_uv", "pink_uv", "line_hz", "line_uv", "bad_rate", "length_s")


def test_site_parameters_of_seed_0_equal_the_kept_output():
    sites = v1.make_sites(5, 0)
    assert sites[0] == dict(site=0, ref="average", gain=1.0, hp=None, lp=None, fs=250, noise_uv=0.0, pink_uv=0.0, line_hz=None, line_uv=0.0, bad_rate=0.0, length_s=None)
    for s in sites[1:]:
        got = tuple(s[k] for k in KEYS); want = KEPT[s["site"]]
        assert got[0] == want[0]
        assert got[1:] == pytest.approx(want[1:], abs=5e-4)


def test_recording_lengths_are_those_the_paper_states():
    assert [s["length_s"] for s in v1.make_sites(5, 0)[1:]] == [480, 120, 120, 240]


def test_pink_noise_has_unit_sd_and_a_falling_spectrum():
    x = v1.pink(2 ** 14, np.random.default_rng(0)); p = np.abs(np.fft.rfft(x)) ** 2
    assert x.std() == pytest.approx(1.0) and p[1:50].mean() > 20 * p[2000:4000].mean()


def test_seed_of_a_recording_is_the_crc32_of_its_identifiers():
    assert v3.dseed("v3", "sub-010002_EC", 1) == zlib.crc32(b"v3|sub-010002_EC|1") & 0xFFFFFFFF
    assert v3.dseed("v3", "sub-010002_EC", 1) != v3.dseed("v3", "sub-010002_EC", 2)


def test_jitter_of_version_3():
    sites = v1.make_sites(5, 0)
    q0 = v3.jitter(sites[0], np.random.default_rng(1))
    assert "nbad" not in q0 and q0["gain"] != 1.0 and q0["noise_uv"] == 0.0        # at site 0 only the gain varies
    q = v3.jitter(sites[1], np.random.default_rng(1))
    assert 0 <= q["nbad"] <= 6 and q["hp"] == sites[1]["hp"] and q["fs"] == sites[1]["fs"]      # hardware stays that of the site
    assert q["noise_uv"] != sites[1]["noise_uv"] and q["line_uv"] != sites[1]["line_uv"]
    g = np.log([v3.jitter(sites[1], np.random.default_rng(k))["gain"] / sites[1]["gain"] for k in range(4000)])
    assert g.std() == pytest.approx(v3.JIT["gain"], rel=0.1) and abs(g.mean()) < 0.01


def test_channels_and_bands():
    assert len(v1.CH19) == 19 and v1.CH19 == v3.CH19 and v1.BANDS == v3.BD and list(v1.BANDS) == ["delta", "theta", "alpha", "beta", "gamma"]


def _raw(seconds=40, fs=250, seed=0):
    mne = pytest.importorskip("mne")
    rng = np.random.default_rng(seed); t = np.arange(int(seconds * fs)) / fs
    X = 4e-6 * np.sin(2 * np.pi * 10 * t)[None, :] * np.linspace(0.5, 1.5, 19)[:, None] + 3e-6 * np.stack([v1.pink(len(t), rng) for _ in range(19)])
    raw = mne.io.RawArray(X, mne.create_info(v1.CH19, fs, "eeg"), verbose=False); raw.set_montage("standard_1005", on_missing="ignore")
    return raw


def test_identity_site_leaves_a_recording_unchanged():
    raw = _raw(); out = v1.corrupt(raw, v1.make_sites(5, 0)[0], np.random.default_rng(0))
    assert np.allclose(out.get_data(), raw.get_data(), rtol=0, atol=1e-18)


def test_corrupted_site_shortens_and_changes_the_recording():
    raw = _raw(seconds=200); s2 = v1.make_sites(5, 0)[2]
    out = v1.corrupt(raw, s2, np.random.default_rng(0))
    assert out.times[-1] == pytest.approx(s2["length_s"], abs=0.01) and out.info["sfreq"] == raw.info["sfreq"]
    assert not np.allclose(out.get_data(), raw.get_data()[:, : out.n_times])


def test_features_find_the_alpha_peak():
    pytest.importorskip("fooof")
    d = v1.features(_raw(seconds=60))
    assert d["logbp"].shape == (19, 5) and d["ap_exp"].shape == (19,) and d["cov"].shape == (19, 19)
    assert d["iaf"] == pytest.approx(10.0, abs=0.5) and d["n_epochs"] > 20
    assert (d["logbp"][:, 2] > d["logbp"][:, 3]).all()          # more power in the alpha band than in beta


def test_controls_of_version_3_see_the_line_noise():
    pytest.importorskip("fooof")
    raw = _raw(seconds=60, fs=250); s1 = dict(v1.make_sites(5, 0)[1]); s1["length_s"] = None; s1["bad_rate"] = 0.0
    c = v3.controls(v3.corrupt(raw, s1, np.random.default_rng(0)))       # site 1: line noise at 60 Hz
    c0 = v3.controls(raw)
    assert c["nc_line60"] > c0["nc_line60"] + 0.5 and set(c) >= {"nc_line50", "nc_line60", "nc_hf_floor"}
