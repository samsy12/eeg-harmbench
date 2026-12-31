"""The measure of site dependence: the sixteen known-answer tests written with it, and two of its own."""
import pathlib
import subprocess
import sys

import numpy as np

from eegharmbench import site_dependence as sd

HERE = pathlib.Path(__file__).resolve().parent


def test_known_answers():
    r = subprocess.run([sys.executable, str(HERE / "known_answers_site_dependence.py"), str(HERE.parent / "eegharmbench" / "site_dependence.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    assert "0 of the tests failed" in r.stdout and "FAIL" not in r.stdout


def test_a_built_in_pull_is_measured_and_none_is_not():
    rng = np.random.default_rng(0); G = 12; n_s = rng.integers(30, 80, G); sidx = np.repeat(np.arange(G), n_s); n = len(sidx)
    mu = rng.uniform(10, 40, G); age = mu[sidx] + 4 * rng.standard_normal(n)
    C = sd.rcs(age, np.percentile(age, [5, 27.5, 50, 72.5, 95]))
    base = 5 + 0.7 * age + rng.standard_normal(n)
    assert abs(sd.pull_slope(base + 0.3 * mu[sidx], age, C, sidx, G) - 0.3) < 0.05
    assert abs(sd.pull_slope(base, age, C, sidx, G)) < 0.05


def test_verdict_words():
    r = dict(theta=0.2, lo=0.1, hi=0.3, p_blocks=0.01, p_sites=0.01)
    assert sd.verdict(r).startswith("PULLED")
    assert sd.verdict(dict(r, lo=-0.1)).startswith("NOT FOUND")
    assert sd.verdict(dict(r, p_sites=0.4)).startswith("NOT ESTABLISHED")
    assert sd.verdict(dict(r, theta=-0.2, lo=-0.3, hi=-0.1)).startswith("PUSHED")
    assert sd.verdict(dict(r, lo=float("nan"))).startswith("NOT JUDGED")
