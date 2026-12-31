"""Quick start: the site-removal criterion against ground truth, on synthetic signals.

Thirty synthetic "subjects" (an alpha rhythm and 1/f noise, each with an amplitude of its own) are passed through the
array simulator into an identity site and three corrupted sites. Band-power features are then left as they are,
z-scored per site, corrected with ComBat, or replaced by the Destroyer null (the grand mean plus 1% noise).
Each treatment is scored twice: by how well the site can still be decoded from the features, and against the truth.

    python examples/quickstart.py

Needs numpy, scipy, pandas and scikit-learn only. About ten seconds.
"""
import numpy as np

from eegharmbench import harmonizers, metrics
from eegharmbench.simulator import arrays as sim

FS, N_SUBJECTS, N_CHANNELS, SECONDS = 250, 30, 8, 60
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}


def band_power(x, fs=FS):
    """log10 power per channel and band: one row of features for one recording."""
    f = np.fft.rfftfreq(x.shape[1], 1 / fs)
    p = np.abs(np.fft.rfft(x, axis=1)) ** 2
    return np.concatenate([np.log10(p[:, (f >= lo) & (f < hi)].mean(1)) for lo, hi in BANDS.values()])


def synthetic_cohort(rng):
    """One clean recording per subject, in volts: an alpha rhythm with a posterior weighting, on 1/f noise."""
    t = np.arange(FS * SECONDS) / FS
    weight = np.linspace(0.4, 1.6, N_CHANNELS)[:, None]
    cohort = []
    for _ in range(N_SUBJECTS):
        alpha = 2e-6 * rng.lognormal(0, 0.5) * weight * np.sin(2 * np.pi * rng.uniform(9, 11) * t + rng.uniform(0, 2 * np.pi, (N_CHANNELS, 1)))
        noise = 2e-6 * rng.lognormal(0, 0.3, (N_CHANNELS, 1)) * np.stack([sim._pink(len(t), rng) for _ in range(N_CHANNELS)])
        cohort.append(alpha + noise)
    return cohort


def main():
    rng = np.random.default_rng(0)
    sites = sim.make_sites(4, seed=0)                       # site 0 is the identity
    cohort = synthetic_cohort(rng)
    rows, site, subject = [], [], []
    for i, x in enumerate(cohort):
        for s in sites:
            y = sim.corrupt(x, FS, s, np.random.default_rng(1000 + 10 * i + s["site"]))
            rows.append(band_power(y[:, : FS * 30])); site.append(s["site"]); subject.append(i)
    X, site, subject = np.array(rows), np.array(site), np.array(subject)
    truth = np.array([X[(subject == i) & (site == 0)][0] for i in subject])   # each row's value at the identity site

    treatments = {
        "none": X,
        "site z-score": harmonizers.h_sz(X, site),
        "ComBat": harmonizers.combat(X, site),
        "Destroyer": metrics.destroyer(X, np.random.default_rng(1)),
    }
    print(f"{N_SUBJECTS} subjects x {len(sites)} sites, {X.shape[1]} features; chance for decoding the site: {1 / len(sites):.2f}\n")
    print(f"{'treatment':14s} {'site decoding':>14s} {'error vs truth':>15s} {'structure kept':>15s}")
    for name, H in treatments.items():
        m = metrics.single_cohort(H, truth, site, subject)
        print(f"{name:14s} {m['site_acc']:14.2f} {m['resid_discrep']:15.2f} {m['structure_r']:15.2f}")
    print("\nsite decoding: accuracy of a classifier that predicts the site (lower is read as 'better harmonized');")
    print("error vs truth: root-mean-square error against the identity site, in SDs of the truth, site means removed;")
    print("structure kept: rank correlation with the truth across recordings, averaged over features.")
    print("By site decoding the Destroyer looks like a finished harmonization (accuracy at chance); against the truth it has")
    print("kept nothing. Accuracies below chance arise when a correction is fitted to the same rows that are then decoded.")


if __name__ == "__main__":
    main()
