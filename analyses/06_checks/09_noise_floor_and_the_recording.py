"""Does anything of a recording reach the simulated noise floor?

Corrupts a synthetic recording and three variants of it with the simulator's own lines and the same seed, so
that any difference in the 60 to 90 Hz control comes from the recording itself.

In the paper: Supplementary Note 22.
Origin: Not a notebook cell: written and first run outside the notebook on 22 Dec 2026. Where it read lines of
    earlier cells from the notebook file or files of the project folder, here it reads the same lines from the
    scripts of this repository and the same files from results/; its paths are those of this repository.
    Nothing else differs (docs/provenance.md).
Run from the root of the repository:  python analyses/06_checks/09_noise_floor_and_the_recording.py .   (about a minute, CPU; needs mne and fooof).

Notes written with the script when it first ran (the paths in them are those of the folder in which it ran):

    Does anything of a recording reach the simulated noise floor? The simulator's own lines (Cell 47, as gen104.py pastes them into
    Cell 104) corrupt a made-up recording and three variants of it WITH THE SAME SEED, so that the added noise is identical and any
    difference in the 60 to 90 Hz control comes from the recording itself. Run on 22 Dec 2026 in the analysis tool; the output is in
    floor_independent_of_recording_output.txt. CPU only, about a minute.
      The made-up recording: 19 channels, 250 Hz, 480 s; a 1/f background of 8 uV; an alpha rhythm; low-passed at 45 Hz (fourth-order
      Butterworth, both directions); and a residue above the low-pass, set so that the 60 to 90 Hz control of the CLEAN recording is
      about -3.3, the value of the base cohort's clean recordings (Methods).
      Variants: the alpha rhythm 2.2 times as large (as with eyes closed); the residue with twice the power; with half the power.
"""
import sys, zlib, warnings
import numpy as np, mne
from fooof import FOOOFGroup, FOOOF
from scipy.signal import butter, sosfiltfilt, welch
warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")
import ast
from pathlib import Path
R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")      # the root of the repository
def lines_of(script, first, last, extra):
    """Lines of an earlier analysis, read from its script in this repository: from the line that starts with `first` to the line that starts with `last`, and `extra` lines more."""
    L = (R / "analyses" / script).read_text(encoding="utf-8").split("\n"); i = [k for k, l in enumerate(L) if l.startswith(first)]; j = [k for k, l in enumerate(L) if l.startswith(last)]
    assert len(i) == 1 and len(j) == 1, (script, i, j); return "\n".join(L[i[0]:j[0] + 1 + extra])
_jit = [l for l in (R / "analyses" / "00_data" / "07_simulator_v3.py").read_text(encoding="utf-8").split("\n") if l.startswith("JIT={")]; assert len(_jit) == 1
JIT = ast.literal_eval(_jit[0].split("#")[0].split("=", 1)[1].strip())                      # the jitter setting of the version-3 simulator
exec(lines_of("00_data/07_simulator_v3.py", 'CH19=["Fp1"', "    return dict(logbp=logbp,iaf=", 1)); ns = {"np": np}; exec(lines_of("00_data/04_simulator_v1_full_cohort.py", "def make_sites(n,seed):", "    return S", 0), ns); SITES = {s["site"]: s for s in ns["make_sites"](5, 0)}
fs = 250; n = fs * 480; r0 = np.random.default_rng(7); f = np.fft.rfftfreq(n, 1 / fs); f[0] = f[1]
BG = np.stack([np.fft.irfft((r0.standard_normal(f.size) + 1j * r0.standard_normal(f.size)) / f ** 0.65, n) for _ in CH19]); BG = BG / BG.std() * 8.0      # uV
W = np.array([1.5 if c in ("O1", "O2", "P3", "P4", "Pz") else 0.5 for c in CH19])[:, None]; AL = W * np.sin(2 * np.pi * 10 * np.arange(n) / fs + r0.uniform(0, 2 * np.pi, (19, 1)))
RES = r0.standard_normal((19, n))                                                    # the residue above the low-pass, unit SD
LP = butter(4, 45, "lp", fs=fs, output="sos")
def recording(alpha_uv, residue_sd):
    X = sosfiltfilt(LP, BG + alpha_uv * AL, axis=1) + residue_sd * RES
    raw = mne.io.RawArray(1e-6 * X, mne.create_info(CH19, fs, "eeg"), verbose=False); raw.set_montage("standard_1005", on_missing="ignore"); return raw
sd0 = 0.25; V = {"as it is": recording(2.0, sd0), "alpha rhythm x 2.2": recording(4.4, sd0), "residue: power x 2": recording(2.0, sd0 * 2 ** 0.5), "residue: power x 0.5": recording(2.0, sd0 / 2 ** 0.5)}
clean = {k: controls(v)["nc_hf_floor"] for k, v in V.items()}; print("the 60 to 90 Hz control of the CLEAN recordings:", {k: round(v, 3) for k, v in clean.items()})
print("after the simulator (the paper's setting), same seed for the four variants; difference from 'as it is' in log10 units:")
worst = {k: 0.0 for k in V if k != "as it is"}
for site in (1, 2, 4):
    for k in range(6):
        fl = {}
        for name, raw in V.items():
            rng = np.random.default_rng(dseed("v3", f"sub-{k}_EC", site)); q = jitter(SITES[site], rng); fl[name] = controls(corrupt(raw, q, rng))["nc_hf_floor"]
        d = {name: fl[name] - fl["as it is"] for name in worst}
        for name in worst: worst[name] = max(worst[name], abs(d[name]))
        print(f"   site {site}, draw {k}: floor {fl['as it is']:+.3f}; " + "; ".join(f"{name} {v:+.5f}" for name, v in d.items()))
print("largest difference over the 18 draws:", {k: float(f"{v:.5f}") for k, v in worst.items()})
print("as a correlation with a two-valued variable at a within-site SD of 0.33 (difference / (2 x SD)):", {k: float(f"{v / 0.66:.4f}") for k, v in worst.items()})
