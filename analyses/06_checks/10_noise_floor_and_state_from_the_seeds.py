"""The relation of the simulated noise floor to the state, from the seeds alone.

Draws the simulator's noise levels for synthetic names and for the cohort's own recording names on one
synthetic recording, and compares the resulting correlation of the noise floor with the state, and its support
ratio, with those of the saved table.

In the paper: Supplementary Note 22.
Origin: Not a notebook cell: written and first run outside the notebook on 22 Dec 2026. Where it read lines of
    earlier cells from the notebook file or files of the project folder, here it reads the same lines from the
    scripts of this repository and the same files from results/; its paths are those of this repository.
    Nothing else differs (docs/provenance.md).
Run from the root of the repository:  python analyses/06_checks/10_noise_floor_and_state_from_the_seeds.py .   (about ten minutes, CPU; needs mne and fooof).

Notes written with the script when it first ran (the paths in them are those of the folder in which it ran):

    Where does the noise floor's correlation with the state (eyes closed or open) come from? Run on 22 Dec 2026 in the analysis tool; the
    output is in state_part_from_the_seeds_output.txt. CPU only, about ten minutes.

    The simulator draws the noise of a recording at a site from a seed that is a checksum of the recording's name and the site, and the name
    holds the state (..._EC, ..._EO). The simulated 60 to 90 Hz control does not depend on what the recording contains
    (floor_independent_of_recording.py). So its relation to the state on a given set of recordings is a property of the numbers that the
    seeds of those names give, and it can be computed here WITHOUT THE COHORT'S DATA:

    A. Is the seeding itself related to the state? 20,000 made-up names, both states, sites 1, 2 and 4: the drawn white and 1/f noise
       levels (the simulator's own jitter function), mean difference between the states with its standard error.
    B. The cohort's own names. Cell 98's output of 27 Nov lists the 202 participants who have both states (404 recordings; the cohort has
       one more participant, with one state). For every one of them and every site, the simulator's own lines corrupt ONE made-up recording
       with that name's seed (the paper's setting), and the 60 to 90 Hz control is computed. The four recordings at 100 Hz, whose control
       has no value in the paper's table, are left out. The correlation of that control with the state is then compared with the paper's
       table: inside sites 1, 2 and 4 the saved table gives |rho| = 0.024, 0.061, 0.059 (cell102_R6_gate_by_site.csv), and 0.047 over the
       three sites after the site means are removed (Cell 104's output). If the numbers agree, the correlation with the state is in the
       draws and nothing of the recordings is needed to explain it.
    C. How unusual is it: the states exchanged inside each participant at a site (20,000 exchanges), which is the null that the name's
       state means nothing to the seed.
"""
import sys, re, time, warnings
import numpy as np, mne, zlib
from fooof import FOOOFGroup, FOOOF
from scipy.signal import butter, sosfiltfilt, welch
from scipy.stats import spearmanr, rankdata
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
t0 = time.time(); out = []
def say(*a):
    s = " ".join(str(x) for x in a); out.append(s); print(s, flush=True)

# ---------------------------------------------------------------- A  the seeding and the state, made-up names
say("A. THE SEEDING AND THE STATE: 20,000 made-up names (sub-900000 ...), both states, the simulator's own draw of the noise levels")
for site in (1, 2, 4):
    d = {"noise_uv": [], "pink_uv": []}
    for i in range(20000):
        q = {st: jitter(SITES[site], np.random.default_rng(dseed("v3", f"sub-9{i:05d}_{st}", site))) for st in ("EC", "EO")}
        for k in d: d[k].append(np.log(q["EC"][k]) - np.log(q["EO"][k]))
    say(f"   site {site}: " + "; ".join(f"log {k}, eyes closed minus open: mean {np.mean(v):+.4f} (standard error {np.std(v, ddof=1) / np.sqrt(len(v)):.4f}; SD of one level {np.std(v, ddof=1) / np.sqrt(2):.3f})" for k, v in d.items()))

# ---------------------------------------------------------------- B  the cohort's names, one made-up recording
txt = (R / "results" / "gate_in_small_samples" / "lemon_recordings_listed_by_an_earlier_run.txt").read_text(encoding="utf-8")      # the 404 recordings that script 00_data/14 listed, one per line
recs = sorted(set(re.findall(r"^\s+(sub-01\d{4}) (EC|EO):", txt, flags=re.M)))
subs = sorted({a for a, b in recs}); assert len(recs) == 404 and len(subs) == 202 and all((s, st) in set(recs) for s in subs for st in ("EC", "EO"))
at100 = {"sub-010276", "sub-010277"}; subs = [s for s in subs if s not in at100]
say(f"\nB. THE COHORT'S NAMES: {len(recs)} recordings of 202 participants in Cell 98's list; without the two participants at 100 Hz: {len(subs)} participants, {2 * len(subs)} recordings per site")
fs = 250; n = fs * 480; r0 = np.random.default_rng(7); f = np.fft.rfftfreq(n, 1 / fs); f[0] = f[1]
BG = np.stack([np.fft.irfft((r0.standard_normal(f.size) + 1j * r0.standard_normal(f.size)) / f ** 0.65, n) for _ in CH19]); BG = BG / BG.std() * 8.0
W = np.array([1.5 if c in ("O1", "O2", "P3", "P4", "Pz") else 0.5 for c in CH19])[:, None]; AL = W * np.sin(2 * np.pi * 10 * np.arange(n) / fs + r0.uniform(0, 2 * np.pi, (19, 1)))
X0 = sosfiltfilt(butter(4, 45, "lp", fs=fs, output="sos"), BG + 2.0 * AL, axis=1) + 0.25 * r0.standard_normal((19, n))
RAW = mne.io.RawArray(1e-6 * X0, mne.create_info(CH19, fs, "eeg"), verbose=False); RAW.set_montage("standard_1005", on_missing="ignore")
say(f"   the made-up recording (the same for every name): 19 channels, 250 Hz, 480 s; its clean 60 to 90 Hz control {controls(RAW)['nc_hf_floor']:.3f}")
def hf_floor(raw):                                             # the line of the simulator's controls() that gives nc_hf_floor, alone (no fit)
    X = raw.get_data(units="uV"); fs_ = raw.info["sfreq"]; Xa = X - X.mean(0, keepdims=True)
    ff, P = welch(Xa, fs_, nperseg=int(4 * fs_), axis=1); lg = np.log10(P.mean(0) + 1e-30); return float(lg[(ff >= 60) & (ff < min(90, ff.max() - 1))].mean())
chk = corrupt(RAW, jitter(SITES[1], np.random.default_rng(1)), np.random.default_rng(2)); assert abs(hf_floor(chk) - controls(chk)["nc_hf_floor"]) < 1e-12
FL = {}; ZW = {}; ZP = {}; NB = {}
for site in (1, 2, 4):
    for k, s in enumerate(subs):
        for st in ("EC", "EO"):
            rng = np.random.default_rng(dseed("v3", f"{s}_{st}", site)); q = jitter(SITES[site], rng)
            ZW[site, s, st] = np.log(q["noise_uv"] / SITES[site]["noise_uv"]); ZP[site, s, st] = np.log(q["pink_uv"] / SITES[site]["pink_uv"]); NB[site, s, st] = q["nbad"]
            FL[site, s, st] = hf_floor(corrupt(RAW, q, rng))
    say(f"   site {site}: {2 * len(subs)} simulations done [{time.time() - t0:.0f} s]; floor mean {np.mean([v for (a, b, c), v in FL.items() if a == site]):.3f}, SD {np.std([v for (a, b, c), v in FL.items() if a == site], ddof=1):.3f}")
def col(D, site): return np.array([[D[site, s, "EC"], D[site, s, "EO"]] for s in subs])        # participants x (closed, open)
STATE = np.tile([1.0, 0.0], (len(subs), 1))
def rho_site(D, site, state=None):
    v = col(D, site); st = STATE if state is None else state; return spearmanr(v.ravel(), st.ravel())[0]
def rho_pooled(D, state=None):
    v = np.concatenate([(col(D, s) - col(D, s).mean()).ravel() for s in (1, 2, 4)]); st = np.concatenate([(STATE if state is None else state[s]).ravel() for s in (1, 2, 4)]); return spearmanr(v, st)[0]
saved = {1: 0.024330, 2: 0.061458, 4: 0.058797}
say("   correlation (Spearman) with the state, eyes closed = 1; the saved table gives the absolute values:")
for site in (1, 2, 4):
    say(f"      site {site}: simulated floor of the made-up recording {rho_site(FL, site):+.3f} (the paper's table: |{saved[site]:.3f}|); drawn white noise {rho_site(ZW, site):+.3f}; drawn 1/f noise {rho_site(ZP, site):+.3f}; number of interpolated channels {rho_site(NB, site):+.3f}")
say(f"      sites 1, 2 and 4 after the site means are removed: simulated floor {rho_pooled(FL):+.3f} (the paper's table, 1,215 rows: 0.047); drawn white noise {rho_pooled(ZW):+.3f}; drawn 1/f noise {rho_pooled(ZP):+.3f}")

# ---------------------------------------------------------------- C  the states exchanged inside each participant at a site
say("\nC. THE STATES EXCHANGED inside each participant at a site (20,000 exchanges; the null that the state in the name means nothing to the seed)")
r1 = np.random.default_rng(20261222); obs = rho_pooled(FL); obs_s = {s: rho_site(FL, s) for s in (1, 2, 4)}; ex = []; exs = {s: [] for s in (1, 2, 4)}
for _ in range(20000):
    stt = {}
    for s in (1, 2, 4):
        flip = r1.random(len(subs)) < 0.5; a = STATE.copy(); a[flip] = a[flip][:, ::-1]; stt[s] = a; exs[s].append(spearmanr(col(FL, s).ravel(), a.ravel())[0])
    ex.append(rho_pooled(FL, stt))
ex = np.array(ex)
say(f"   sites 1, 2 and 4 together: observed {obs:+.3f}; SD under exchange {ex.std():.3f}; share of exchanges with |rho| at or above the observed: {np.mean(np.abs(ex) >= abs(obs) - 1e-12):.3f}; at or above 0.10: {np.mean(np.abs(ex) >= 0.10):.4f}")
for s in (1, 2, 4):
    e = np.array(exs[s]); say(f"   site {s}: observed {obs_s[s]:+.3f}; SD under exchange {e.std():.3f}; share at or above the observed: {np.mean(np.abs(e) >= abs(obs_s[s]) - 1e-12):.3f}")
say(f"[{time.time() - t0:.0f} s]")
(R / "results" / "gate_in_small_samples" / "state_part_from_the_seeds_output.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
