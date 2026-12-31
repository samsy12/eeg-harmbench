"""The seeding and the state, on more synthetic names.

Repeats the first part of script 10 on ten times as many synthetic names and on other names.

In the paper: Supplementary Note 22.
Origin: Not a notebook cell: written and first run outside the notebook on 22 Dec 2026. Where it read lines of
    earlier cells from the notebook file or files of the project folder, here it reads the same lines from the
    scripts of this repository and the same files from results/; its paths are those of this repository.
    Nothing else differs (docs/provenance.md).
Run from the root of the repository:  python analyses/06_checks/11_seeding_and_state_more_names.py .   (about two minutes, CPU).

Notes written with the script when it first ran (the paths in them are those of the folder in which it ran):

    Part A of state_part_from_the_seeds.py gave, for 20,000 made-up names at site 1, a mean difference of the drawn white noise between
    the two states of +0.0153 (standard error 0.0045), 3.4 standard errors, and nothing at the other five places. Is that a property of
    the seeding (a checksum of the name, which differs between the states in one letter) or one unusual value of six? Asked with ten times
    as many names and other names. Run on 22 Dec 2026 in the analysis tool; output in seeding_and_state_more_names_output.txt. CPU only,
    about two minutes.
      Names: sub-000000 to sub-199999 (the cohort's own names, sub-010002 to sub-010321, lie in this range) and, again, sub-900000 to
      sub-919999. For every name, state and site the simulator's own jitter function draws the levels; reported per level: the mean
      difference of the logarithm between eyes closed and eyes open in units of the draw's standard deviation, with its standard error.
"""
import sys, time
import numpy as np, zlib
import ast
from pathlib import Path
R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")      # the root of the repository
def lines_of(script, first, last, extra):
    """Lines of an earlier analysis, read from its script in this repository: from the line that starts with `first` to the line that starts with `last`, and `extra` lines more."""
    L = (R / "analyses" / script).read_text(encoding="utf-8").split("\n"); i = [k for k, l in enumerate(L) if l.startswith(first)]; j = [k for k, l in enumerate(L) if l.startswith(last)]
    assert len(i) == 1 and len(j) == 1, (script, i, j); return "\n".join(L[i[0]:j[0] + 1 + extra])
_jit = [l for l in (R / "analyses" / "00_data" / "07_simulator_v3.py").read_text(encoding="utf-8").split("\n") if l.startswith("JIT={")]; assert len(_jit) == 1
JIT = ast.literal_eval(_jit[0].split("#")[0].split("=", 1)[1].strip())                      # the jitter setting of the version-3 simulator
src = lines_of("00_data/07_simulator_v3.py", 'CH19=["Fp1"', "    return dict(logbp=logbp,iaf=", 1); a = src.index("def dseed"); b = src.index("def pink"); exec(src[a:b])       # dseed and jitter
ns = {"np": np}; exec(lines_of("00_data/04_simulator_v1_full_cohort.py", "def make_sites(n,seed):", "    return S", 0), ns); SITES = {s["site"]: s for s in ns["make_sites"](5, 0)}
t0 = time.time(); out = []
def say(*x):
    s = " ".join(str(v) for v in x); out.append(s); print(s, flush=True)
KEYS = ("noise_uv", "pink_uv", "line_uv", "gain")
def block(names, site):
    d = np.empty((len(names), len(KEYS)))
    for i, nm in enumerate(names):
        q = {st: jitter(SITES[site], np.random.default_rng(dseed("v3", f"{nm}_{st}", site))) for st in ("EC", "EO")}
        d[i] = [(np.log(q["EC"][k]) - np.log(q["EO"][k])) / JIT[k] for k in KEYS]
    return d
say("mean difference between the states (eyes closed minus open) of the drawn level, in units of the draw's SD; in brackets the standard error")
for label, names in (("sub-000000 to sub-199999", [f"sub-{i:06d}" for i in range(200000)]), ("sub-900000 to sub-919999 (the names of the first run)", [f"sub-9{i:05d}" for i in range(20000)])):
    say(f"\n{label}: {len(names)} names")
    for site in (1, 2, 4):
        d = block(names, site); m = d.mean(0); se = d.std(0, ddof=1) / np.sqrt(len(d))
        say(f"   site {site}: " + "; ".join(f"{k} {m[j]:+.4f} ({se[j]:.4f}), {m[j] / se[j]:+.1f} SE" for j, k in enumerate(KEYS)))
        if len(names) > 20000:
            parts = np.array([d[i:i + 20000, 0].mean() for i in range(0, len(d), 20000)])
            say(f"            white noise in ten parts of 20,000 names: " + ", ".join(f"{v:+.3f}" for v in parts) + f"  (standard error of a part {np.sqrt(2 / 20000):.3f})")
say(f"[{time.time() - t0:.0f} s]")
(R / "results" / "gate_in_small_samples").mkdir(parents=True, exist_ok=True); (R / "results" / "gate_in_small_samples" / "seeding_and_state_more_names_output.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
