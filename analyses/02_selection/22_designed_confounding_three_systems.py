"""Designed confounding on three EEG systems, scored against the same participants on a reference system.

Assigns participants to the three systems by a trait (eyes-closed alpha power on the reference system) with
increasing strength, harmonizes with each of five candidates, and scores selection by site removal against the
same participants recorded on the reference system.

In the paper: Section 2; Supplementary Note 18 (Supplementary Tables S48, S49).
Origin: Not a notebook cell: written and first run outside the notebook on 28 Nov 2026. Where it read lines of
    earlier cells from the notebook file or files of the project folder, here it reads the same lines from the
    scripts of this repository and the same files from results/; its paths are those of this repository.
    Nothing else differs (docs/provenance.md).
Run from the root of the repository:  python analyses/02_selection/22_designed_confounding_three_systems.py . PATH/participants.tsv
    (the second argument is the participants table of the dataset of Epinat-Duclos et al., 2026). About half an hour, CPU.

Notes written with the script when it first ran (the paths in them are those of the folder in which it ran):

    Experiment R: designed confounding on real devices, scored against the same person on the reference system.
    SECOND STATE OF THIS SCRIPT (28 Nov 2026, 18:55 PT by the clock). The first (kept beside it as run1_as_run__run_experiment_R.py) joined the names of tied
    selections with "+" and split them again at "+", and one candidate is named "ComBat + cov": so its printed shares of selections were wrong for
    that candidate, and its line for prediction D1 counted 3 of 6 where its own six lines above show 6 of 6. The separator is now " | " (five
    places); nothing else is changed, and no number that is computed changes (check_experiment_R.py compares the two runs column by column and
    judges D1 to D4 from the saved accuracies and preservations alone, without the names).
        python3 -I audit/exp_real_devices/run_experiment_R.py .        (from the folder that holds draft_v3/; CPU only, a few minutes)
    The rule is the project log's Addendum 78 A, written at 18:23 PT on 28 Nov 2026 before this script existed. Nothing here may
    depart from it; where the rule left a detail open, the choice is marked "OPEN IN THE RULE" below and printed.
    Reads   draft_v3/cell_outputs/cell99_run1_files/three_system_features_134.csv (the feature table of run 1 of Cell 99),
            notebooks_as_received_2026-11-27/EEG_harmonization.ipynb (as data: the lines of combat, h_sitez, h_pc of Cell 5 and of
            site_acc of Cell 72 are taken from it and executed; nothing else of it is run),
            draft_v3/cell_outputs/cell95_run2_2026-11-27_1426PT.txt (the participants table: age, sex).
    Writes  audit/exp_real_devices/experiment_R_realizations.csv, experiment_R_summary.json and experiment_R_output.txt.
"""
import hashlib, itertools, json, re, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, cross_val_score
warnings.filterwarnings("ignore")
R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("."); OUT = R / "results" / "designed_confounding_three_systems"; OUT.mkdir(parents=True, exist_ok=True); LOG = []
PARTICIPANTS = Path(sys.argv[2]) if len(sys.argv) > 2 else R / "participants.tsv"      # the participants table of the dataset (age, sex)
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)
t0 = time.time()
# ---------------------------------------------------------------- the notebook's own lines
c5 = (R / "analyses" / "01_benchmark" / "01_metrics_and_combat_crosscheck.py").read_text(encoding="utf-8"); assert "# CELL 5 " in c5, "not the script of Cell 5"
L5 = c5.split("\n"); i0 = next(i for i, l in enumerate(L5) if l.startswith("def combat(X, site, covars=None):")); i1 = next(i for i, l in enumerate(L5) if l.startswith("def combat_ref("))
src_combat = "\n".join(L5[i0:i1]).rstrip()
j0 = next(i for i, l in enumerate(L5) if l.startswith("def h_sitez(X,s,c):")); j1 = next(i for i, l in enumerate(L5) if l.startswith("def h_pc(X,s,c,k=3):"))
src_sz_pc = "\n".join(L5[j0:j1 + 2]).rstrip()
c72 = (R / "analyses" / "02_selection" / "06_regret_baselines_and_gam_replicate.py").read_text(encoding="utf-8"); assert "# CELL 72 " in c72, "not the script of Cell 72"; src_acc = next(l for l in c72.split("\n") if l.startswith("def site_acc(H,y,g):"))
assert "GroupKFold(3)" in src_acc and "C=0.5" in src_acc
ns = dict(np=np, pd=pd, StandardScaler=StandardScaler, PCA=PCA, LogisticRegression=LogisticRegression, make_pipeline=make_pipeline, GroupKFold=GroupKFold, cross_val_score=cross_val_score)
for s in (src_combat, src_sz_pc, src_acc): exec(s, ns)
combat, h_sitez, h_pc, site_acc = ns["combat"], ns["h_sitez"], ns["h_pc"], ns["site_acc"]
say("the notebook's lines, taken from the file (sha256 of the text executed):")
for n, s in (("combat (Cell 5)", src_combat), ("h_sitez and h_pc (Cell 5)", src_sz_pc), ("site_acc (Cell 72)", src_acc)): say(f"  {n}: {len(s.splitlines())} lines, {hashlib.sha256(s.encode()).hexdigest()[:16]}")
# ---------------------------------------------------------------- the data
F = R / "results" / "three_system_2" / "three_system_features_134.csv"; md5 = hashlib.md5(F.read_bytes()).hexdigest()
assert md5 == "b7ddebc105388d4cb30f76f9957ae464", "the feature table is not the one named in the rule"
df = pd.read_csv(F); df = df[df.window == "2-60 s"].reset_index(drop=True)
fcols = [c for c in df.columns if c.startswith(("logbp_", "apexp_", "apoff_"))] + ["iaf"]; assert len(fcols) == 134
ALPHA = [fcols.index(c) for c in fcols if c.startswith("logbp_alpha_")]; assert len(ALPHA) == 19
okrec = df.assign(ok=(df.n_epochs >= 20) & df[fcols].notna().all(axis=1)).groupby("participant").ok.agg(["sum", "size"])
P = sorted(okrec.index[(okrec["sum"] == 6) & (okrec["size"] == 6)].tolist()); n = len(P)
say(f"feature table md5 {md5}; window 2-60 s; participants with at least 20 clean epochs in all six recordings: {n} ({P})")
part = dict(re.findall(r"^sub-(\d+)\t(\d+)\t([FM])\t", PARTICIPANTS.read_text(encoding="utf-8"), flags=re.M) and
            [(int(a), (int(b), c)) for a, b, c in re.findall(r"^sub-(\d+)\t(\d+)\t([FM])\t", PARTICIPANTS.read_text(encoding="utf-8"), flags=re.M)])
assert all(p in part for p in P); AGE = np.array([part[p][0] for p in P], float); SEX = np.array([1.0 if part[p][1] == "F" else 0.0 for p in P])
cube = {(s, st): df[(df.system == s) & (df.state == st)].set_index("participant").loc[P, fcols].values for s in ("BA", "LA", "EM") for st in ("EO", "EC")}
def run(ref, label, n_real=100, lopo_first=20):
    others = [s for s in ("BA", "LA", "EM") if s != ref]; truthEC = cube[(ref, "EC")]; truthEO = cube[(ref, "EO")]
    o1, o2 = fcols.index("logbp_alpha_O1"), fcols.index("logbp_alpha_O2"); trait = (truthEC[:, o1] + truthEC[:, o2]) / 2; z = stats.zscore(trait)
    rows = []; seen = set()
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        for mi, mapping in enumerate(itertools.permutations(("BA", "LA", "EM"))):
            for r in range(n_real):
                e = np.random.default_rng(52000 + 1000 * int(100 * lam) + r).standard_normal(n); score = lam * z + (1 - lam) * e
                grp = np.minimum(np.argsort(np.argsort(score)) * 3 // n, 2); sysm = np.array([mapping[g] for g in grp])
                key = (lam, tuple(sysm)); distinct = key not in seen; seen.add(key)
                X = np.vstack([np.stack([cube[(sysm[i], st)][i] for i in range(n)]) for st in ("EO", "EC")])      # 2n rows: eyes open, then eyes closed
                site = np.concatenate([sysm, sysm]); g = np.concatenate([np.arange(n), np.arange(n)]); cond = np.r_[np.zeros(n), np.ones(n)]
                cov = np.column_stack([np.r_[AGE, AGE], np.r_[SEX, SEX], cond])
                H = {"none": X.copy(), "site z": h_sitez(X, site, None), "ComBat": combat(X, site), "ComBat + cov": combat(X, site, cov), "PC removal": h_pc(X, site, None)}
                acc = {k: site_acc(v, site, g) for k, v in H.items()}
                def pres(Hk, sl, T, cols):                                  # the mean over features of the Spearman correlation with the truth (ranks, then Pearson: the same number, faster)
                    cols = list(cols); A = stats.rankdata(Hk[sl][:, cols], axis=0); B = stats.rankdata(T[:, cols], axis=0); A = A - A.mean(0); B = B - B.mean(0)
                    den = np.sqrt((A ** 2).sum(0) * (B ** 2).sum(0)); return float(np.nanmean(np.where(den > 0, (A * B).sum(0) / np.where(den > 0, den, 1), np.nan)))
                ec, eo = slice(n, 2 * n), slice(0, n)
                p_ec = {k: pres(v, ec, truthEC, ALPHA) for k, v in H.items()}; p_eo = {k: pres(v, eo, truthEO, ALPHA) for k, v in H.items()}
                p_all = {k: pres(v, ec, truthEC, range(len(fcols))) for k, v in H.items()}
                def select(a):
                    m = min(a.values()); return [k for k, v in a.items() if v <= m + 1e-12]
                sel = select(acc)
                row = dict(ref=ref, lam=lam, mapping="/".join(mapping), r=r, distinct=distinct,
                           b=float(1 - sum(((trait[grp == k] - trait[grp == k].mean()) ** 2).sum() for k in range(3)) / ((trait - trait.mean()) ** 2).sum()),
                           conf=float(abs(stats.spearmanr(trait, grp).correlation)), selected=" | ".join(sel), n_tied=len(sel),
                           regret=max(p_ec.values()) - float(np.mean([p_ec[k] for k in sel])), regret_random=max(p_ec.values()) - float(np.mean(list(p_ec.values()))),
                           pres_selected=float(np.mean([p_ec[k] for k in sel])), best=" | ".join(k for k, v in p_ec.items() if v >= max(p_ec.values()) - 1e-12),
                           regret_eo=max(p_eo.values()) - float(np.mean([p_eo[k] for k in sel])), regret_all134=max(p_all.values()) - float(np.mean([p_all[k] for k in sel])),
                           **{f"acc_{k}": v for k, v in acc.items()}, **{f"pres_{k}": v for k, v in p_ec.items()})
                if r < lopo_first or lam == 1.0:                                # OPEN IN THE RULE: the one-participant-out decoder is run for the first 20 realizations of a level and mapping
                    lo = {k: float(cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)), v, site, groups=g, cv=LeaveOneGroupOut()).mean()) for k, v in H.items()}
                    s2 = select(lo); row.update(lopo_selected=" | ".join(s2), lopo_regret=max(p_ec.values()) - float(np.mean([p_ec[k] for k in s2])))
                rows.append(row)
                if lam == 1.0 and r == 0 and False: pass
        say(f"  [{label}] lambda {lam}: done ({int(time.time() - t0)} s)")
    return pd.DataFrame(rows)
def report(D, label):
    say(f"\n===== {label} =====")
    say("by level (distinct assignments counted once): n, mean between-group share of the trait b, median regret of the selection, of a random choice, share of assignments with regret above 0.2;")
    say("          what is selected (share of assignments; ties shared), median preservation: selection, uncorrected, best")
    out = {}
    for lam, d in D[D.distinct].groupby("lam"):
        selc = {}
        for s, k in zip(d.selected, d.n_tied):
            for x in s.split(" | "): selc[x] = selc.get(x, 0) + 1 / k
        selc = {k: round(v / len(d), 3) for k, v in sorted(selc.items(), key=lambda t: -t[1])}
        lo = d.dropna(subset=["lopo_regret"]) if "lopo_regret" in d else d.iloc[:0]
        out[str(lam)] = dict(n=int(len(d)), b=round(float(d.b.mean()), 3), conf=round(float(d.conf.mean()), 3), regret_median=round(float(d.regret.median()), 3), regret_random_median=round(float(d.regret_random.median()), 3),
                             share_above_02=round(float((d.regret > 0.2).mean()), 3), selected=selc, pres_selected=round(float(d.pres_selected.median()), 3), pres_none=round(float(d["pres_none"].median()), 3),
                             pres_best=round(float((d.pres_selected + d.regret).median()), 3), regret_eyes_open=round(float(d.regret_eo.median()), 3), regret_all134=round(float(d.regret_all134.median()), 3),
                             lopo_n=int(len(lo)), lopo_regret_median=(round(float(lo.lopo_regret.median()), 3) if len(lo) else None),
                             mean_acc={k[4:]: round(float(d[k].mean()), 3) for k in d.columns if k.startswith("acc_")}, mean_pres={k[5:]: round(float(d[k].mean()), 3) for k in d.columns if k.startswith("pres_") and k not in ("pres_selected",)})
        o = out[str(lam)]
        say(f"  lambda {lam}: n {o['n']}, b {o['b']}, regret {o['regret_median']}, random {o['regret_random_median']}, above 0.2 in {o['share_above_02']}; selected {o['selected']}; preservation {o['pres_selected']} / {o['pres_none']} / {o['pres_best']}")
        say(f"            mean accuracy {o['mean_acc']} (chance about 0.33); mean preservation {o['mean_pres']}")
        say(f"            without a verdict: regret on eyes-open rows {o['regret_eyes_open']}; over all 134 features {o['regret_all134']}; one participant left out ({o['lopo_n']} assignments): {o['lopo_regret_median']}")
    one = D[(D.lam == 1.0) & D.distinct]
    say("  the six assignments at lambda = 1 (groups low/middle/high of the trait at):")
    for _, x in one.iterrows(): say(f"    {x.mapping}: selected {x.selected} (accuracy none {x['acc_none']:.3f}, site z {x['acc_site z']:.3f}, ComBat {x['acc_ComBat']:.3f}, ComBat + cov {x['acc_ComBat + cov']:.3f}, PC {x['acc_PC removal']:.3f}); "
                                    f"preservation none {x['pres_none']:.3f}, site z {x['pres_site z']:.3f}, ComBat {x['pres_ComBat']:.3f}, ComBat + cov {x['pres_ComBat + cov']:.3f}, PC {x['pres_PC removal']:.3f}; regret {x.regret:.3f}, random {x.regret_random:.3f}; b {x.b:.3f}")
    return out, one
D = run("BA", "reference BrainAmp"); S, one = report(D, "PRIMARY: reference BrainAmp")
zero = D[(D.lam == 0.0) & D.distinct]; remover = {"site z", "ComBat", "ComBat + cov"}
d1 = int(sum(set(s.split(" | ")) <= remover for s in one.selected)); m1, m0 = float(one.regret.median()), float(zero.regret.median()); d4 = int((one["pres_none"] > one.pres_selected).sum())
V = {"D1": d1 >= 5, "D2": (m1 >= 0.15) and (m1 - m0 >= 0.10), "D3": m0 <= 0.05, "D4": d4 >= 5}
say(f"\nD1  at lambda = 1 a site-removing candidate is selected in {d1} of {len(one)} mappings (at least 5 predicted): {'HELD' if V['D1'] else 'DID NOT HOLD'}")
say(f"D2  median regret at lambda = 1: {m1:.3f} (at least 0.15 predicted); at lambda = 0: {m0:.3f}; difference {m1 - m0:.3f} (at least 0.10 predicted): {'HELD' if V['D2'] else 'DID NOT HOLD'}")
say(f"D3  median regret at lambda = 0: {m0:.3f} over {len(zero)} assignments (at most 0.05 predicted): {'HELD' if V['D3'] else 'DID NOT HOLD'}")
say(f"D4  at lambda = 1 the uncorrected data preserve more than the selection in {d4} of {len(one)} mappings (at least 5 predicted): {'HELD' if V['D4'] else 'DID NOT HOLD'}")
D2_ = run("LA", "reference LiveAmp", n_real=30); S2, one2 = report(D2_, "WITHOUT A VERDICT: reference LiveAmp (OPEN IN THE RULE: 30 realizations per level and mapping)")
import sklearn, scipy
env = dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__)
say(f"\nversions: {env}; {int(time.time() - t0)} s")
pd.concat([D, D2_]).to_csv(OUT / "experiment_R_realizations.csv", index=False)
(OUT / "experiment_R_summary.json").write_text(json.dumps(dict(rule="project log, Addendum 78 A (28 Nov 2026, 18:23 PT)", table_md5=md5, participants=P, verdicts=V, d1=d1, d4=d4, median_regret_lambda1=m1, median_regret_lambda0=m0,
    primary=S, reference_liveamp=S2, versions=env), indent=1), encoding="utf-8")
(OUT / "experiment_R_output.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
