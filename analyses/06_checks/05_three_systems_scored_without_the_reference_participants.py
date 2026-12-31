"""Designed confounding on three EEG systems, scored again: paired with a random choice, and without the
participants on the reference system.

Rebuilds the assignments of script 02_selection/22 from the same seeds, requires its saved values again, and
scores the selection paired with a random choice, on the participants who are not on the reference system, and
with one participant left out.

In the paper: Supplementary Note 21 (Supplementary Table S57); Supplementary Note 18.
Origin: Not a notebook cell: written and first run outside the notebook on 21 Dec 2026. Where it read lines of
    earlier cells from the notebook file or files of the project folder, here it reads the same lines from the
    scripts of this repository and the same files from results/; its paths are those of this repository.
    Nothing else differs (docs/provenance.md).
Run from the root of the repository:  python analyses/06_checks/05_three_systems_scored_without_the_reference_participants.py . PATH/participants.tsv
    (the second argument is the participants table of the dataset of Epinat-Duclos et al., 2026). About 20 seconds, CPU.

Notes written with the script when it first ran (the paths in them are those of the folder in which it ran; the name of one folder is left out):

    Three checks on the designed-confounding experiment on three EEG systems (Experiment R, Supplementary Note 18), asked for by the
    external review of 21 Dec 2026 (its comments 15, 21, 72 and 73). Written 21 Dec 2026; CPU only, about two minutes.
        python3 -I <folder of the check>/check_R_review.py .      (from the folder that holds draft_v3/)
    It changes nothing of the experiment: the assignments, the candidates, the criterion and the selections are those of
    audit/exp_real_devices/run_experiment_R.py, rebuilt here from the same seeds and required to give the saved preservations again
    (to 1e-9) before anything new is computed. What is new is only how the selections are SCORED:
      A  paired, per assignment (comment 15): the preservation of the selection minus the mean preservation of the five candidates
         (negative = the selection is worse than a uniformly random choice in that assignment); its median and the share of assignments
         in which the selection is worse. Read from the saved table alone.
      B  scored only on the participants who are NOT on the reference system in that assignment (comments 21 and 72): for a participant
         assigned to the reference system the input recording and the truth are the same recording, so the uncorrected data are right for
         that participant by construction. Regret and random-choice regret are recomputed over the other participants.
      C  one participant left out of the scoring at a time, at lambda = 1 (comment 21): the 17 values of the median regret over the six
         assignments, each with one participant removed from the correlation (the assignment itself is not redrawn).
    Reads   draft_v3/cell_outputs/cell99_run1_files/three_system_features_134.csv, notebooks_as_received_2026-11-27/EEG_harmonization.ipynb
            (as data: the same lines of Cell 5 that run_experiment_R.py takes), draft_v3/cell_outputs/cell95_run2_2026-11-27_1426PT.txt,
            audit/exp_real_devices/experiment_R_realizations.csv.
    Writes  <folder of the check>/check_R_review_output.txt and check_R_review.json.
"""
import hashlib, itertools, json, re, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
warnings.filterwarnings("ignore")
R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("."); OUT = R / "results" / "designed_confounding_three_systems"; OUT.mkdir(parents=True, exist_ok=True); LOG = []
PARTICIPANTS = Path(sys.argv[2]) if len(sys.argv) > 2 else R / "participants.tsv"      # the participants table of the dataset (age, sex)
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)
t0 = time.time()
# ---------------------------------------------------------------- the notebook's own lines (as run_experiment_R.py takes them)
L5 = (R / "analyses" / "01_benchmark" / "01_metrics_and_combat_crosscheck.py").read_text(encoding="utf-8").split("\n"); assert any(l.startswith("# CELL 5 ") for l in L5), "not the script of Cell 5"; i0 = next(i for i, l in enumerate(L5) if l.startswith("def combat(X, site, covars=None):")); i1 = next(i for i, l in enumerate(L5) if l.startswith("def combat_ref("))
j0 = next(i for i, l in enumerate(L5) if l.startswith("def h_sitez(X,s,c):")); j1 = next(i for i, l in enumerate(L5) if l.startswith("def h_pc(X,s,c,k=3):"))
ns = dict(np=np, pd=pd, StandardScaler=StandardScaler, PCA=PCA)
for s in ("\n".join(L5[i0:i1]).rstrip(), "\n".join(L5[j0:j1 + 2]).rstrip()): exec(s, ns)
combat, h_sitez, h_pc = ns["combat"], ns["h_sitez"], ns["h_pc"]
# ---------------------------------------------------------------- the data (as run_experiment_R.py reads them)
F = R / "results" / "three_system_2" / "three_system_features_134.csv"; md5 = hashlib.md5(F.read_bytes()).hexdigest()
assert md5 == "b7ddebc105388d4cb30f76f9957ae464", "the feature table is not the one of Experiment R"
df = pd.read_csv(F); df = df[df.window == "2-60 s"].reset_index(drop=True)
fcols = [c for c in df.columns if c.startswith(("logbp_", "apexp_", "apoff_"))] + ["iaf"]; assert len(fcols) == 134
ALPHA = [fcols.index(c) for c in fcols if c.startswith("logbp_alpha_")]; assert len(ALPHA) == 19
okrec = df.assign(ok=(df.n_epochs >= 20) & df[fcols].notna().all(axis=1)).groupby("participant").ok.agg(["sum", "size"])
P = sorted(okrec.index[(okrec["sum"] == 6) & (okrec["size"] == 6)].tolist()); n = len(P); assert n == 17
txt = PARTICIPANTS.read_text(encoding="utf-8")
part = {int(a): (int(b), c) for a, b, c in re.findall(r"^sub-(\d+)\t(\d+)\t([FM])\t", txt, flags=re.M)}
AGE = np.array([part[p][0] for p in P], float); SEX = np.array([1.0 if part[p][1] == "F" else 0.0 for p in P])
cube = {(s, st): df[(df.system == s) & (df.state == st)].set_index("participant").loc[P, fcols].values for s in ("BA", "LA", "EM") for st in ("EO", "EC")}
SAVED = pd.read_csv(R / "results" / "designed_confounding_three_systems" / "experiment_R_realizations.csv")
say(f"feature table md5 {md5}; {n} participants; saved table of Experiment R: {len(SAVED)} rows ({int(SAVED.distinct.sum())} distinct assignments)")
CAND = ["none", "site z", "ComBat", "ComBat + cov", "PC removal"]

def pres(Hec, T, rows):
    """mean over the 19 alpha features of the Spearman correlation, across the participants in rows, of corrected values with the truth"""
    A = stats.rankdata(Hec[rows][:, ALPHA], axis=0); B = stats.rankdata(T[rows][:, ALPHA], axis=0); A = A - A.mean(0); B = B - B.mean(0)
    den = np.sqrt((A ** 2).sum(0) * (B ** 2).sum(0)); return float(np.nanmean(np.where(den > 0, (A * B).sum(0) / np.where(den > 0, den, 1), np.nan)))

# ---------------------------------------------------------------- A: paired, from the saved table
say("\n===== A  paired per assignment, from the saved table (distinct assignments) =====")
say("    'excess' = regret of the selection minus regret of a uniformly random choice = mean preservation of the five candidates minus")
say("    preservation of the selection; positive = the selection is worse than a random choice in that assignment")
A_out = {}
for ref, lab in (("BA", "reference BrainAmp (primary)"), ("LA", "reference LiveAmp (without a verdict)")):
    say(f"  {lab}")
    for lam, d in SAVED[(SAVED.ref == ref) & SAVED.distinct].groupby("lam"):
        ex = d.regret - d.regret_random; sign = d.pres_selected - d["pres_none"]
        o = dict(n=int(len(d)), b=round(float(d.b.mean()), 3), median_excess=round(float(ex.median()), 3), share_worse_than_random=round(float((ex > 1e-12).mean()), 3),
                 q10_q90_excess=[round(float(ex.quantile(.1)), 3), round(float(ex.quantile(.9)), 3)], share_uncorrected_keeps_more=round(float((sign < -1e-12).mean()), 3),
                 median_pres_selected=round(float(d.pres_selected.median()), 3), median_pres_none=round(float(d["pres_none"].median()), 3))
        A_out[f"{ref} {lam}"] = o
        say(f"    lambda {lam}: n {o['n']}, between-group share {o['b']}; median excess {o['median_excess']:+.3f} (10th to 90th percentile {o['q10_q90_excess'][0]:+.3f} to {o['q10_q90_excess'][1]:+.3f}); "
            f"selection worse than a random choice in {o['share_worse_than_random']:.3f} of assignments; uncorrected data keep more than the selection in {o['share_uncorrected_keeps_more']:.3f}")

# ---------------------------------------------------------------- B and C: rebuilt assignments, new scoring
def rebuild(ref, n_real):
    truthEC = cube[(ref, "EC")]; o1, o2 = fcols.index("logbp_alpha_O1"), fcols.index("logbp_alpha_O2"); trait = (truthEC[:, o1] + truthEC[:, o2]) / 2; z = stats.zscore(trait)
    sv = SAVED[SAVED.ref == ref].set_index(["lam", "mapping", "r"]); rows = []; worst = 0.0
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        for mapping in itertools.permutations(("BA", "LA", "EM")):
            for r in range(n_real):
                s = sv.loc[(lam, "/".join(mapping), r)]
                if not bool(s.distinct): continue
                e = np.random.default_rng(52000 + 1000 * int(100 * lam) + r).standard_normal(n); score = lam * z + (1 - lam) * e
                grp = np.minimum(np.argsort(np.argsort(score)) * 3 // n, 2); sysm = np.array([mapping[g] for g in grp])
                X = np.vstack([np.stack([cube[(sysm[i], st)][i] for i in range(n)]) for st in ("EO", "EC")])
                site = np.concatenate([sysm, sysm]); cond = np.r_[np.zeros(n), np.ones(n)]; cov = np.column_stack([np.r_[AGE, AGE], np.r_[SEX, SEX], cond])
                H = {"none": X.copy(), "site z": h_sitez(X, site, None), "ComBat": combat(X, site), "ComBat + cov": combat(X, site, cov), "PC removal": h_pc(X, site, None)}
                Hec = {k: v[n:2 * n] for k, v in H.items()}; allp = np.arange(n)
                full = {k: pres(Hec[k], truthEC, allp) for k in CAND}
                worst = max(worst, max(abs(full[k] - float(s[f"pres_{k}"])) for k in CAND))          # the rebuilt assignment must give the saved preservations again
                sel = str(s.selected).split(" | "); nonref = np.where(sysm != ref)[0]
                pn = {k: pres(Hec[k], truthEC, nonref) for k in CAND}
                row = dict(ref=ref, lam=lam, mapping="/".join(mapping), r=r, n_nonref=int(len(nonref)), selected=str(s.selected),
                           regret_all=float(s.regret), random_all=float(s.regret_random),
                           regret_nonref=max(pn.values()) - float(np.mean([pn[k] for k in sel])), random_nonref=max(pn.values()) - float(np.mean(list(pn.values()))),
                           pres_sel_nonref=float(np.mean([pn[k] for k in sel])), **{f"nonref_{k}": pn[k] for k in CAND})
                if lam == 1.0:                                                                         # C: one participant out of the scoring
                    for j in range(n):
                        keep = np.delete(allp, j); pj = {k: pres(Hec[k], truthEC, keep) for k in CAND}
                        row[f"loo_{j}"] = max(pj.values()) - float(np.mean([pj[k] for k in sel])); row[f"loo_random_{j}"] = max(pj.values()) - float(np.mean(list(pj.values())))
                rows.append(row)
    return pd.DataFrame(rows), worst
B_out = {}; C_out = {}
for ref, lab, n_real in (("BA", "reference BrainAmp (primary)", 100), ("LA", "reference LiveAmp (without a verdict)", 30)):
    D, worst = rebuild(ref, n_real)
    say(f"\n===== B  {lab}: scored on the participants NOT on the reference system =====")
    say(f"    rebuilt {len(D)} distinct assignments; largest difference from the saved preservations {worst:.2e} (required below 1e-9)"); assert worst < 1e-9
    for lam, d in D.groupby("lam"):
        ex = d.regret_nonref - d.random_nonref
        o = dict(n=int(len(d)), participants_scored=[int(d.n_nonref.min()), int(d.n_nonref.max())], regret_all=round(float(d.regret_all.median()), 3), random_all=round(float(d.random_all.median()), 3),
                 regret_nonref=round(float(d.regret_nonref.median()), 3), random_nonref=round(float(d.random_nonref.median()), 3), share_worse_than_random_nonref=round(float((ex > 1e-12).mean()), 3),
                 median_pres_selected_nonref=round(float(d.pres_sel_nonref.median()), 3), median_pres_none_nonref=round(float(d["nonref_none"].median()), 3),
                 mean_pres_nonref={k: round(float(d[f"nonref_{k}"].mean()), 3) for k in CAND})
        B_out[f"{ref} {lam}"] = o
        say(f"    lambda {lam}: n {o['n']} ({o['participants_scored'][0]}-{o['participants_scored'][1]} participants scored); all 17: regret {o['regret_all']}, random {o['random_all']} | "
            f"not on the reference: regret {o['regret_nonref']}, random {o['random_nonref']}, worse than random in {o['share_worse_than_random_nonref']:.3f}; preservation selection {o['median_pres_selected_nonref']}, uncorrected {o['median_pres_none_nonref']}")
        say(f"                mean preservation on those participants: {o['mean_pres_nonref']}")
    one = D[D.lam == 1.0]
    say("    the six assignments at lambda = 1, scored on the participants not on the reference:")
    for _, x in one.iterrows():
        say(f"      {x.mapping}: selected {x.selected}; {int(x.n_nonref)} participants; none {x['nonref_none']:.3f}, site z {x['nonref_site z']:.3f}, ComBat {x['nonref_ComBat']:.3f}, ComBat + cov {x['nonref_ComBat + cov']:.3f}, PC {x['nonref_PC removal']:.3f}; "
            f"regret {x.regret_nonref:.3f} (all 17: {x.regret_all:.3f}), random {x.random_nonref:.3f} (all 17: {x.random_all:.3f})")
    loo = np.array([[x[f"loo_{j}"] for j in range(n)] for _, x in one.iterrows()]); loor = np.array([[x[f"loo_random_{j}"] for j in range(n)] for _, x in one.iterrows()])
    med = np.median(loo, axis=0); medr = np.median(loor, axis=0)
    C_out[ref] = dict(median_regret_all17=round(float(one.regret_all.median()), 3), loo_median_regret_min=round(float(med.min()), 3), loo_median_regret_max=round(float(med.max()), 3),
                      loo_median_random_min=round(float(medr.min()), 3), loo_median_random_max=round(float(medr.max()), 3), n_of_17_with_regret_above_random=int((med > medr).sum()),
                      single_assignment_regret_min=round(float(loo.min()), 3), single_assignment_regret_max=round(float(loo.max()), 3))
    c = C_out[ref]
    say(f"===== C  {lab}: one participant left out of the scoring at lambda = 1 =====")
    say(f"    median regret over the six assignments: {c['median_regret_all17']} with all 17; {c['loo_median_regret_min']} to {c['loo_median_regret_max']} over the 17 omissions "
        f"(random choice {c['loo_median_random_min']} to {c['loo_median_random_max']}); regret above random choice in {c['n_of_17_with_regret_above_random']} of the 17; "
        f"single assignments {c['single_assignment_regret_min']} to {c['single_assignment_regret_max']}")
import sklearn, scipy
env = dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__)
say(f"\nversions: {env}; {int(time.time() - t0)} s")
(OUT / "check_R_review.json").write_text(json.dumps(dict(table_md5=md5, A_paired=A_out, B_not_on_reference=B_out, C_one_participant_out=C_out, versions=env), indent=1), encoding="utf-8")
(OUT / "check_R_review_output.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
