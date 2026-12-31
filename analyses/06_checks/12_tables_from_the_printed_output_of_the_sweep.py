"""The tables of the support sweep, read out of its printed output.

Reads the printed output of script 04 into tables (screens, corrections, straightness, the rules), with the
values to the digits that were printed.

In the paper: Supplementary Note 22 (Supplementary Tables S63-S66 and S68).
Origin: Not a notebook cell: written and first run outside the notebook on 22 Dec 2026. Where it read lines of
    earlier cells from the notebook file or files of the project folder, here it reads the same lines from the
    scripts of this repository and the same files from results/; its paths are those of this repository.
    Nothing else differs (docs/provenance.md).
Run from the root of the repository:  python analyses/06_checks/12_tables_from_the_printed_output_of_the_sweep.py results/support_sweep_for_nch/cell104_printed_output.txt results/support_sweep_for_nch

Notes written with the script when it first ran (the paths in them are those of the folder in which it ran):

    Reads the printed output of Cell 104 (run 1, 22 Dec 2026) into tables, and checks the reading against it.
        python3 -I parse_cell104_output.py OUTPUT.txt OUTDIR
    Writes: cell104_screens.csv (table 1 of the output), cell104_corrections.csv (table 2: every setting and correction), cell104_straightness.csv
    (table 3), cell104_by_rules.csv (the last table), cell104_parsed.json (the rules, V lines, counts). Every number is taken from the text as
    printed (three decimals); nothing is computed here but differences from the truth, which are checked against the printed ones.
"""
import json, re, sys
from pathlib import Path
import pandas as pd
T = Path(sys.argv[1]).read_text(encoding="utf-8"); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True); L = T.splitlines()
def fl(x): return float(x.replace("+", ""))
truth = fl(re.search(r"truth of the age correlation ([-+][0-9.]+);", T).group(1))
# ---- table 1
i = next(k for k, l in enumerate(L) if l.startswith("1. THE TWO SCREENS")); rows = []
for l in L[i + 3:]:
    if not l.strip(): break
    m = re.match(r"\s+(.+?)\s+(\d+)\s+([0-9.]+) / ([0-9.]+)\s+([0-9.]+) / ([0-9.]+)\s+([0-9.]+) / ([0-9.]+)\s+\[([0-9.]+) to ([0-9.]+)\]\s+([0-9.]+) / ([0-9.]+)\s+([0-9.]+) ([0-9.]+) ([0-9.]+)\s+(\[.*\])", l); assert m, l
    g = m.groups(); rows.append(dict(setting=g[0], rows=int(g[1]), support_line50=fl(g[2]), gate_line50=fl(g[3]), support_line60=fl(g[4]), gate_line60=fl(g[5]), support_floor=fl(g[6]), gate_floor=fl(g[7]),
                                     support_floor_assigned_lo=fl(g[8]), support_floor_assigned_hi=fl(g[9]), floor_gap=fl(g[10]), floor_sd_inside=fl(g[11]), gate_floor_state=fl(g[12]), gate_floor_alpha=fl(g[13]), gate_floor_age=fl(g[14]), passing=g[15]))
S1 = pd.DataFrame(rows)
def jm(s): m = re.match(r"jitter x ([0-9.]+), white noise x ([0-9.]+)", s); return (float(m.group(1)), float(m.group(2))) if m else (None, None)
S1["jitter_mult"] = [jm(s)[0] for s in S1.setting]; S1["white_mult"] = [jm(s)[1] for s in S1.setting]; S1.to_csv(OUT / "cell104_screens.csv", index=False)
# ---- table 2
i = next(k for k, l in enumerate(L) if l.startswith("2. THE AGE CORRELATION")); j = next(k for k, l in enumerate(L) if l.startswith("3. HOW STRAIGHT")); rows = []; cur = None
for l in L[i + 1: j]:
    h = re.match(r"   (\S.*?) \(noise floor: support ([0-9.]+), gate ([0-9.]+); (INSIDE both screens|outside); rows assigned (\d+), missing ([0-9.]+)%; truth on the assigned rows ([-+][0-9.]+)\)", l)
    if h: cur = dict(setting=h.group(1), inside=h.group(4).startswith("INSIDE"), rows_assigned=int(h.group(5)), missing_pct=fl(h.group(6)), truth_assigned=fl(h.group(7))); continue
    c = re.match(r"      (\S.*?)\s+([-+][0-9.]+) \[([-+][0-9.]+), ([-+][0-9.]+)\]\s+sweep's order ([-+][0-9.]+)\s+from the truth ([-+][0-9.]+)(?:\s+contrast error: exponents ([0-9.]+), band power ([0-9.]+), offsets ([0-9.]+), all ([0-9.]+))?", l)
    if c:
        g = c.groups(); rows.append(dict(**cur, correction=g[0].strip(), median=fl(g[1]), lo=fl(g[2]), hi=fl(g[3]), sweep_order=fl(g[4]), from_truth=fl(g[5]), con_exponent=fl(g[6]) if g[6] else None, con_band_power=fl(g[7]) if g[7] else None, con_offset=fl(g[8]) if g[8] else None, con_all=fl(g[9]) if g[9] else None)); continue
    b = re.match(r"      participants resampled (\d+) times \(sweep's order\), difference from the truth, median \[95% interval\]: no correction ([-+][0-9.]+) \[([-+][0-9.]+), ([-+][0-9.]+)\](?:; NCH with the passing controls ([-+][0-9.]+) \[([-+][0-9.]+), ([-+][0-9.]+)\])?", l)
    if b:
        g = b.groups(); rows.append(dict(**cur, correction="resampled: no correction minus truth", median=fl(g[1]), lo=fl(g[2]), hi=fl(g[3])))
        if g[4]: rows.append(dict(**cur, correction="resampled: NCH with the passing controls minus truth", median=fl(g[4]), lo=fl(g[5]), hi=fl(g[6])))
        continue
    assert not l.strip(), l
C = pd.DataFrame(rows); C["jitter_mult"] = [jm(s)[0] for s in C.setting]; C["white_mult"] = [jm(s)[1] for s in C.setting]; C.to_csv(OUT / "cell104_corrections.csv", index=False)
# ---- table 3
i = j; rows = []
for l in L[i + 2:]:
    if not l.strip(): break
    m = re.match(r"\s+(.+?)\s+(-?[0-9.]+) (-?[0-9.]+) / (-?[0-9.]+) / (-?[0-9.]+)\s+(-?[0-9.]+)\s+(\d+)%\s+([0-9.]+)\s+([0-9.]+)", l); assert m, l
    g = m.groups(); rows.append(dict(setting=g[0], slope_inside=fl(g[1]), slope_site1=fl(g[2]), slope_site2=fl(g[3]), slope_site4=fl(g[4]), slope_between=fl(g[5]), removed_by_straight_rule_pct=int(g[6]), r2_straight=fl(g[7]), r2_curved=fl(g[8])))
S3 = pd.DataFrame(rows); S3.to_csv(OUT / "cell104_straightness.csv", index=False)
# ---- the last table
i = next(k for k, l in enumerate(L) if l.startswith("THE SETTINGS BY THE RULES")); rows = []
for l in L[i + 3:]:
    if not l.strip(): break
    m = re.match(r"\s+(jitter x .+?)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([-+][0-9.]+)\s+([-+][0-9.]+), contrast ([0-9.]+)\s+(?:([-+][0-9.]+), contrast ([0-9.]+)|none passes)\s+-> (.*)", l); assert m, l
    g = m.groups(); rows.append(dict(setting=g[0], support=fl(g[1]), gate=fl(g[2]), true_contrast_sd=fl(g[3]), none_from_truth=fl(g[4]), nch3_from_truth=fl(g[5]), nch3_contrast=fl(g[6]), pass_from_truth=fl(g[7]) if g[7] else None, pass_contrast=fl(g[8]) if g[8] else None, verdict=g[9]))
R = pd.DataFrame(rows); R.to_csv(OUT / "cell104_by_rules.csv", index=False)
rules = {k: re.search(rf"^   {k}\s+(True|False|not judged)\s*$", T, flags=re.M).group(1) for k in ("V0", "Vc", "V1", "V2", "P1", "P2", "P3")}
J = dict(truth=truth, rules=rules, versions=re.search(r"^versions: (\{.*\})", T, flags=re.M).group(1), plan=re.search(r"^recording-sites per setting: (.*)", T, flags=re.M).group(1),
         download=re.search(r"^fetched (.*)", T, flags=re.M).group(0), simulation=re.search(r"^first pass: (.*)", T, flags=re.M).group(0), Vc=re.search(r"^Vc: (.*)", T, flags=re.M).group(0), V2=re.search(r"^V2: (.*)", T, flags=re.M).group(0),
         V1=[l.strip() for l in L[next(k for k, l in enumerate(L) if l.startswith("V1:")): next(k for k, l in enumerate(L) if "-> V1" in l) + 1]], rows_E=re.search(r"^(\d+ simulated rows of .*)", T, flags=re.M).group(1))
(OUT / "cell104_parsed.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
# ---- checks of the parse against the print
ok = True
def chk(name, cond):
    global ok; ok = ok and bool(cond); print(("ok   " if cond else "FAIL ") + name)
chk("12 tables in table 1, 2 and 3; 11 settings in the last table", len(S1) == 12 and C.setting.nunique() == 12 and len(S3) == 12 and len(R) == 11)
main = C[~C.correction.str.startswith("resampled")]
chk("every printed difference from the truth equals median minus truth within 0.0011 (both are rounded)", ((main["median"] - truth - main.from_truth).abs() <= 0.0011).all())
chk("the last table's differences are those of table 2 (no correction; NCH, all three controls)", all(abs(float(main[(main.setting == r.setting) & (main.correction == "no correction")].from_truth.iloc[0]) - r.none_from_truth) < 1e-9 and abs(float(main[(main.setting == r.setting) & (main.correction == "NCH, all three controls")].from_truth.iloc[0]) - r.nch3_from_truth) < 1e-9 for r in R.itertuples()))
chk("the last table's support and gate are table 1's (two decimals, three decimals)", all(abs(float(S1[S1.setting == r.setting].support_floor.iloc[0]) - r.support) < 1e-9 and abs(float(S1[S1.setting == r.setting].gate_floor.iloc[0]) - r.gate) < 1e-9 for r in R.itertuples()))
chk("the gate of table 1 is the largest of its three parts", ((S1[["gate_floor_state", "gate_floor_alpha", "gate_floor_age"]].max(axis=1) - S1.gate_floor).abs() < 1e-9).all())
chk("support = gap / SD inside, to the printed precision", ((S1.floor_gap / S1.floor_sd_inside - S1.support_floor).abs() < 0.06).all())
chk("no setting is inside both screens; every setting of the last table is 'not judged (outside the limit or the gate)'", (not main.inside.any()) and (R.verdict == "not judged (outside the limit or the gate)").all())
chk("every setting has 405 rows assigned and none missing; the truth on the assigned rows is the truth", (main.rows_assigned == 405).all() and (main.missing_pct == 0).all() and (main.truth_assigned == truth).all())
chk("rules as printed: V0 True, Vc True, V1 False, V2 True, P1, P2, P3 not judged", rules == dict(V0="True", Vc="True", V1="False", V2="True", P1="not judged", P2="not judged", P3="not judged"))
print("ALL OK" if ok else "NOT OK"); sys.exit(0 if ok else 1)
