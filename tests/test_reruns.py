"""Two analyses run again from this repository and compared with their saved results (marked slow: pytest -m slow).

Both were first run with numpy 2.5.3 and scikit-learn 1.9.1. The three-system experiment uses a cross-validation whose
folds depend on the version of numpy, so on other versions its numbers can differ from the saved ones.
"""
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.slow


def work_copy(tmp_path):
    for d in ("analyses", "eegharmbench"):
        shutil.copytree(ROOT / d, tmp_path / d)
    return tmp_path


def test_site_dependence_calibration_reproduces_its_first_datasets(tmp_path):
    w = work_copy(tmp_path)
    r = subprocess.run([sys.executable, str(w / "analyses/03_real_data/10_site_dependence_calibration.py"), str(w), "3", "A"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    new = pd.read_csv(w / "results/site_dependence_calibration/calibration_final_A_3.csv", keep_default_na=False)
    old = pd.read_csv(ROOT / "results/site_dependence_calibration/calibration_final_A_D_H_200.csv", keep_default_na=False)
    old = old[(old.des == "A") & (old.seed < 3)].reset_index(drop=True); new = new.sort_values(["cond", "seed"]).reset_index(drop=True); old = old.sort_values(["cond", "seed"]).reset_index(drop=True)
    assert len(new) == len(old) == 9 and list(new.verdict) == list(old.verdict)
    num = [c for c in new.columns if c not in ("des", "cond", "verdict")]
    assert np.allclose(new[num].astype(float).values, old[num].astype(float).values, rtol=1e-9, atol=1e-12)


def test_designed_confounding_on_three_systems_reproduces(tmp_path, monkeypatch):
    """The first three realizations of every level and mapping (reference BrainAmp) against the saved ones.

    The whole experiment takes about half an hour; three realizations per cell take about two minutes. The participants
    table of the dataset (age, sex) is not stored here: give its path in THREE_SYSTEM_PARTICIPANTS, or put
    participants.tsv at the root of the repository.
    """
    import os
    participants = pathlib.Path(os.environ.get("THREE_SYSTEM_PARTICIPANTS", ROOT / "participants.tsv"))
    if not participants.exists():
        pytest.skip("the participants table of the dataset of Epinat-Duclos et al. (2026) is needed (see the docstring)")
    w = work_copy(tmp_path); (w / "results/three_system_2").mkdir(parents=True)
    shutil.copy(ROOT / "results/three_system_2/three_system_features_134.csv", w / "results/three_system_2")
    script = w / "analyses/02_selection/22_designed_confounding_three_systems.py"; src = script.read_text(encoding="utf-8")
    head = src[:src.index('D = run("BA", "reference BrainAmp")')]            # everything up to the first call of run()
    monkeypatch.setattr(sys, "argv", [str(script), str(w), str(participants)])
    ns = {"__name__": "rerun"}; exec(compile(head, str(script), "exec"), ns)
    new = ns["run"]("BA", "reference BrainAmp", n_real=3)
    old = pd.read_csv(ROOT / "results/designed_confounding_three_systems/experiment_R_realizations.csv")
    key = ["ref", "lam", "mapping", "r"]; new = new.merge(old[key], on=key).sort_values(key).reset_index(drop=True)
    old = old.merge(new[key], on=key).sort_values(key).reset_index(drop=True)
    assert len(new) == len(old) >= 4 * 6 * 3 and list(new.columns) == list(old.columns)
    num = [c for c in new.columns if pd.api.types.is_numeric_dtype(old[c]) and c not in key]
    assert np.allclose(new[num].astype(float).values, old[num].astype(float).values, rtol=1e-9, atol=1e-12, equal_nan=True)
    other = [c for c in new.columns if c not in num and c not in key]
    assert new[other].fillna("").astype(str).equals(old[other].fillna("").astype(str))
