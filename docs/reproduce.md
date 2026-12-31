# Reproducing the analyses

## What can be reproduced, and how exactly

* The **library** runs anywhere (`pip install -e .`, `pytest`).
* The **analysis scripts** are the runs of the paper. They ran between August and December 2026, nearly all on Google Colab,
  and have not been run again from this repository, with these exceptions: `analyses/03_real_data/10` and
  `analyses/02_selection/22`, which `pytest -m slow` runs and compares with their saved results; the scripts `05` to `12`
  of `analyses/06_checks/` and the four scripts of `figures/src/`, which were run again from this layout before release
  (the checks gave their saved output again, apart from the lines that state a duration; the figure scripts gave the
  images of the paper).
* **Version 1 of the simulator cannot be regenerated bit for bit.** Its per-recording seeds came from Python's built-in
  `hash`, which differs between sessions. Its noise is fixed by the feature table `features/lemon_sim/features_sim.csv`,
  from which every analysis of Sections 1-4 starts. Version 3 uses seeds that do not depend on the session.
* Results that involve a cross-validation with groups of equal size can depend on the version of numpy, because the
  assignment of folds does (scikit-learn's `GroupKFold`). The versions below are those of the runs.

## Environment

`requirements.txt` lists the versions recorded for the runs of November 2026 (Python 3.13.18; numpy 2.4.6, scipy
1.16.3, pandas 2.2.3, scikit-learn 1.6.1, matplotlib 3.10.0, statsmodels 0.15.0, mne 1.13.2, fooof 1.1.0). The versions
of the runs of August and September 2026 were not recorded. All analyses ran on CPU.

## Layout of the project folder

The scripts read and write below one project folder, `EEG_HARMBENCH_ROOT`:

```
$EEG_HARMBENCH_ROOT/
    data/                     downloads (LEMON, CSU, ABIDE-I, ADHD-200, HarMNqEEG, ...), written by the scripts of 00_data
    features/                 feature tables (lemon/, lemon_sim/, lemon_sim_v2/, lemon_sim_v3/, csu/, abide/, ...)
    release/eeg-harmbench/    this repository: the scripts write to its results/ and figures/
```

On Google Colab the default is the folder of the original runs on Google Drive. Elsewhere:

```bash
export EEG_HARMBENCH_ROOT=/path/to/project          # where data/ and features/ will live
export EEG_HARMBENCH_SCRATCH=/path/to/scratch       # local disk for downloads and intermediate files (Colab: /content)
mkdir -p "$EEG_HARMBENCH_ROOT/release" "$EEG_HARMBENCH_SCRATCH"
ln -s "$(pwd)" "$EEG_HARMBENCH_ROOT/release/eeg-harmbench"      # from the root of this repository
pip install -r requirements.txt && pip install -e .
python analyses/00_data/01_lemon_download.py
```

Three scripts write their tables to a folder under `EEG_HARMBENCH_SCRATCH` and not to `results/`: `04_controls/09`,
`04_controls/08` and `03_real_data/09` (their tables are in `results/three_system_2/`, `results/gate_and_two_controls/`
and `results/site_dependence/`). Two take the root of this repository as their first argument: `03_real_data/10` and
`02_selection/22`.

## Order

Within a group the scripts are numbered in the order in which they ran. Between groups:

1. `00_data/` first. `01`-`04` give the feature table of version 1; `05`-`07` versions 2 and 3; `08`-`15` the other
   datasets. `11`, `12` and the two HarMNqEEG scripts of `05_supplementary/` need a Synapse access token in the
   environment variable `SYNAPSE_AUTH_TOKEN` (`SYNAPSE_TOKEN` for the two older ones).
2. `01_benchmark/` needs the version-1 table and the CSU features.
3. `02_selection/` needs the version-1 and version-3 tables, the ABIDE-I table, and from `14` on (except `19`) the
   HarMNqEEG deposit. Scripts `13`-`20` are resumable and long: where the time of a run was recorded, it was between
   half an hour and three and a half hours on Colab.
4. `03_real_data/` needs ABIDE-I, ADHD-200 (`04` downloads it) and HarMNqEEG.
5. `04_controls/` needs the version-3 table, the CSU recordings and the second three-system dataset (`09` downloads it).
6. `05_supplementary/` needs the version-1 table; `11`-`14` stream the BOAS dataset.
7. `06_checks/`: `01` and `02` need the version-1 and version-3 tables and the saved sweeps in `results/`; `03` the ABIDE-I
   and ADHD-200 tables and the held-out predictions that `03_real_data/05` saved; `04` downloads the LEMON recordings
   again (about 12 GB). `05` to `12` take the root of this repository as their argument and need nothing else
   (`05` also the participants table of the second three-system dataset; `09` and `10` need `mne` and `fooof`).

## Figures 1 to 4

```bash
python figures/src/fig1_benchmark_schematic.py --out fig1_benchmark_schematic.png
python figures/src/fig2_selection.py --out fig2_selection.png
python figures/src/fig3_loso_and_decomposition.py --out fig3_loso_and_decomposition.png
python figures/src/fig4_candidate_controls.py --out fig4_candidate_controls.png
```

Each reads tables of `results/` (named at the top of the script) and writes the image and, beside it, the numbers it
drew. The four images of `figures/` were drawn on Google Colab on 30 December 2026 (UTC) with the matplotlib 3.11.2 of
PyPI (Python 3.13.18, numpy 2.4.6, pandas 2.2.3, Pillow 13.0.0, FreeType 2.14.3). Run again on another machine with
that matplotlib (numpy 2.5.3, pandas 3.0.5), the scripts gave the same images, pixel for pixel, and the same tables of
plotted values, byte for byte. `requirements.txt` names matplotlib 3.10.0, the version of the runs of November 2026,
with which supplementary figures were drawn. With that version (FreeType 2.6.1) the four scripts gave the same tables
of plotted values, byte for byte, and the same layout; the letters are rendered differently, so that 7% and 9% of the
pixels of Figs. 1 and 4 differ, and Figs. 2 and 3 come out 11 pixels narrower and 1 pixel wider.

`docs/paper_to_code.md` gives the scripts behind each figure and table; each script names the files it writes in its
first lines, and `results/README.md` lists the files the Supplementary Material cites with their scripts.

## The scripts as records

The scripts are kept as they ran, so they read like a laboratory notebook: a header says what the analysis is for and,
where predictions or rules were fixed beforehand, states them; messages address the person running the cell.
`docs/provenance.md` explains the few recurring words.
