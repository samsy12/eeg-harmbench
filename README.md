# EEG-HarmBench

Code, result tables and figures of

> S. Bhattacharya, K. Kriukova and D. Duncan. *Ground-truth evaluation reveals failure modes and identifiability
> limits in multi-site harmonization.* Manuscript submitted for publication, 2026.

EEG-HarmBench is a ground-truth benchmark for multi-site harmonization. It applies parameterized site effects
(reference, gain, filter corners, sampling rate, recording length, noise floors, line noise, bad channels) to the
signal of a single-site resting-state EEG cohort. Every subject then exists at every simulated site, so the error of
a harmonization method against the truth can be computed exactly, next to the site-removal metrics the field uses.
The paper applies the benchmark to the question of what site removal can show, and carries the tests over to public
MRI and EEG resources.

## What is here

| Path | Content |
|---|---|
| `eegharmbench/` | The library: site-effect simulator, metric suites with the Destroyer null, harmonization methods, the site-removal criterion, and the measure of site dependence. |
| `analyses/` | The analyses of the paper as they were run: 89 scripts in seven groups that follow the paper's sections (index in `analyses/README.md`). |
| `figures/` | The figures of the paper, with the scripts and the plotted values of Figs. 1 to 4 (`figures/README.md` names the script behind each). |
| `results/` | Result tables (`results/README.md`). |
| `features/` | The feature table of version 1 of the simulator, from which the analyses of Sections 1 to 4 start (`docs/reproduce.md`). |
| `supplementary_data/` | Supplementary Data 1 of the paper: the eighteen larger Supplementary Tables, as a workbook with one sheet per table and as comma-separated files. |
| `plans_fixed_beforehand/` | The dated entries of the project log that fixed analysis plans before the data were opened or the analysis was run. |
| `docs/` | Map from the paper to the code, how to reproduce, data sources, provenance of the scripts. |
| `tests/` | Unit and regression tests of the library. |
| `examples/` | A quick start on synthetic signals. |
| `MANIFEST.sha256` | SHA-256 of every file (`sha256sum -c MANIFEST.sha256`). `.gitattributes` tells git not to convert line endings, so the check holds for a clone as for a download. |

## Quick start

```bash
pip install -e .            # numpy, scipy, pandas, scikit-learn
python examples/quickstart.py
pytest                      # the tests of the library
```

The quick start corrupts synthetic recordings into four sites and scores four treatments twice: by how well the site
can still be decoded, and against the truth.

```python
import numpy as np
from eegharmbench import metrics, harmonizers, selection

H = harmonizers.combat(X, site)                 # X: recordings x features, site: one label per row
selection.site_acc(H, site, subject)            # the site-removal criterion (lower = "better harmonized")
metrics.single_cohort(H, truth, site, subject)  # the same data against ground truth
metrics.destroyer(X)                            # the null that every site-removal metric rewards
```

The simulator of the paper works on `mne` recordings and needs two further packages
(`pip install -e ".[eeg]"`): `eegharmbench.simulator.v1` and `eegharmbench.simulator.v3`.

## Reproducing the paper

`docs/paper_to_code.md` lists, for every figure, table and Supplementary Note, the script that produced it.
`docs/reproduce.md` gives the environment, the layout of the data folder and the order of the scripts.
No third-party recordings or images are stored here; `docs/data_sources.md` gives the address and terms of each dataset
and says which files of this repository derive from them.

The scripts under `analyses/` are the code as it ran, nearly all of it as cells of a notebook on Google Colab
(`docs/provenance.md` names the scripts that were not cells). Each starts with a short description and is otherwise
unchanged, except for the lines that concern the environment (where the data are, Colab's Drive, package installs)
and for sentences about handing back a run's output, which were taken out of comments and messages; `docs/provenance.md`
states the rules and how they were checked. Headers written before a run are kept, because several of them record predictions and rules fixed in
advance, and none of those was touched. The library holds the same definitions
as the scripts, and `tests/test_library_matches_analyses.py` checks that they have not drifted apart.

## Citing

Please cite the paper above; `CITATION.cff` has the details for this repository.

## Licence

Code: MIT (`LICENSE`). Result tables, feature table, figures and documentation: Creative Commons Attribution 4.0 International
(`LICENSE-CC-BY-4.0.md`). Datasets of others keep their own terms (`docs/data_sources.md`).
