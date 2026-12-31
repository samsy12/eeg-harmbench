# Data sources

All sources are public. None of their recordings, images or participant tables is stored in this repository; the
scripts of `analyses/00_data/` download them. Use of each dataset is subject to the terms of its source.

| Dataset | Used for | Where | Reference |
|---|---|---|---|
| LEMON, preprocessed resting-state EEG (203 adults, eyes closed and open) | base cohort of the simulator | https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/ | Babayan, A. et al. (2019). A mind-brain-body dataset of MRI, EEG, cognition, emotion, and peripheral physiology in young and old adults. *Scientific Data*, 6, 180308. doi:10.1038/sdata.2018.308 |
| ABIDE-I, FreeSurfer 5.1 cortical thickness and phenotypic file | pooled age models across real sites; designed confounding on real scanners | `s3://fcp-indi/data/Projects/ABIDE_Initiative` (FreeSurfer outputs in `Outputs/freesurfer/5.1`) | Di Martino, A. et al. (2014). The autism brain imaging data exchange: towards a large-scale evaluation of the intrinsic brain architecture in autism. *Molecular Psychiatry*, 19(6), 659-667. doi:10.1038/mp.2013.78 |
| ADHD-200, FreeSurfer cortical thickness and phenotypic files | the same analysis on a second resource | `s3://fcp-indi/data/Projects/ADHD200` (FreeSurfer outputs in `Outputs/fmriprep/freesurfer`) | ADHD-200 Consortium (2012). The ADHD-200 Consortium: a model to advance the translational potential of neuroimaging in clinical neuroscience. *Frontiers in Systems Neuroscience*, 6, 62. doi:10.3389/fnsys.2012.00062 |
| HarMNqEEG, multinational EEG cross-spectra (14 studies) | the prespecified test in EEG; placebo sites | Synapse, syn26712693 (a free Synapse account is required) | Li, M. et al. (2022). Harmonized-multinational qEEG norms (HarMNqEEG). *NeuroImage*, 256, 119190. doi:10.1016/j.neuroimage.2022.119190 |
| CSU 2011-12, the same participants on three EEG systems | real device effects against within-subject truth | https://www.cs.colostate.edu/eeg/main/data/2011-12_BCI_at_CSU | Colorado State University Brain-Computer Interfaces Laboratory (2012). 2011-12 BCI at CSU [dataset] |
| Second three-system EEG dataset (BrainAmp, LiveAmp, EPOC Flex) | six predictions fixed beforehand; designed confounding on three systems | Zenodo, https://doi.org/10.5281/zenodo.15698441 (CC BY 4.0) | Epinat-Duclos, J. et al. (2026). Evaluating portable EEG: a comparison between two wireless systems (EPOC Flex and LiveAmp) and the wired BrainAmp system. *PeerJ*, 14, e20416. doi:10.7717/peerj.20416 |
| BOAS, Bitbrain Open Access Sleep dataset | an attempted validation (Supplementary Note 7) | OpenNeuro, ds005555 | see Supplementary Note 7 |
| OpenBHB, participant table only | description of a design (Supplementary Note 11) | see the script `analyses/00_data/15_openbhb_design_inventory.py` | see Supplementary Note 11 |

## What this repository holds that derives from these sources

* Result tables with summary numbers: one row per method, design, site or study, or per subsample or realization of a
  design. No table of `results/` other than those named below holds a row per participant or per recording.
* `features/lemon_sim/features_sim.csv`, the feature table of version 1 of the simulator: one row per participant of
  LEMON, state and simulated site (2,025 rows), with the 134 features of the simulated recording, the participant's
  code in LEMON, and age (the midpoint of the five-year bin) and sex as LEMON's public participant table gives them.
  It is here because version 1 cannot be generated again bit for bit (`docs/reproduce.md`). The page of the dataset at
  the International Neuroimaging Data-sharing Initiative names the Open Data Commons Public Domain Dedication and
  License 1.0 as its data sharing licence; the data descriptor asks users not to identify participants. Cite Babayan
  et al. (2019) when using this file.
* `results/three_system_2/`: features that we computed from the recordings of the second three-system dataset, one row
  per participant, system, state and window, and one table that sets our alpha difference beside the value in the
  authors' own table. That dataset is shared under CC BY 4.0; cite Epinat-Duclos et al. (2026) when using these files.
* `results/gate_in_small_samples/`: two files hold the names of LEMON's recordings (the participants' codes with the
  state), which the simulator turns into seeds; they hold no measurement of a recording.

Not here: `csu_features.csv` and `csu_controls_features.csv`, with one row per recording of the CSU 2011-12 dataset.
The public page of that dataset names no licence, so the two tables are not passed on; `results/README.md` names the
scripts that write them from the public recordings.
