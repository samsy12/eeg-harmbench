# Provenance of the scripts

The analyses of the paper were run between August and December 2026, nearly all of them as cells of a notebook on Google
Colab. Each script under `analyses/` is one such cell (in one case three cells of one session), preceded by a
description; the scripts that were not cells are named below.

## What was changed

Lines that concern the environment, by five rules, and a small number of comments and messages (the three exceptions below):

1. the project folder on Google Drive, `"/content/drive/MyDrive/eeg_harmbench"`, became `EEG_HARMBENCH_ROOT`;
2. paths on the local disk of the Colab runtime, `"/content/..."`, became `EEG_HARMBENCH_SCRATCH + "/..."`;
3. `from google.colab import drive` (and `userdata`) became an import of the stand-ins in `eegharmbench.runtime`;
4. `importlib.util.find_spec("google.colab") is not None` became `on_colab()`;
5. `subprocess.run([sys.executable, "-m", "pip", "install", ...])` as a statement became `colab_pip_install(...)`.

On Colab, with the defaults, the five do what the cells did. Every other computing line and every message is as it ran.
So is every comment, including the header of a cell, which several times records a prediction or a rule fixed before
the run, with three exceptions made for readers:

* comments that only told the person running a cell to paste, send back or attach its output, or to paste the cell
  into Colab, were taken out, at 30 places in 23 scripts;
* in the messages that a script prints, the sentence or clause that told the person running it to paste, send back
  or attach something was taken out, in 68 lines of 27 scripts; no statement was removed, and the saved outputs
  under `results/` show the messages as they were printed (each script says in its description at how many places
  its comments and messages were shortened);
* in the first header line of `analyses/06_checks/01` and of `06_checks/03` the file name of a project note is given as
  "the note on that review", and in the opening notes of `06_checks/05` the name of one folder as
  "<folder of the check>"; a person's name, a role or a path of the folder in which a script was written was left out
  of one comment each in `02_selection/21`, `04_controls/08` and `06_checks/04` and of the opening notes of
  `06_checks/07` and `06_checks/12`.

No prediction, rule, threshold, number or computing line is among what was taken out or replaced.

## How that was checked

Before release, for every script that is a cell: the syntax tree of the cell as run, with the five rules applied to the tree, equals
the syntax tree of the script without its description and import line; and the comments are the same, in the same
order. A change of a number, a string, a comment or a dropped line fails that check. The three exceptions were made
after that check, by a list of exact replacements and of the lines of messages that change. Further checks require
that the changes to comments leave every other token and the syntax tree as they were, and that the changes to
messages leave every token that is neither a comment nor a string, and the syntax tree apart from the text of
strings, as they were.

## Scripts that were not notebook cells

* `analyses/02_selection/22_designed_confounding_three_systems.py` (28 Nov 2026)
* `analyses/03_real_data/10_site_dependence_calibration.py` (28 Nov 2026)
* `analyses/06_checks/05_three_systems_scored_without_the_reference_participants.py` (21 Dec 2026)
* `analyses/06_checks/06_gate_chance_rates.py` (22 Dec 2026)
* `analyses/06_checks/07_gate_second_dataset_sampling_error.py` (22 Dec 2026)
* `analyses/06_checks/08_gate_small_samples_participants_kept_whole.py` (22 Dec 2026)
* `analyses/06_checks/09_noise_floor_and_the_recording.py` (22 Dec 2026)
* `analyses/06_checks/10_noise_floor_and_state_from_the_seeds.py` (22 Dec 2026)
* `analyses/06_checks/11_seeding_and_state_more_names.py` (22 Dec 2026)
* `analyses/06_checks/12_tables_from_the_printed_output_of_the_sweep.py` (22 Dec 2026)

These were written and first run outside the notebook, on the day given. Where they read lines of earlier cells from the
notebook file, or files of the project folder, here they read the same lines from the scripts of this repository and the
same files from `results/`; their input and output paths are those of this repository, and nothing else differs.
`tests/test_reruns.py` runs the first two again and compares the numbers with the saved results. The others were run
again from this layout before release and gave their saved output again.
The scripts of `figures/src/` were written on 21 December 2026 and draw Figs. 1 to 4 from tables in `results/`. The
images of `figures/` are those they drew on Google Colab on 30 December 2026 (UTC) with the matplotlib 3.11.2 of PyPI;
run again from this layout on another machine with that matplotlib, they gave the same images, pixel for pixel.
"The analysis tool" in the notes of these scripts and in the first line of their saved outputs is the environment, outside
the notebook, in which they first ran.

One notebook cell held two cells, an analysis and a look-up of bibliographic records; only the analysis is here
(`analyses/02_selection/08_duplicate_realizations_sensitivity.py`).

## Words in the headers

The cells were run on Google Colab and what they printed was read before the next step, which is why a saved output
can hold a request to paste it. The headers of the cells of December 2026 number their checks R1 to R13 after a note
of the project folder on an outside review of the manuscript; each check is described in the header itself. "Cell N"
is the number of an analysis (table below). "Addendum N" is a dated entry of the project log; the entries that fix
plans are in `plans_fixed_beforehand/`. "v2.16" and the like are versions of the manuscript draft. "Code cell k of
EEG_harmonization.ipynb" is the k-th code cell of the notebook, counted from 0 (table below). "Registered" and
"pre-registered", in headers, in what scripts print and in the names of two scripts and three result files, refer to
plans written into the project log before an analysis was run, first of all the plan of 5 September 2026
(`plans_fixed_beforehand/`). No plan was deposited in a public registry; the paper says "prespecified".

## Cells and scripts

| Cell | In the notebook | Script | Environment edits |
|---|---|---|---|
| 1 | code cell 0 | `analyses/00_data/01_lemon_download.py` | 3 |
| 2 | code cell 1 | `analyses/00_data/02_lemon_features.py` | 3 |
| 3 | code cell 2 | `analyses/00_data/03_simulator_v1_pilot.py` | 3 |
| 6 | code cell 5 | `analyses/00_data/04_simulator_v1_full_cohort.py` | 3 |
| 45e | code cell 52 | `analyses/00_data/05_simulator_v2_run.py` | 8 |
| 46 | code cell 53 | `analyses/00_data/06_simulator_v2_assemble.py` | 5 |
| 47 | code cell 54 | `analyses/00_data/07_simulator_v3.py` | 7 |
| 21 | code cell 21 | `analyses/00_data/08_csu_download_and_features.py` | 3 |
| 68 | code cell 75 | `analyses/00_data/09_csu_header_check.py` | 0 |
| 38 | code cell 39 | `analyses/00_data/10_abide_thickness_table.py` | 3 |
| 79 | code cell 87 | `analyses/00_data/11_harmnqeeg_access_check.py` | 3 |
| 80 | code cell 90 | `analyses/00_data/12_harmnqeeg_download_and_inventory.py` | 6 |
| 95 | code cell 12 of the second notebook | `analyses/00_data/13_three_system_2_inventory.py` | 4 |
| 96 | code cell 13 of the second notebook | `analyses/00_data/14_three_system_2_metadata.py` | 5 |
| 87 | code cell 2 of the second notebook | `analyses/00_data/15_openbhb_design_inventory.py` | 4 |
| 5 | code cell 4 | `analyses/01_benchmark/01_metrics_and_combat_crosscheck.py` | 3 |
| 7 | code cell 6 | `analyses/01_benchmark/02_confounding_sweep_full_cohort.py` | 3 |
| 8 | code cell 7 | `analyses/01_benchmark/03_rank_agreement_robustness.py` | 3 |
| 22 | code cell 22 | `analyses/01_benchmark/04_three_system_ground_truth.py` | 3 |
| 78 | kept as a file | `analyses/01_benchmark/05_fig1_schematic.py` | 4 |
| 57 | code cell 64 | `analyses/02_selection/01_sweep_v1_five_generators.py` | 3 |
| 58 | code cell 65 | `analyses/02_selection/02_sweep_v1_abide_matched_fix.py` | 3 |
| 59 | code cell 66 | `analyses/02_selection/03_regret_and_overlap_first_analysis.py` | 2 |
| 61 | code cell 69 | `analyses/02_selection/04_sweep_v1_alpha_trait.py` | 3 |
| 71b | code cell 80 | `analyses/02_selection/05_combat_gam_full_confounding.py` | 2 |
| 72 | code cell 81 | `analyses/02_selection/06_regret_baselines_and_gam_replicate.py` | 3 |
| 73 | code cell 85 | `analyses/02_selection/07_deterministic_sweep_and_figS6.py` | 3 |
| 73c | code cell 84 | `analyses/02_selection/08_duplicate_realizations_sensitivity.py` | 2 |
| 76 | code cell 86 | `analyses/02_selection/09_selection_rule_sensitivity.py` | 3 |
| 77 | code cell 88 | `analyses/02_selection/10_additional_summary_tables.py` | 4 |
| 81 | code cell 94 | `analyses/02_selection/11_sweep_v3_with_nch.py` | 4 |
| 75 | code cell 91 | `analyses/02_selection/12_real_sites_designed_confounding_abide.py` | 5 |
| 85 | kept as a file | `analyses/02_selection/13_criteria_leakfree_conditional_placebo.py` | 4 |
| 86 | kept as a file | `analyses/02_selection/14_criteria_real_sites_eeg_and_placebo.py` | 4 |
| 88 | code cell 5 of the second notebook | `analyses/02_selection/15_more_methods_shrinkage_tails.py` | 5 |
| 89 | code cell 4 of the second notebook | `analyses/02_selection/16_placebo_more_sites_and_formula.py` | 4 |
| 90 | code cell 6 of the second notebook | `analyses/02_selection/17_criteria_new_sites_and_curvature.py` | 4 |
| 91 | code cell 7 of the second notebook | `analyses/02_selection/18_selection_without_shrinkage.py` | 4 |
| 92 | code cell 8 of the second notebook | `analyses/02_selection/19_selection_without_shrinkage_simulator.py` | 5 |
| 93 | code cell 9 of the second notebook | `analyses/02_selection/20_selection_without_shrinkage_real_sites.py` | 4 |
| 94 | code cell 11 of the second notebook | `analyses/02_selection/21_fig2_selection.py` | 3 |
| - | kept as a file | `analyses/02_selection/22_designed_confounding_three_systems.py` | adapted: 5 replacements |
| 30 | code cell 30 | `analyses/03_real_data/01_leakage_and_loso_simulation.py` | 3 |
| 39 | code cell 41 | `analyses/03_real_data/02_abide_audit.py` | 3 |
| 60b | code cell 68 | `analyses/03_real_data/03_abide_audit_bootstrap.py` | 2 |
| 63 | code cell 71 | `analyses/03_real_data/04_adhd200_audit.py` | 3 |
| 82 | code cell 93 | `analyses/03_real_data/05_harmnqeeg_registered_test.py` | 3 |
| 83 | code cell 95 | `analyses/03_real_data/06_registered_criterion_abide_adhd200.py` | 3 |
| 84 | code cell 96 | `analyses/03_real_data/07_mri_fold_scheme_and_per_site_check.py` | 3 |
| 67b | code cell 76 | `analyses/03_real_data/08_fig3_and_figS7.py` | 3 |
| 101 | kept as a file | `analyses/03_real_data/09_site_dependence_fig4_figS1.py` | 4 |
| - | kept as a file | `analyses/03_real_data/10_site_dependence_calibration.py` | adapted: 3 replacements |
| 48 | code cell 55 | `analyses/04_controls/01_nch_against_ground_truth.py` | 2 |
| 49 | code cell 56 | `analyses/04_controls/02_entanglement_test.py` | 1 |
| 50 | code cell 57 | `analyses/04_controls/03_nch_pure_controls.py` | 1 |
| 51 | code cell 58 | `analyses/04_controls/04_nch_inference_and_unseen_site.py` | 1 |
| 52-54 | code cell 59, code cell 60, code cell 61 | `analyses/04_controls/05_csu_nch_gate_and_support.py` | 10 |
| 98 | kept as a file | `analyses/04_controls/06_recomputation_from_saved_files.py` | 4 |
| 98b | kept as a file | `analyses/04_controls/07_recomputation_continued.py` | 3 |
| 100 | kept as a file | `analyses/04_controls/08_gate_and_two_controls.py` | 4 |
| 99 | kept as a file | `analyses/04_controls/09_three_system_2_analysis.py` | 2 |
| 26 | code cell 25 | `analyses/05_supplementary/01_null_label_inference.py` | 3 |
| 27 | code cell 26 | `analyses/05_supplementary/02_combat_gam_and_tangent_features.py` | 3 |
| 27b | code cell 27 | `analyses/05_supplementary/03_tangent_space.py` | 3 |
| 35 | code cell 35 | `analyses/05_supplementary/04_tangent_rpa_and_mixed_model.py` | 3 |
| 36b | code cell 37 | `analyses/05_supplementary/05_adversarial_confusion_loss.py` | 3 |
| 37 | code cell 38 | `analyses/05_supplementary/06_adversarial_strong_discriminator.py` | 3 |
| 32 | code cell 32 | `analyses/05_supplementary/07_figS2_figS4.py` | 3 |
| 42 | code cell 44 | `analyses/05_supplementary/08_overlap_weighting.py` | 3 |
| 43 | code cell 45 | `analyses/05_supplementary/09_overlap_weighting_diagnostics.py` | 3 |
| 44 | code cell 46 | `analyses/05_supplementary/10_overlap_weighting_abide.py` | 3 |
| 11b | code cell 11 | `analyses/05_supplementary/11_boas_features.py` | 4 |
| 12 | code cell 12 | `analyses/05_supplementary/12_boas_scale_and_sync.py` | 4 |
| 13 | code cell 13 | `analyses/05_supplementary/13_boas_railing_and_agreement.py` | 3 |
| 14 | code cell 14 | `analyses/05_supplementary/14_boas_highpass_before_mask.py` | 3 |
| 40 | code cell 42 | `analyses/05_supplementary/15_harmnqeeg_example_deposit_inventory.py` | 3 |
| 41 | code cell 43 | `analyses/05_supplementary/16_harmnqeeg_example_deposit_structure.py` | 3 |
| 102 | kept as a file | `analyses/06_checks/01_checks_on_the_simulator_tables.py` | 5 |
| 102b | kept as a file | `analyses/06_checks/02_nch_by_set_of_controls.py` | 5 |
| 103 | kept as a file | `analyses/06_checks/03_checks_on_the_open_datasets.py` | 4 |
| 104 | kept as a file | `analyses/06_checks/04_support_sweep_for_nch.py` | 4 |
| - | kept as a file | `analyses/06_checks/05_three_systems_scored_without_the_reference_participants.py` | adapted: 5 replacements |
| - | kept as a file | `analyses/06_checks/06_gate_chance_rates.py` | adapted: 0 replacements |
| - | kept as a file | `analyses/06_checks/07_gate_second_dataset_sampling_error.py` | adapted: 1 replacements |
| - | kept as a file | `analyses/06_checks/08_gate_small_samples_participants_kept_whole.py` | adapted: 2 replacements |
| - | kept as a file | `analyses/06_checks/09_noise_floor_and_the_recording.py` | adapted: 1 replacements |
| - | kept as a file | `analyses/06_checks/10_noise_floor_and_state_from_the_seeds.py` | adapted: 3 replacements |
| - | kept as a file | `analyses/06_checks/11_seeding_and_state_more_names.py` | adapted: 2 replacements |
| - | kept as a file | `analyses/06_checks/12_tables_from_the_printed_output_of_the_sweep.py` | adapted: 0 replacements |

## Cells that are not here

Cells that only explored a source, drew a figure that a later cell redrew, or were replaced by a later version of
themselves are not included. Cells 23 and 24 wrote the first version of the library; their content is
`eegharmbench/simulator/arrays.py` and `eegharmbench/metrics.py`.
