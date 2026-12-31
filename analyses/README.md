# The analyses

One script per analysis, as it ran. The number in a file name is its place in the order of its group; `docs/reproduce.md`
says what each group needs. Every script starts with what it computes and where the paper reports it.

## `00_data/` — Downloads, feature tables, simulated sites and inventories

| Script | What it does | In the paper |
|---|---|---|
| `01_lemon_download.py` | Download the LEMON preprocessed resting-state EEG | Methods, Base data |
| `02_lemon_features.py` | Feature extraction on the 19-channel 10-20 set, and the metadata table | Methods, Base data |
| `03_simulator_v1_pilot.py` | Site-effect simulator, version 1, on the first recordings | Section 1; Methods, Simulator |
| `04_simulator_v1_full_cohort.py` | Site-effect simulator, version 1, on the full cohort | Section 1; Methods, Simulator (version 1) |
| `05_simulator_v2_run.py` | Site-effect simulator, version 2: fixed per-recording seeds and control features | Methods, Simulator (the one number tabulated in version 2); Section 5 |
| `06_simulator_v2_assemble.py` | Version 2: repair of one truncated recording, the feature table, and first checks of the controls | Methods, Simulator; Section 5 |
| `07_simulator_v3.py` | Site-effect simulator, version 3: per-recording jitter of the measurement parameters | Methods, Simulator (version 3); Sections 2 and 5 |
| `08_csu_download_and_features.py` | CSU three-system EEG: download and features on the eight common channels | Section 1; Methods, Real EEG; Supplementary Fig. 1 |
| `09_csu_header_check.py` | CSU three-system EEG: sampling rates, channels and reference fields of the files | Methods, Real EEG |
| `10_abide_thickness_table.py` | ABIDE-I: FreeSurfer cortical thickness table | Methods, ABIDE and ADHD-200 |
| `11_harmnqeeg_access_check.py` | HarMNqEEG: is the multinational deposit reachable? | Supplementary Note 7 |
| `12_harmnqeeg_download_and_inventory.py` | HarMNqEEG: download and inventory, before any analysis | Methods, Multinational EEG; Supplementary Note 9 |
| `13_three_system_2_inventory.py` | Second three-system EEG dataset: access and inventory | Methods, Second three-system dataset; Supplementary Note 17 |
| `14_three_system_2_metadata.py` | Second three-system EEG dataset: metadata | Methods, Second three-system dataset; Supplementary Note 17 |
| `15_openbhb_design_inventory.py` | OpenBHB: design inventory only | Supplementary Note 11 |

## `01_benchmark/` — Section 1: ground truth against site-removal metrics

| Script | What it does | In the paper |
|---|---|---|
| `01_metrics_and_combat_crosscheck.py` | Metric suite, the Destroyer null, and ComBat checked against neuroCombat | Section 1; Methods, Metrics and Methods compared |
| `02_confounding_sweep_full_cohort.py` | Full cohort: metrics by confounding severity, with intervals | Sections 1 and 2 (mechanism at full confounding) |
| `03_rank_agreement_robustness.py` | Agreement between site-removal ranking and ground-truth ranking: seeds and permutation test | Section 2 |
| `04_three_system_ground_truth.py` | CSU three-system EEG: methods against within-subject ground truth, and the simulator's calibration | Section 1; Supplementary Fig. 1 |
| `05_fig1_schematic.py` | An earlier drawing of Fig. 1 (benchmark architecture) | Fig. 1 (earlier drawing) |

## `02_selection/` — Section 2 and Supplementary Notes 2, 8, 11-15, 18 and 20: selecting a harmonizer by site removal

| Script | What it does | In the paper |
|---|---|---|
| `01_sweep_v1_five_generators.py` | Version-1 sweep: five confounding generators, five levels, 100 seeds | Section 2; Fig. 2A; Supplementary Note 2 |
| `02_sweep_v1_abide_matched_fix.py` | Version-1 sweep: the ABIDE-matched generator recomputed | Section 2; Supplementary Note 2 |
| `03_regret_and_overlap_first_analysis.py` | Regret of selection by site removal, and overlap as its moderator (first analysis) | Section 2 |
| `04_sweep_v1_alpha_trait.py` | Version-1 sweep with a non-age confound: site assigned by individual alpha power | Section 2; Supplementary Note 2 |
| `05_combat_gam_full_confounding.py` | ComBat-GAM at full confounding | Section 2 (mechanism at full confounding); Methods, Methods compared |
| `06_regret_baselines_and_gam_replicate.py` | Regret baselines from the saved sweep, and a fixed-seed replicate with ComBat-GAM | Section 2; Supplementary Note 2 |
| `07_deterministic_sweep_and_figS6.py` | The six-method sweep with fixed seeds, 100 per level, with the alpha-trait generator; Supplementary Fig. 6 | Section 2; Supplementary Fig. 6; Supplementary Note 2 |
| `08_duplicate_realizations_sensitivity.py` | Sensitivity of the pooled statistics to identical realizations | Supplementary Note 2 |
| `09_selection_rule_sensitivity.py` | Does the result depend on how selection by site removal is defined? | Supplementary Note 2 |
| `10_additional_summary_tables.py` | Summary tables that the saved outputs did not yet hold | Section 2; Supplementary Note 2 |
| `11_sweep_v3_with_nch.py` | The confounding sweep on version-3 features, with negative-control harmonization among the candidates | Section 2; Fig. 2; Supplementary Note 2 |
| `12_real_sites_designed_confounding_abide.py` | Real scanners, designed confounding (ABIDE-I cortical thickness); Supplementary Fig. 5 | Section 2; Supplementary Note 8 (Supplementary Table S5); Supplementary Fig. 5 |
| `13_criteria_leakfree_conditional_placebo.py` | Can the site-removal criterion be repaired? Fold-wise fitting, covariates removed, and a placebo | Section 2; Supplementary Note 11 |
| `14_criteria_real_sites_eeg_and_placebo.py` | The four criteria on real site effects: ABIDE-I scanners and three EEG systems, with placebos | Section 2; Supplementary Note 11 |
| `15_more_methods_shrinkage_tails.py` | Five more candidate methods, scores below chance, and the tails of every criterion | Supplementary Notes 12 and 14 |
| `16_placebo_more_sites_and_formula.py` | The placebo in four more sites, with a prediction fixed before the run | Supplementary Note 13 (Supplementary Tables S21-S26) |
| `17_criteria_new_sites_and_curvature.py` | The new placebo sites under the criteria with covariates removed, and curvature | Supplementary Note 14 |
| `18_selection_without_shrinkage.py` | The criteria with covariates removed when no candidate is shrunk below chance | Supplementary Note 15 |
| `19_selection_without_shrinkage_simulator.py` | The same on the simulator | Supplementary Note 15 |
| `20_selection_without_shrinkage_real_sites.py` | The same on the real scanners and EEG systems | Supplementary Note 15 |
| `21_fig2_selection.py` | An earlier drawing of Fig. 2, and the values of the level blocks of the version-3 sweep | Fig. 2 (earlier drawing; values of the level blocks) |
| `22_designed_confounding_three_systems.py` | Designed confounding on three EEG systems, scored against the same participants on a reference system | Section 2; Supplementary Note 18 (Supplementary Tables S48, S49) |

## `03_real_data/` — Section 3 and Supplementary Notes 9, 10 and 19: pooled age models in real multi-site data

| Script | What it does | In the paper |
|---|---|---|
| `01_leakage_and_loso_simulation.py` | Leave-one-site-out age prediction in simulation, and harmonize-then-split leakage | Section 3; Fig. 3A, B |
| `02_abide_audit.py` | ABIDE-I: pooled age model against within-site and site-only references | Section 3; Fig. 3; Table 1; Supplementary Notes 2 and 10 |
| `03_abide_audit_bootstrap.py` | ABIDE-I: bootstrap intervals with grouped folds | Section 3; Supplementary Note 10 (Supplementary Table S9) |
| `04_adhd200_audit.py` | ADHD-200: the same audit on a second resource | Section 3; Supplementary Note 10 |
| `05_harmnqeeg_registered_test.py` | HarMNqEEG: the prespecified test and the exploratory decomposition | Section 3; Supplementary Note 9 |
| `06_registered_criterion_abide_adhd200.py` | ABIDE-I and ADHD-200: the prespecified criterion in years, and the prespecified secondary test | Section 3; Supplementary Note 9 |
| `07_mri_fold_scheme_and_per_site_check.py` | MRI analyses: fold assignment and per-site values | Supplementary Note 10 (Supplementary Table S9) |
| `08_fig3_and_figS7.py` | Supplementary Fig. 7, and an earlier drawing of Fig. 3 | Supplementary Fig. 7; Fig. 3 (earlier drawing) |
| `09_site_dependence_fig4_figS1.py` | Dependence of pooled predictions on site at fixed covariates; Supplementary Fig. 1 and the values of Fig. 4 | Section 3; Supplementary Note 19 (Supplementary Tables S50-S52); Supplementary Fig. 1; Fig. 4 (values) |
| `10_site_dependence_calibration.py` | Calibration of the site-dependence measure on synthetic designs | Supplementary Note 19 |

## `04_controls/` — Section 5 and Supplementary Notes 6 and 17: measurement-only controls

| Script | What it does | In the paper |
|---|---|---|
| `01_nch_against_ground_truth.py` | Negative-control harmonization against ground truth | Section 5; Supplementary Fig. 7 |
| `02_entanglement_test.py` | Which controls are entangled with biology? | Section 5; Fig. 4A; Methods, Gates for the controls |
| `03_nch_pure_controls.py` | NCH with the three controls that pass the gate | Section 5; Table 1 |
| `04_nch_inference_and_unseen_site.py` | NCH: inference calibration and an unseen site | Section 5; Table 1 |
| `05_csu_nch_gate_and_support.py` | CSU three-system EEG: NCH on real devices, the gate, the support ratio; the gate on ABIDE-I image-quality metrics | Section 5; Fig. 4B; Supplementary Note 6 |
| `06_recomputation_from_saved_files.py` | Recomputation of the three-system numbers and of the feature pipeline from the saved files | Sections 1 and 5; Fig. 4B; Supplementary Fig. 1 |
| `07_recomputation_continued.py` | Recomputation, continued: saved tables, matched three-site designs, numpy versions | Section 1; Supplementary Fig. 1C; Supplementary Note 10 |
| `08_gate_and_two_controls.py` | The entanglement gate on the saved version-3 table, and NCH with single controls | Section 5; Fig. 4A; Methods, Gates for the controls |
| `09_three_system_2_analysis.py` | Second three-system dataset: features, and six predictions fixed beforehand | Sections 1 and 5; Supplementary Note 17 (Supplementary Tables S45-S47) |

## `05_supplementary/` — Supplementary Notes 3, 4, 5 and 7

| Script | What it does | In the paper |
|---|---|---|
| `01_null_label_inference.py` | Inference calibration under label-site imbalance | Table 1; Supplementary Note 3; Supplementary Fig. 4 |
| `02_combat_gam_and_tangent_features.py` | ComBat-GAM baseline (neuroHarmonize) and tangent-space features | Supplementary Note 5 |
| `03_tangent_space.py` | Tangent-space branch | Supplementary Note 5; Supplementary Fig. 2 |
| `04_tangent_rpa_and_mixed_model.py` | Riemannian Procrustes steps on tangent features; a mixed model in the inference experiment | Supplementary Notes 3 and 5; Table 1 |
| `05_adversarial_confusion_loss.py` | Adversarial harmonization with a confusion loss; Supplementary Fig. 3 | Supplementary Note 5; Supplementary Fig. 3 |
| `06_adversarial_strong_discriminator.py` | Adversarial harmonization: stronger discriminator and a probe of the bottleneck | Supplementary Note 5 |
| `07_figS2_figS4.py` | Supplementary Figs 2 and 4 | Supplementary Figs 2 and 4 |
| `08_overlap_weighting.py` | Overlap weighting against ground truth | Supplementary Note 4; Table 1 |
| `09_overlap_weighting_diagnostics.py` | Overlap weighting: effective sample size, balance and variants | Supplementary Note 4 |
| `10_overlap_weighting_abide.py` | Overlap weighting on ABIDE-I | Supplementary Note 4; Table 1 |
| `11_boas_features.py` | BOAS sleep dataset: per-stage features on headband and polysomnography | Supplementary Note 7 |
| `12_boas_scale_and_sync.py` | BOAS: scale, synchrony and gain-invariant features | Supplementary Note 7 |
| `13_boas_railing_and_agreement.py` | BOAS: fraction of railed samples and agreement on clean epochs | Supplementary Note 7 |
| `14_boas_highpass_before_mask.py` | BOAS: the diagnostic with the high-pass before the quality mask | Supplementary Note 7 |
| `15_harmnqeeg_example_deposit_inventory.py` | HarMNqEEG example deposit: inventory | Supplementary Note 7 |
| `16_harmnqeeg_example_deposit_structure.py` | HarMNqEEG example deposit: structure of the files | Supplementary Note 7 |

## `06_checks/` — Supplementary Notes 21 and 22: the checks of December 2026 (tied ages, signed and paired statistics, other references, the support of the controls, the support sweep, the gate in small samples)

| Script | What it does | In the paper |
|---|---|---|
| `01_checks_on_the_simulator_tables.py` | Checks on the simulator's tables: what the selected data keep, chance levels, tied ages, leave-one-site-out over assignments, support of the controls | Supplementary Note 21 (Supplementary Tables S53-S55 and S59-S62); Sections 2, 3 and 5; Fig. 2; Fig. 3A, B; Fig. 4A |
| `02_nch_by_set_of_controls.py` | Negative-control harmonization by set of controls, with the support ratio applied as a screen | Supplementary Note 21 (Supplementary Tables S60-S62); Section 5 |
| `03_checks_on_the_open_datasets.py` | Checks on the open datasets: the pooled models' error inside sites, and the experiment with real scanners under other references | Supplementary Note 21 (Supplementary Tables S56, S58 and S62); Sections 2 and 3; Fig. 2C |
| `04_support_sweep_for_nch.py` | Support sweep for negative-control harmonization: the version-3 simulator run again in eleven settings | Supplementary Note 22 (Supplementary Tables S63-S66 and S68); Section 5; Methods, Support sweep for NCH |
| `05_three_systems_scored_without_the_reference_participants.py` | Designed confounding on three EEG systems, scored again: paired with a random choice, and without the participants on the reference system | Supplementary Note 21 (Supplementary Table S57); Supplementary Note 18 |
| `06_gate_chance_rates.py` | How often a control unrelated to biology reaches the gate's limit, by number of recordings | Supplementary Note 22 (Supplementary Table S67); Methods, Gates for the controls |
| `07_gate_second_dataset_sampling_error.py` | The gate values of the second three-system dataset, found again from the saved table, with their sampling error | Supplementary Note 22; Supplementary Note 17 |
| `08_gate_small_samples_participants_kept_whole.py` | The gate in the two three-system datasets with each participant's recordings kept together | Supplementary Note 22 (Supplementary Table S67); Methods, Gates for the controls; Supplementary Note 17 |
| `09_noise_floor_and_the_recording.py` | Does anything of a recording reach the simulated noise floor? | Supplementary Note 22 |
| `10_noise_floor_and_state_from_the_seeds.py` | The relation of the simulated noise floor to the state, from the seeds alone | Supplementary Note 22 |
| `11_seeding_and_state_more_names.py` | The seeding and the state, on more synthetic names | Supplementary Note 22 |
| `12_tables_from_the_printed_output_of_the_sweep.py` | The tables of the support sweep, read out of its printed output | Supplementary Note 22 (Supplementary Tables S63-S66 and S68) |
