# The result tables

The tables that the scripts wrote to `results/` during the runs are in this folder, under the names that the scripts and the
Supplementary Material use (`CITED_FILES.txt` lists the names that the Supplementary Material cites; the table at the
end of this page names the script that writes each). The tables of the later analyses are in a folder each:

| Folder | Written by | Files |
|---|---|---|
| `results/three_system_2/` | `analyses/04_controls/09_three_system_2_analysis.py` | `alpha_difference_ours_and_authors.csv`, `alpha_rank_agreement_by_channel.csv`, `cell99_output.txt`, `cell99_summary.json`, `eyes_closed_effect_by_correction.csv`, `measures_eyes_closed_14-60_s_134.csv`, `measures_eyes_closed_2-60_s_134.csv`, `measures_eyes_open_14-60_s_134.csv`, `measures_eyes_open_2-60s_134.csv`, `measures_eyes_open_2-60s_41.csv`, `pairs_same_day_and_days_apart.csv`, `shifts_against_brainamp.csv`, `three_system_features_134.csv`, `three_system_features_41_and_controls.csv` |
| `results/gate_and_two_controls/` | `analyses/04_controls/08_gate_and_two_controls.py` | `cell100_output.txt`, `cell100_summary.json`, `gate_first_step_version3.csv`, `gate_within_site_sex_and_true_exponent.csv`, `nch_two_controls_beside_three_by_design.csv`, `nch_two_controls_beside_three_means.csv` |
| `results/site_dependence/` | `analyses/03_real_data/09_site_dependence_fig4_figS1.py` | `cell101_output.txt`, `cell101_summary.json`, `fig5_values_drawn.csv`, `figS1_panelC_simulated_designs_drawn.csv`, `sim_shares_three_sites.csv`, `site_pull_by_site_abidei.csv`, `site_pull_by_site_adhd200.csv`, `site_pull_by_site_harmnqeeg.csv` |
| `results/designed_confounding_three_systems/` | `analyses/02_selection/22_designed_confounding_three_systems.py` | `experiment_R_output.txt`, `experiment_R_realizations.csv`, `experiment_R_summary.json` |
| `results/site_dependence_calibration/` | `analyses/03_real_data/10_site_dependence_calibration.py` | `calibration_final_A_D_H_200.csv`, `calibration_final_I_200.csv`, `calibration_final_output_200.txt`, `calibration_final_output_200_design_I.txt` |
| `results/designed_confounding_three_systems/` | `analyses/06_checks/05_three_systems_scored_without_the_reference_participants.py` | `check_R_review.json`, `check_R_review_output.txt` |
| `results/checks_on_the_simulator_tables/` | `analyses/06_checks/01_checks_on_the_simulator_tables.py` | `cell102_R1_v1_per_assignment.csv`, `cell102_R1_v3_per_assignment.csv`, `cell102_R2_balanced_accuracy.csv`, `cell102_R4_tie_orders.csv`, `cell102_R5_loso.csv`, `cell102_R6_gate_by_site.csv`, `cell102_R6_support.csv`, `cell102_R9_offsets.csv`, `cell102_output.txt`, `cell102_summary.json` |
| `results/nch_by_set_of_controls/` | `analyses/06_checks/02_nch_by_set_of_controls.py` | `cell102_R6_gate_by_site.csv`, `cell102_R6_support.csv`, `cell102b_S_nch_by_control_set.csv`, `cell102b_output.txt`, `cell102b_summary.json` |
| `results/checks_on_the_open_datasets/` | `analyses/06_checks/03_checks_on_the_open_datasets.py` | `cell103_R10_abide_by_assignment.csv`, `cell103_R10_abide_by_site.csv`, `cell103_R10_adhd_by_assignment.csv`, `cell103_R10_adhd_by_site.csv`, `cell103_R12_per_subsample.csv`, `cell103_output.txt`, `cell103_summary.json` |
| `results/support_sweep_for_nch/` | `analyses/06_checks/04_support_sweep_for_nch.py` | `cell104_printed_output.txt` |
| `results/support_sweep_for_nch/` | `analyses/06_checks/12_tables_from_the_printed_output_of_the_sweep.py` | `cell104_by_rules.csv`, `cell104_corrections.csv`, `cell104_parsed.json`, `cell104_screens.csv`, `cell104_straightness.csv` |
| `results/gate_in_small_samples/` | `analyses/06_checks/06_gate_chance_rates.py (and 07 to 11)` | `floor_independent_of_recording_output.txt`, `gate_null_rates_output.txt`, `gate_sampling_second_dataset_output.txt`, `gate_small_samples_participantwise_output.txt`, `seeding_and_state_more_names_output.txt`, `state_part_from_the_seeds_output.txt`, `state_part_from_the_seeds_rows.csv`, `lemon_recordings_listed_by_an_earlier_run.txt` |
| `results/figure_values/` | `analyses/02_selection/21_fig2_selection.py` | `fig2_v3_values_run2.csv` |

`three_system_2/` holds features that we computed from the recordings of Epinat-Duclos et al. (2026; Zenodo,
https://doi.org/10.5281/zenodo.15698441, CC BY 4.0), one row per participant, system, state and window; one file sets our
alpha difference beside the value in the authors' own table. The files `*_output.txt` are what the scripts printed. In
`gate_in_small_samples/` a first line in parentheses, added when the output was saved, gives the day of the run, and in
`floor_independent_of_recording_output.txt` a last line in parentheses gives the largest differences at more digits
than the script prints.
`support_sweep_for_nch/` holds the output of the sweep as it was printed and the tables read out of it (`analyses/06_checks/12`):
their values have the digits that were printed. `gate_in_small_samples/lemon_recordings_listed_by_an_earlier_run.txt` is
the list of recording names that `analyses/06_checks/10` reads. `figure_values/` holds the values that an earlier drawing
of Fig. 2 wrote and that the figure of the paper reads for one panel.

Supplementary Data 1 of the paper (the eighteen larger Supplementary Tables) is in `supplementary_data/`: the workbook,
and the same tables as comma-separated files, one per panel.

## Tables of the runs that are not in this repository

`csu_features.csv` and `csu_controls_features.csv` hold one row per recording of the CSU 2011-12 dataset (the features; the
features with the two candidate controls). The public page of that dataset names no licence, so the two tables are not
passed on here. `analyses/00_data/08_csu_download_and_features.py` writes the first from the public recordings, and
`analyses/04_controls/05_csu_nch_gate_and_support.py` and `analyses/04_controls/06_recomputation_from_saved_files.py`
write the second; the numbers computed from them are in `tier2_results.csv` and `csu_nch_results.csv`.

## Files that the Supplementary Material cites, and the script that writes each

| File | Written by |
|---|---|
| `abide_audit.csv` | `analyses/03_real_data/02_abide_audit.py` |
| `abide_audit_boot.csv` | `analyses/03_real_data/03_abide_audit_bootstrap.py` |
| `adhd200_audit_boot.csv` | `analyses/03_real_data/04_adhd200_audit.py` |
| `closeout_v215_B_best_error.csv` | `analyses/02_selection/10_additional_summary_tables.py` |
| `closeout_v215_E_version3_six_methods.csv` | `analyses/02_selection/10_additional_summary_tables.py` |
| `criteria_v3_age.csv` | `analyses/02_selection/13_criteria_leakfree_conditional_placebo.py`<br>`analyses/02_selection/15_more_methods_shrinkage_tails.py`<br>`analyses/02_selection/19_selection_without_shrinkage_simulator.py`<br>`analyses/02_selection/21_fig2_selection.py` |
| `criteria_v3_alpha.csv` | `analyses/02_selection/13_criteria_leakfree_conditional_placebo.py`<br>`analyses/02_selection/15_more_methods_shrinkage_tails.py`<br>`analyses/02_selection/19_selection_without_shrinkage_simulator.py` |
| `criteria_v3_placebo_age.csv` | `analyses/02_selection/13_criteria_leakfree_conditional_placebo.py`<br>`analyses/02_selection/15_more_methods_shrinkage_tails.py`<br>`analyses/02_selection/16_placebo_more_sites_and_formula.py`<br>`analyses/02_selection/19_selection_without_shrinkage_simulator.py`<br>`analyses/02_selection/21_fig2_selection.py` |
| `criteria_v3_placebo_alpha.csv` | `analyses/02_selection/13_criteria_leakfree_conditional_placebo.py`<br>`analyses/02_selection/15_more_methods_shrinkage_tails.py`<br>`analyses/02_selection/19_selection_without_shrinkage_simulator.py` |
| `criteria_v3_verdicts.json` | `analyses/00_data/10_abide_thickness_table.py`<br>`analyses/02_selection/13_criteria_leakfree_conditional_placebo.py`<br>`analyses/03_real_data/04_adhd200_audit.py` |
| `formula_nyu_restricted.csv` | `analyses/02_selection/17_criteria_new_sites_and_curvature.py` |
| `harmnqeeg_h1_bootstrap_primary.csv` | `analyses/03_real_data/05_harmnqeeg_registered_test.py` |
| `harmnqeeg_h1_per_site_primary.csv` | `analyses/03_real_data/05_harmnqeeg_registered_test.py` |
| `harmnqeeg_h1_per_site_s1.csv` | `analyses/03_real_data/05_harmnqeeg_registered_test.py` |
| `harmnqeeg_h1_per_site_s2.csv` | `analyses/03_real_data/05_harmnqeeg_registered_test.py` |
| `harmnqeeg_h1_results.json` | `analyses/00_data/10_abide_thickness_table.py`<br>`analyses/03_real_data/04_adhd200_audit.py` |
| `methods11_summary_ties.csv` | `analyses/02_selection/15_more_methods_shrinkage_tails.py`<br>`analyses/02_selection/19_selection_without_shrinkage_simulator.py` |
| `methods11_verdicts.json` | `analyses/00_data/10_abide_thickness_table.py`<br>`analyses/02_selection/15_more_methods_shrinkage_tails.py`<br>`analyses/03_real_data/04_adhd200_audit.py` |
| `mri_fold_scheme_check.json` | `analyses/00_data/10_abide_thickness_table.py`<br>`analyses/03_real_data/04_adhd200_audit.py`<br>`analyses/03_real_data/07_mri_fold_scheme_and_per_site_check.py` |
| `openbhb_design.json` | `analyses/00_data/10_abide_thickness_table.py`<br>`analyses/00_data/15_openbhb_design_inventory.py`<br>`analyses/03_real_data/04_adhd200_audit.py` |
| `openbhb_design_by_site.csv` | `analyses/00_data/15_openbhb_design_inventory.py`<br>`analyses/06_checks/03_checks_on_the_open_datasets.py` |
| `placebo_criteria_verdicts.json` | `analyses/00_data/10_abide_thickness_table.py`<br>`analyses/02_selection/17_criteria_new_sites_and_curvature.py`<br>`analyses/03_real_data/04_adhd200_audit.py` |
| `placebo_more_verdicts.json` | `analyses/00_data/10_abide_thickness_table.py`<br>`analyses/02_selection/16_placebo_more_sites_and_formula.py`<br>`analyses/03_real_data/04_adhd200_audit.py` |
| `rankflip_v2_rho_bins_designweighted.csv` | `analyses/02_selection/07_deterministic_sweep_and_figS6.py` |
| `rankflip_v2_selection_rule_sensitivity.csv` | `analyses/02_selection/09_selection_rule_sensitivity.py` |
| `rankflip_v2_site_accuracy_by_method.csv` | `analyses/02_selection/09_selection_rule_sensitivity.py` |
| `rankflip_v3_age.csv` | `analyses/02_selection/11_sweep_v3_with_nch.py`<br>`analyses/02_selection/13_criteria_leakfree_conditional_placebo.py`<br>`analyses/06_checks/01_checks_on_the_simulator_tables.py`<br>`analyses/06_checks/02_nch_by_set_of_controls.py` |
| `rankflip_v3_alpha.csv` | `analyses/02_selection/11_sweep_v3_with_nch.py` |
| `rankflip_v3_alpha_summary_by_bin.csv` | `analyses/02_selection/11_sweep_v3_with_nch.py` |
| `rankflip_v3_nch_variant.json` | `analyses/00_data/10_abide_thickness_table.py`<br>`analyses/03_real_data/04_adhd200_audit.py` |
| `rankflip_v3_summary_by_bin.csv` | `analyses/02_selection/11_sweep_v3_with_nch.py` |
| `registered_criterion_mri.json` | `analyses/00_data/10_abide_thickness_table.py`<br>`analyses/03_real_data/04_adhd200_audit.py`<br>`analyses/03_real_data/06_registered_criterion_abide_adhd200.py` |
| `registered_criterion_mri_bootstrap_abidei.csv` | `analyses/03_real_data/06_registered_criterion_abide_adhd200.py` |
| `registered_criterion_mri_bootstrap_adhd200.csv` | `analyses/03_real_data/06_registered_criterion_abide_adhd200.py` |
| `rs4_abide_K2.csv` | `analyses/02_selection/14_criteria_real_sites_eeg_and_placebo.py` |
| `rs4_abide_K3.csv` | `analyses/02_selection/14_criteria_real_sites_eeg_and_placebo.py` |
| `rs4_abide_placebo.csv` | `analyses/02_selection/14_criteria_real_sites_eeg_and_placebo.py` |
| `rs4_design.json` | `analyses/00_data/10_abide_thickness_table.py`<br>`analyses/02_selection/14_criteria_real_sites_eeg_and_placebo.py`<br>`analyses/03_real_data/04_adhd200_audit.py` |
| `rs4_eeg_K2.csv` | `analyses/02_selection/14_criteria_real_sites_eeg_and_placebo.py` |
| `rs4_eeg_K3.csv` | `analyses/02_selection/14_criteria_real_sites_eeg_and_placebo.py` |
| `rs4_eeg_placebo.csv` | `analyses/02_selection/14_criteria_real_sites_eeg_and_placebo.py` |
| `rs4_verdicts.json` | `analyses/00_data/10_abide_thickness_table.py`<br>`analyses/02_selection/14_criteria_real_sites_eeg_and_placebo.py`<br>`analyses/03_real_data/04_adhd200_audit.py` |
| `rsdc_abide_K2.csv` | `analyses/02_selection/12_real_sites_designed_confounding_abide.py`<br>`analyses/02_selection/14_criteria_real_sites_eeg_and_placebo.py` |
| `rsdc_abide_K2_summary.csv` | `analyses/02_selection/12_real_sites_designed_confounding_abide.py`<br>`analyses/02_selection/14_criteria_real_sites_eeg_and_placebo.py` |
| `rsdc_abide_K3.csv` | `analyses/02_selection/12_real_sites_designed_confounding_abide.py`<br>`analyses/02_selection/14_criteria_real_sites_eeg_and_placebo.py`<br>`analyses/06_checks/03_checks_on_the_open_datasets.py` |
| `rsdc_abide_K3_summary.csv` | `analyses/02_selection/12_real_sites_designed_confounding_abide.py`<br>`analyses/02_selection/14_criteria_real_sites_eeg_and_placebo.py` |
| `rsdc_abide_columns_used.csv` | `analyses/02_selection/12_real_sites_designed_confounding_abide.py` |
| `rsdc_abide_design.json` | `analyses/00_data/10_abide_thickness_table.py`<br>`analyses/03_real_data/04_adhd200_audit.py` |
| `suppS1a_designweighted.csv` | `analyses/02_selection/07_deterministic_sweep_and_figS6.py` |
| `suppS1b_designweighted.csv` | `analyses/02_selection/07_deterministic_sweep_and_figS6.py` |
