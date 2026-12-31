# The figures of the paper

The images are those of the manuscript. Figs. 1 to 4 are drawn by the scripts of `figures/src/` from tables in `results/`
(each script names its tables; run from the root of the repository, for example `python figures/src/fig2_selection.py`),
and each writes the numbers it draws to `<name>_values.csv`, kept here beside the image. The supplementary figures are
drawn by analysis scripts, some under an earlier file name; the last column gives it.

| Figure | File | Drawn by | Name the script writes |
|---|---|---|---|
| Fig. 1 | `fig1_benchmark_schematic.png` | `figures/src/fig1_benchmark_schematic.py` | `fig1_benchmark_schematic.png` |
| Fig. 2 | `fig2_selection.png` | `figures/src/fig2_selection.py` | `fig2_selection.png` |
| Fig. 3 | `fig3_loso_and_decomposition.png` | `figures/src/fig3_loso_and_decomposition.py` | `fig3_loso_and_decomposition.png` |
| Fig. 4 | `fig4_candidate_controls.png` | `figures/src/fig4_candidate_controls.py` | `fig4_candidate_controls.png` |
| Supplementary Fig. 1 | `figS1_three_system.png` | `analyses/03_real_data/09_site_dependence_fig4_figS1.py` | `figS1_three_system.png` |
| Supplementary Fig. 2 | `figS2_tangent_dissociation.png` | `analyses/05_supplementary/07_figS2_figS4.py` | `fig5_dissociation.png` |
| Supplementary Fig. 3 | `figS3_adversarial.png` | `analyses/05_supplementary/05_adversarial_confusion_loss.py` | `fig7_adversarial_sweep.png` |
| Supplementary Fig. 4 | `figS4_nygaard_fpr.png` | `analyses/05_supplementary/07_figS2_figS4.py` | `fig4_nygaard_fpr.png` |
| Supplementary Fig. 5 | `figS5_real_sites_designed_confounding.png` | `analyses/02_selection/12_real_sites_designed_confounding_abide.py` | `figS5_real_sites_designed_confounding.png` |
| Supplementary Fig. 6 | `figS6_overlap_and_rank_agreement.png` | `analyses/02_selection/07_deterministic_sweep_and_figS6.py` | `fig2_overlap_regret.png` |
| Supplementary Fig. 7 | `figS7_nch_against_ground_truth.png` | `analyses/03_real_data/08_fig3_and_figS7.py` | `fig4_nch_solution.png` |
