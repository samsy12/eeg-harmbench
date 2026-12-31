# 16 November 2026: the plan of the prespecified EEG test, fixed before any file of the deposit was opened

From the entry headed: ADDENDUM 35 — v2.16 (16 Nov 2026): RESULTS OF CELLS 75, 76, 77, 79; H1 REINSTATED WITH THE PLAN FIXED FIRST

The text below is copied from the project log word for word. A line of three dots in brackets marks where the log
continues with other matters.

```text
H1 REINSTATED — ANALYSIS PLAN FIXED ON 16 NOV 2026, BEFORE ANY FILE OF syn26712693 WAS OPENED (only folder names listed):
  H1 (registered 5 Sep 2026, withdrawn in Addendum 6 for supposed unavailability, not for anything about results):
  "pooled cross-site accuracy will BEAT the largest-site within-site ceiling". Reinstated unchanged.
  The 5 Sep protocol stands: age prediction; ridge (alpha = 10) on standardized features; subject-grouped 5-fold CV;
  pooled = all sites; ceiling = within-site CV on the largest site; secondary = train on all other sites, test on the
  largest, against its ceiling; criterion = pooled MAE below ceiling MAE by more than the fold SD.
  What the registration left open for EEG is fixed here:
   1. Site = one of the 14 study folders under ShareRawData.
   2. Subjects: every file with a finite age and finite spectra; one record per subject identifier (first file if repeated).
      Exclusions are counted and reported.
   3. Features: natural log of the power spectrum, i.e. of the real diagonal of the cross-spectral matrix, at every channel and
      frequency bin that all subjects share. No re-referencing, band averaging, harmonization or covariates.
   4. Features standardized with the training folds' mean and SD. Age in years, untransformed.
   5. Five folds on subject identifier, shuffled once with seed 0.
   6. "Fold SD" in the criterion = the larger of the two across-fold SDs of MAE (pooled, ceiling).
   7. Reported whatever the outcome: the criterion as registered (MAE), R2 for pooled and ceiling with site-stratified,
      subject-grouped bootstrap intervals (500 draws) as for ABIDE-I, and the secondary test.
   8. Exploratory and labelled so, with the ABIDE-I definitions: between-site share of age variance, site-only floor, pooled
      within-site skill, per-site R2 for sites with n >= 30, overlap statistic, connectedness of age ranges. The audit cell
      first runs the same functions on ABIDE-I and must come within 0.03 of the published 0.48 / 0.594 / 0.19 / 0.573; the
      aggregation of within-site skill (1 - sum SSE_s / sum SST_s, or the n-weighted mean of per-site R2) is whichever
      reproduces the ABIDE-I value, settled on ABIDE-I before the EEG data are analysed.
   9. Nothing else is tried on these data before the registered analysis has been run once and recorded here.
  Cell 80 downloads the deposit and prints its layout; it computes nothing that relates spectra to age or site.
```
