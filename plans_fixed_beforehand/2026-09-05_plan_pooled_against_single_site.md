# The plan of 5 September 2026: pooled against single-site age prediction (H1, H2)

The test that Section 3 calls prespecified, for ABIDE-I (H2) and for the multinational EEG resource (H1). Written before any real-data analysis was run. The entry calls itself a pre-registration; it was not deposited in a public registry, and the paper says so.

The text below is copied from the project log word for word. A line of three dots in brackets marks where the log
continues with other matters.

```text
## PRE-REGISTRATION (written 2026-09-05, before any real-world audit was run)
Test: the ceiling-violation diagnostic (claim 4) on real multi-site resources.
Protocol (fixed now): age prediction, ridge (alpha=10) on standardized features,
subject-grouped 5-fold CV. Pooled = all sites together. Ceiling = within-site CV on the
largest single site (no site effect possible within one site). Secondary: LOSO on the
largest site vs its within-site ceiling. Criterion: pooled MAE < ceiling MAE by more than
the fold-SD => confound-riding flagged.
H1 (HarMNqEEG, 14 sites, EEG): pooled cross-site accuracy will BEAT the largest-site
within-site ceiling (sites differ in age range => site carries age).
H2 (ABIDE-preprocessed cortical thickness, 17 sites, MRI): same prediction; pooled beats
NYU within-site ceiling.
Negative outcome for either is publishable as "flagship resource passes the test"; the
diagnostic is demonstrated on real data either way. We commit to reporting both outcomes.
Also on ABIDE: Nygaard FPR with REAL sites + null label; lambda-sweep/rank-flip with
feature-level synthetic site effects on NYU-only (calibrated to real between-site variance).
```
