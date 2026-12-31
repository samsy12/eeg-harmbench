# 16 November 2026 (evening): clarifications made after the layout of the deposit was seen and before any outcome

The whole entry.

The text below is copied from the project log word for word. A line of three dots in brackets marks where the log
continues with other matters.

```text
## ADDENDUM 36 — 16 Nov 2026 (evening): H1 ON HarMNqEEG, CLARIFICATIONS MADE AFTER THE LAYOUT WAS SEEN AND BEFORE ANY OUTCOME
Written before Cell 82 (the registered analysis) existed. What had been seen at this point: the Cell 80 output only, i.e.
file counts, array layouts and per-study metadata (n, age min / median / max, sex codes, reference, sampling rate, number of
epochs, frequency resolution). Nothing relating spectra to age or to site had been computed by anyone on this project.

THE DEPOSIT (Cell 80): 1,966 subject files (.mat, one per subject, encrypted names all distinct) in 14 study folders:
  Barbados 70, Bern 46, CHBMP 133, Chengdu 40, Chongqing 273, Colombia 21, Cuba2003 55, Cuba2004 14, Cuba90 198, Germany 203,
  Malaysia 28, NewYork 376, Russia 299, Switzerland 210. Project description: "9 countries, 12 devices, and 14 sites,
  including 1966 subjects". Li et al. (2022) report norms from 1,564 subjects; the files carry no quality-control flag, so
  that subset cannot be reproduced. (v2.16 Supp Note 7 gave 1,564 for the deposit: wrong, corrected in v2.17.)
  Each file: data_struct with name, srate, nchan (19), dnames (same 19 channels in the same order in every first file), ref,
  age, sex, EEGMachine, nepochs, fmin, freqres, fmax, CrossM (19 x 19 x nf, complex), freqrange, Spec, site.
  nf by study: 49 (Cuba90, 0.39-19.14 Hz), 127/128 (NewYork, Barbados), 164 (Bern), 256, 320, 640, 1280.
  freqres: 0.390625 for most; 0.390269 (Bern), 0.390472 (Russia), 0.3906 (Cuba90), 0.393701 (25 NewYork files).
  Reference differs by study: average (Cuba90, Switzerland, Malaysia, 62 Barbados), linked ears (CHBMP, Cuba2004, 8 Barbados),
  "common" (Bern, Chongqing, Cuba2003, Germany, NewYork), Cz (Russia), M2 (Colombia), REST (Chengdu).
  Age: present in 1,949 files (17 Chongqing files have none); Malaysia stores it as text. By study (min / median / max):
  Barbados 5.2/9.2/51.2, Bern 10.2/13.0/16.3, CHBMP 17.5/31.0/62.1, Chengdu 21/24/28, Chongqing 15/20/26, Colombia 22/34/45,
  Cuba2003 5.2/25.8/69.6, Cuba2004 22.8/27.7/38.3, Cuba90 5.4/18.8/97.0, Germany 22.5/27.5/77.5, Malaysia 19/26/60,
  NewYork 6.0/12.2/80.4, Russia 16/21/82, Switzerland 18/71.7/89.4.
  The sync also wrote a manifest.csv into each study folder (14 extra files); the analysis reads *.mat only.

CLARIFICATIONS OF THE PLAN IN ADDENDUM 35 (operational; none changes the hypothesis, the model, the folds or the criterion):
 C1. Subjects: all 1,966 files enter; those without a finite positive age are excluded (expected 17).
 C2. "Frequency bins that all subjects share" = the nominal grid f_k = k x 0.390625 Hz, k = 1..49 (0.39-19.14 Hz; the limit is
     Cuba90, whose files stop there). Each subject's log power is interpolated linearly onto this grid from its own frequency
     vector (grids differ by at most 0.8%); beyond a subject's last bin the last value is used.
 C3. "Channels that all subjects share" = the 19 channels minus any channel whose power is zero or non-finite in more than half
     of the subjects of any study (anticipated: Cz in the Russian study, referenced to Cz). Subjects with a non-finite
     feature on the retained channels are then excluded.
 C4. Largest site = the study folder with the most subjects after exclusions (expected: NewYork).
 C5. Sensitivity analyses, declared now and reported whatever they show, each with the registered criterion, R2 and the
     exploratory decomposition:
       S1 = the dataset authors' preprocessing: average reference (C -> H C H' on the cross-spectrum), bins 3-49
            (1.17-19.14 Hz), 19 channels.
       S2 = S1 with band-averaged power: log mean power in delta (bins 4-9, 1.56-3.52 Hz), theta (10-19, 3.91-7.42),
            alpha (20-32, 7.81-12.50) and beta (33-49, 12.89-19.14) at 19 channels = 76 features. Reason: the primary has
            more features (up to 931) than the largest site has subjects, so the within-site reference is fitted with p > n;
            S2 has the dimension of the ABIDE-I analysis.
       Size-matched control, for the primary and both sensitivities: the within-site protocol run on 50 random subsamples of
            the pooled data of the size of the largest site, so that sample size cannot pass for cross-site information.
 C6. Limitation of the registered criterion, stated before the outcome: MAE is in years and scales with the age spread. The
     largest site (median age about 12) is narrower in age than the pooled sample, so pooled MAE can exceed the reference's
     for that reason alone, and p > n can depress the reference for the opposite reason. The criterion is evaluated as
     registered; R2 and the size-matched control are reported beside it.
 C7. Bootstrap for H1: 500 site-stratified draws of subjects, folds grouped by original subject, as for ABIDE-I (200 draws
     for S1 and S2).
 C8. One run. Cell 82 stores its results with a timestamp and does not recompute them unless forced.
 C9. (added the same evening, with Cell 82 written and before it was run on the Drive) The ABIDE-I consistency check of plan
     item 8 uses the mean over 20 fold seeds and these tolerances: 0.03 for the site-only floor (0.48), pooled R2 (0.594) and
     within-site skill (0.19); 0.06 for the NYU within-site reference (0.573), because a single-site reference moves with
     the folds: this project's own two runs gave 0.612 (Addendum 5) and 0.573 (Addendum 13). Outside tolerance the cell
     stops before any EEG outcome is computed.
 C10. Cell 82 prints one descriptive line on data quality before the analysis: per study, the channel with the lowest median
     log power and its distance from the study's median channel. No rule is attached to it; C3 is unchanged. Its purpose is
     to show whether a reference channel is exactly zero (dropped by C3) or merely tiny (kept by C3, and then an input of
     the registered primary; S1, which re-references, is the analysis that does not depend on it).
 STATUS OF CELL 82 (cell82_harmnqeeg_registered_audit.py): written against the Cell 80 output; dry-run end to end in the
     sandbox on a STAND-IN deposit with the real layout (1,966 files in 14 folders, the five real frequency resolutions
     and nine reference labels, a Cz-referenced study with a zero channel, 17 files without an age, ages stored as text;
     spectra cut to 49-56 bins to keep it small, where the real files have 49 to 1,280) and on a stand-in ABIDE table with
     the real column names. The file reader was also unit-tested on stand-in files with each real frequency layout (49,
     127, 128, 164, 256, 320, 640 and 1,280 bins, complex cross-spectra): its log power on the nominal grid equals an
     independent computation exactly (native reference) and to 3e-14 (average reference). On the stand-in it reads the files, applies C1-C4, runs the
     ABIDE check (not met on stand-in data, as expected; the test switch that lets it continue is never set on the Drive),
     the primary, S1, S2 and the summary, saves, and on a second run only prints what it saved. No real file of the deposit
     has been opened in the sandbox, and no outcome on the real data exists anywhere until the user runs the cell.
     Outputs: results/harmnqeeg_h1_results.json (with the printed output), harmnqeeg_h1_per_site_{primary,s1,s2}.csv and
     harmnqeeg_h1_bootstrap_*.csv in the release tree (summary numbers only); the cache of log power and the per-subject
     out-of-fold predictions in data/harmnqeeg/ (outside the release tree). CPU, 10-15 min.
```
