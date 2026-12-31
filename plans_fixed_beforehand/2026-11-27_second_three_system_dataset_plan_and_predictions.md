# 27 and 28 November 2026: the analysis of the second three-system dataset, its six predictions, one amendment, and the choices fixed before the run

Three passages: section G of the entry of 27 November (plan and predictions), section L of the entry of that night (the numbers of three predictions; an amendment), and the opening of section C of the entry of 28 November (what was fixed before the run where the plan left a choice).

The text below is copied from the project log word for word. A line of three dots in brackets marks where the log
continues with other matters.

```text
G. THE ANALYSIS OF THE NEW RECORDINGS (CELL 99): PLAN AND PREDICTIONS, FIXED HERE BEFORE ANY OF THEIR SIGNAL IS READ
  Not written yet, on purpose: it needs to know that today's packages reproduce our saved features (R1, R4), and two of
  its thresholds are numbers that Cell 98 C2 computes from our own simulated table. The rules are fixed now.
  PRIMARY: the simulator's feature function (134 features; the 19 channels; average reference over them, which also takes
    out the systems' different recording references), on the stretch from 2 s to 60 s after each rest marker, the two
    stretches of a state together, filtered before they are cut; each recording at its own rate; eyes open (the state of
    the CSU recordings). A participant enters a state if all three recordings keep at least 20 clean epochs of it (the
    minimum of Cell 21); the predictions are judged only if at least 15 participants enter.
  PREDICTIONS (each yes or no):
    P1 the between-system share of variance lies inside the band of simulated three-site designs of that size: from the
       lowest 2.5th to the highest 97.5th percentile over the ten triples of simulated sites (19 subjects, 134 features,
       eyes open; the two numbers from Cell 98 C2);
    P2 the between-participant share is below the lowest 2.5th percentile of the simulated one over the ten triples;
    P3 the Spearman correlation of log alpha power across participants, averaged over the three pairs of systems and the
       two occipital channels, is at least 0.70;
    P4 at C3 the mean within-participant difference of the exponent, LiveAmp minus BrainAmp and EPOC Flex minus BrainAmp,
       is in both cases no larger in size than the largest simulated shift against site 0 at C3 (eyes open; 0.310 by
       Cell 97 E, to be confirmed by Cell 98 C2);
    P5 the eyes-closed minus eyes-open effect in alpha power at O1 (mean / SD of the within-participant difference) is at
       least 0.8 in each system;
    P6 removal of three principal components lowers both the ICC and the rank agreement (as in the CSU recordings).
  NOT PREDICTIONS (arithmetic or by construction; reported): device z-scoring and ComBat lower the within-participant RMS
    and raise the ICC; they leave each system's eyes-closed effect unchanged; the Destroyer takes rank agreement, ICC and
    the eyes-closed effect to zero and the decoding of the system to chance.
  REPORTED WITHOUT PREDICTION: eyes closed; the window 14-60 s; the 41 features of the CSU kind by the lines of Cell 21 on
    the 8 channels (references as recorded, 256 Hz) beside 0.71 / 0.11; pairs of systems recorded on one day against
    pairs recorded days apart; the line ratio at 50 Hz and the 65-90 Hz floor for the two Brain Products systems (the
    headset's signal ends below both), with the gate and the support ratio both ways; decoding of the system.
  CHECKS BEFORE ANY STATISTIC: the cell's readers against MNE's on one file of each system; the notebook's function on one
    whole window against the two-step version; our eyes-closed minus eyes-open alpha difference at O1 and O2 against
    the authors' table over the 57 recordings (Spearman at least 0.6, or the output says the cut is in doubt).
  NOTHING of it goes to release/; the PI decides afterwards whether and where it is reported (xxvii).
```

[...]

```text
L. CELL 99. Its numbers are fixed by C: P1 inside 0.026 to 0.271; P2 below 0.695; P4 no larger than 0.310. AMENDMENT,
  written before any signal of the new recordings is read: Addendum 65 G made R4 a condition for writing the cell. R4
  cannot be decided while one file of the Drive cannot be read. Four LEMON recordings agree with the saved table to
  3e-8 in each of three runs, and the 40 CSU recordings to 4e-16 (R1; Cell 98, run 1). Cell 99 is written on that. R4 is finished when the
  file is settled (the recordings after it read first, the file itself last); should it then fail, the output of
  Cell 99 is in doubt and will say so.
```

[...]

```text
C. CELL 99 v1 (cell99_three_system_eeg_analysis.py, md5 e3b00f894afba06e6fb1627f879b1179, 716 lines; CPU only; about 15 to
  30 minutes, of which 5 to 15 for the 3.29 GB archive, which is downloaded again from Zenodo into /content)
  THE DRIVE IS NOT USED: no mount, no read, no write. Everything goes to /content/cell99_out (the printed output, the
  tables, a summary, a zip); the browser is asked to download the zip at the end. To be run in a fresh runtime.
  WHAT IT COMPUTES is the plan of Addendum 65 G, word for word in its header, with the numbers of Addendum 70 C: P1 inside
  0.026 to 0.271; P2 below 0.695; P3 at least 0.70; P4 no larger than 0.310; P5 at least 0.8 in each system; P6 both
  lower. At least 20 clean epochs in all three recordings to enter; at least 15 participants for a verdict. The
  amendment on R4 (Addendum 70 L) is in the header.
  HOW: its own readers of the two formats (BrainVision as pybv writes it; EDF+), checked against MNE's on one file of each
  system before anything else. The rest block of a recording (10 s before its first eyes marker to 64 s after its last)
  is referenced and filtered in one piece by the first line of the notebook's feature function; the stretches (2 to 60 s
  after each marker; also 14 to 60 s) are cut from it, the two of a state put end to end, and the remaining lines of the
  function run on them. The same split for the 41 features of the earlier kind (Cell 21: its high-pass line on the
  block at 256 Hz, its remaining lines on the stretches). Corrections, measures and shares by the lines of Cell 22;
  decoding by the package's function and by leaving one participant out. 16 blocks of notebook lines, 95 lines, pasted
  by the generator and checked against their source.
  FIXED TODAY, BEFORE THE RUN, WHERE THE PLAN LEFT A CHOICE (all in the header): what is filtered (the block above); a
  participant with a missing value in a feature does not enter; P5 on the participants who enter both states, and only
  if 15 do; the eyes-closed effect as mean / SD with n-1 (the notebook's line for Fig. 4), under a correction after the
  correction of the table of both states with the system as batch; the comparison with the authors' table on alpha
  power as power, mean of O1 and O2, against their column for O1, O2 and Oz (Spearman at least 0.6 or the cut is in
  doubt); the readers agree within 0.01 µV; the 50 Hz line ratio is Cell 52's control with 50 for 60, written in the
  cell; decoding both ways because the package's folds depend on the order of tied values (Addendum 70 G).
```
