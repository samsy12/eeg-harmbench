# 28 November 2026, 18:23 PT: the rule of the experiment with designed confounding on three EEG systems

Section A of the entry of that evening, written before the script existed.

The text below is copied from the project log word for word. A line of three dots in brackets marks where the log
continues with other matters.

```text
A. EXPERIMENT R: THE RULE (fixed now; the script is written after this text and is not allowed to change it)
  WHAT WAS LOOKED AT BEFORE: of this dataset, everything Addendum 72 reports (shares, rank agreement, shifts, the measures
  under each correction with every person on all three systems). Of this experiment: nothing. Today only the layout of the
  feature table was printed (228 rows: 19 participants x 3 systems x 2 states x 2 windows; 134 features).
  DATA: draft_v3/cell_outputs/cell99_run1_files/three_system_features_134.csv (md5 b7ddebc105388d4cb30f76f9957ae464), window "2-60 s".
    Participants: those with at least 20 clean epochs in all six of their recordings of that window (17 expected).
  SITES: the three systems. REFERENCE: BrainAmp (BA). TRUTH for a participant and a state: the features of that
    participant's BA recording in that state. TRAIT: the participant's log alpha power, mean of O1 and O2, in the BA
    eyes-closed recording (the paper's alpha-trait generator used the true eyes-closed alpha at O1).
  ASSIGNMENT: levels lambda = 0, 0.25, 0.5, 0.75, 1. score = lambda * z(trait) + (1 - lambda) * e, e standard normal from
    numpy default_rng(52000 + 1000 * int(100 * lambda) + r), r = 0..99. Ranks of the score give three groups of 6, 6 and 5
    (k * 3 // 17). The three groups go to the three systems in each of the six possible ways. So 5 levels x 6 mappings x 100
    realizations; at lambda = 1 there is no random part, hence 6 distinct assignments, each counted once.
  DATA OF A REALIZATION: for every participant the eyes-open and the eyes-closed recording of the assigned system: 34 rows.
  CANDIDATES (five; the six of the sweep without ComBat-GAM, whose spline of age cannot be fitted on 17 people): none; site
    z-scoring; ComBat without covariates; ComBat with age, sex and condition; removal of three principal components. The
    functions are the notebook's own lines (Cell 5: combat, h_sitez, h_pc), taken from the notebook file by the script, not
    retyped. Age and sex from the participants table as Cell 95 printed it. The trait is not a covariate: it is the
    confounded biology that the analyst is not told about.
  CRITERION: site-decoding accuracy by the lines of the sweep (Cell 72, site_acc: standardized features, logistic regression
    with C = 0.5, three folds grouped by participant), on the 34 corrected rows; the lowest accuracy is selected; candidates
    tied at the lowest are averaged.
  OUTCOME: alpha-structure preservation of a candidate = mean over the 19 channels of the Spearman correlation, across the
    17 eyes-closed rows, of the corrected log alpha power with the participant's true value. REGRET = the highest
    preservation among the five minus that of the selection. RANDOM CHOICE = the highest minus the mean of the five.
  PREDICTIONS (judged on the 6 assignments at lambda = 1 and the 600 realizations at lambda = 0)
    D1. At lambda = 1 the criterion selects site z-scoring or a ComBat in at least 5 of the 6 mappings.
    D2. The median regret at lambda = 1 is at least 0.15, and at least 0.10 above the median regret at lambda = 0.
    D3. The median regret at lambda = 0 is at most 0.05.
    D4. At lambda = 1 the uncorrected data preserve more alpha structure than the selection in at least 5 of the 6 mappings.
  WHAT THE TEXT WILL SAY: D1 and D2 hold: the cost of the criterion under confounding is found on real devices against
    within-person truth, in 17 people. D2 fails: it is not found there, and the text says so with the numbers. Either way
    the result is reported, with D1 to D4 added to the count of predictions.
  REPORTED WITHOUT A VERDICT: every level; the regret of a random choice; the same with LiveAmp as the reference; the
    decoder with one participant left out; the eyes-open rows; structure over all 134 features.
  CAUTIONS WRITTEN NOW: 17 people; the truth is another session of the same person and so holds session-to-session
    variation; alpha ranks agree poorly between the headset and the other two systems (0.12 to 0.45, Addendum 72), so for
    the people assigned to the headset even the best candidate will be far from the truth; that removing site means lowers
    the correlation with a trait that defines the sites is arithmetic (the bound of Supplementary Note 13), so D2 is
    expected to hold: what the experiment measures is the size on real devices and whether the criterion selects it.
    This machine has numpy 2.5.3 and scikit-learn 1.9.1 (Colab: 2.4.6 and 1.6.1); the folds of GroupKFold with groups of
    equal size depend on the version of numpy (Addendum 70 G), which is why the one-participant-out decoder is reported too.
```
