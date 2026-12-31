# 28 November 2026: the rule for the dependence of pooled predictions on site

Section E of the same entry: the measure, its interval, the two tests and the wording of each outcome, fixed before the measurement was run on real data.

The text below is copied from the project log word for word. A line of three dots in brackets marks where the log
continues with other matters.

```text
E. EXPERIMENT 1 (DO POOLED PREDICTIONS FOLLOW THE SITE'S MEAN AGE AT FIXED AGE, SEX AND DIAGNOSIS?): THE RULE AS NOW FIXED
  It is the header of Cell 101 (cell101_site_pull_and_two_figures.py, v1), written before anything of it was computed on the
  real tables, which are on the Drive and were not seen. In short:
  PREDICTIONS: the paper's pooled model (ridge, alpha 10, five folds; the functions of Cells 82 and 83, pasted), each subject
    predicted out of fold, averaged over the 20 fold assignments of seeds 0 to 19.
  THE MEASURE: prediction = restricted cubic spline of age (knots at the 5th, 27.5th, 50th, 72.5th, 95th percentile) + sex +
    diagnosis + an offset per site; the slope, over sites, of the offsets on the sites' mean ages, weighted by site size.
  INTERVAL: 2.5th to 97.5th percentile over 2,000 resamples of the sites. NULL: site labels exchanged within blocks of ten
    neighbours in age of the same sex and diagnosis (ties in age in a random order), 2,000 times; its mean and SD are printed
    and NOT taken off the measure. TWO TESTS: the exchange within blocks; the exchange of the offsets (less their mean under
    the first exchange) over sites.
  RULE V (per resource): the paper's sample and the pooled R2 of seed 0 within 0.01 of the kept output (0.593, 0.633, 0.686).
  RULE C: the site-only predictor must give a slope of 0.9 to 1.1. RULE P: PULLED (interval above zero and both tests
    p < 0.05), PUSHED (below zero, both), NOT FOUND (the interval includes zero), NOT ESTABLISHED (the interval excludes zero
    and a test does not reject). RULE F: the ten matched designs of Supplementary Fig. 1C equal Cell 98b's kept output to the
    third decimal.
  WHAT THE TEXT WILL SAY in each case is in the header. In every case the title of Section 3 stays, and so does the sentence
    that the decomposition by itself cannot say what the model uses. No direction was predicted: this is a measurement with a
    rule for its wording, not a prediction, and it does not enter the count of predictions.
  WITHOUT A VERDICT: each site left out of the training of its own predictions, with a null of its own (100 exchanges before
    training); matched pairs (two sites, same sex and diagnosis, ages within one year); other knots; single fold assignments.
  WHERE THE RULE DEPARTS FROM THE SENTENCE OF THE AUDIT (section 4, item 1), and why: the audit named the slope and an interval
    from resampling sites, with "above zero" as the condition. Added before any real number: the two tests, because on
    synthetic data the interval alone was too narrow when predictions depend on the site in no direction (it excluded zero
    in 6.5% to 12% of such datasets); the checks V and C; the wording for an interval below zero. The measure itself is the
    slope the audit named.
```
