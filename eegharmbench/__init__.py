"""EEG-HarmBench: ground-truth evaluation of multi-site harmonization.

Library of the paper "Ground-truth evaluation reveals failure modes and identifiability limits in multi-site
harmonization" (Bhattacharya, Kriukova and Duncan).

===================  =============================================================================================
``simulator``        the site-effect simulator: ``simulator.v1`` and ``simulator.v3`` (on ``mne`` recordings, as used
                     in the paper) and ``simulator.arrays`` (on plain arrays)
``metrics``          metric suites against ground truth, the site-removal metric, and the Destroyer null
``harmonizers``      the harmonization methods compared in the paper
``selection``        the site-removal criterion for choosing a method, overlap and between-site share
``site_dependence``  the dependence of a pooled model's predictions on site at fixed covariates
``runtime``          where the analysis scripts find their data
===================  =============================================================================================
"""
__version__ = "1.0.0"
