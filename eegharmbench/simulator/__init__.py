"""The site-effect simulator.

``v1``      version 1, on ``mne`` recordings: the same parameters for every recording of a site (Sections 1-4)
``v3``      version 3: per-recording variation in measurement quality, and the candidate controls (Sections 2 and 5)
``arrays``  the corruption pathway on plain arrays (numpy and scipy only), for quick experiments

Version 2 (fixed seeds and the control features, without per-recording variation) exists only as the scripts
``analyses/00_data/05_simulator_v2_run.py`` and ``06_simulator_v2_assemble.py``; the paper takes one number from it.
"""
