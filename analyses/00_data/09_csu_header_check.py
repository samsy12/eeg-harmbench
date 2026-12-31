"""CSU three-system EEG: sampling rates, channels and reference fields of the files.

Reads one file per device and prints native sampling rate, channel list and reference fields.

In the paper: Methods, Real EEG.
Origin: Cell 68 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed (docs/provenance.md).
"""

# ============================================================
# CELL 68 — CSU header check: native sample rate, channels, reference fields, one file per device
# ============================================================
import json, zipfile, io, requests
STORE="https://www.cs.colostate.edu/eeg/data/json/zips/"
for dev in ("gammasys","activetwo","mindset"):
    f=f"s20-{dev}-gifford-unimpaired.json.zip"
    z=zipfile.ZipFile(io.BytesIO(requests.get(STORE+f,timeout=300).content))
    data=json.loads(z.read([n for n in z.namelist() if n.endswith(".json")][0]))
    rest=[d for d in data if d.get("protocol")=="3minutes"][0]
    print(f"\n=== {dev} ===")
    for k,v in rest.items():
        if k=="eeg": print(f"  eeg: {len(v)} trial(s); trial 1 shape {len(v['trial 1'])} x {len(v['trial 1'][0])}")
        else: print(f"  {k}: {str(v)[:160]}")
