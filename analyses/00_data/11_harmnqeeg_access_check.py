"""HarMNqEEG: is the multinational deposit reachable?

Queries Synapse for the access level of the multinational cross-spectra (syn26712693). Needs a Synapse token.

In the paper: Supplementary Note 7.
Origin: Cell 79 of the project notebook. Below the import line the code is as it ran; only lines that concern
    the environment were changed, and sentences about handing back the run's output were taken out of its
    comments and messages at 2 places (docs/provenance.md).
"""
from eegharmbench.runtime import colab_pip_install, on_colab, userdata

# ============================================================
# CELL 79 — HarMNqEEG: is the multinational data set reachable after all?
#   v2.14 said the 1,564-subject multi-site data "is not downloadable / not publicly posted". That rested on ONE Synapse
#   project, syn26712979 (norms + 44 example subjects; project log, Addendum 6). The data-availability statement of
#   Li et al. (2022) names a SECOND deposit for the data themselves:
#       "The shared raw cross-spectrum with encrypted ID is hosted at Synapse.org (https://doi.org/10.7303/syn26712693)
#        and complete access is possible after login in the system."
#   This cell only looks: it logs in, lists what syn26712693 contains, and reports whether your account may download it
#   (and whether an access requirement must be accepted first). It downloads nothing.
#   If the listing shows per-subject cross-spectra with age, sex, device/study labels, the pre-registered audit (H1,
#   project log 5 Sep 2026: pooled vs within-site age prediction, site-only floor, within-site skill) can be run on
#   real multi-site EEG.
#   CPU only, under a minute. Needs network and a Synapse personal access token (View + Download scope):
#   Colab secret or environment variable SYNAPSE_AUTH_TOKEN, otherwise you are prompted.
# ============================================================
import os, sys, json, subprocess, importlib.util
if importlib.util.find_spec("synapseclient") is None:
    colab_pip_install("-q","synapseclient",check=True)
import synapseclient

def token():
    t = os.environ.get("SYNAPSE_AUTH_TOKEN")
    if not t and on_colab():
        from eegharmbench.runtime import userdata
        for k in ("SYNAPSE_AUTH_TOKEN", "SYNAPSE_TOKEN"):
            try:
                t = userdata.get(k)
            except Exception:
                t = None
            if t: break
    if not t:
        import getpass; t = getpass.getpass("Synapse personal access token: ")
    return t

syn = synapseclient.Synapse(); syn.login(authToken=token(), silent=True)
try:
    print("logged in as:", syn.getUserProfile().get("userName"))
except Exception as e:
    print("logged in (profile not readable):", e)

def look(sid, max_children=200, depth=2, indent=""):
    """Print an entity, its restriction status, and up to `depth` levels of children. Nothing is downloaded."""
    try:
        ent = syn.get(sid, downloadFile=False)
    except Exception as e:
        print(f"{indent}{sid}: CANNOT OPEN -> {type(e).__name__}: {str(e)[:300]}"); return
    kind = str(getattr(ent, "concreteType", "")).split(".")[-1]
    print(f"{indent}{sid}  [{kind}]  {getattr(ent, 'name', '')}")
    try:
        ri = syn.restPOST("/restrictionInformation", body=json.dumps({"restrictableObjectType": "ENTITY", "objectId": sid}))
        print(f"{indent}  restriction level: {ri.get('restrictionLevel')};  unmet access requirement for you: {ri.get('hasUnmetAccessRequirement')}")
    except Exception as e:
        print(f"{indent}  (restriction information not available: {type(e).__name__})")
    try:
        perm = syn.restGET(f"/entity/{sid}/permissions")
        print(f"{indent}  your permissions: canView={perm.get('canView')}  canDownload={perm.get('canDownload')}")
    except Exception as e:
        print(f"{indent}  (permissions not available: {type(e).__name__})")
    if depth <= 0 or kind not in ("Project", "Folder"): return
    try:
        kids = list(syn.getChildren(sid))
    except Exception as e:
        print(f"{indent}  cannot list children: {type(e).__name__}: {str(e)[:200]}"); return
    print(f"{indent}  {len(kids)} children" + (f" (first {max_children} shown)" if len(kids) > max_children else ""))
    files = [k for k in kids if k["type"].endswith("FileEntity")]; folders = [k for k in kids if not k["type"].endswith("FileEntity")]
    for k in files[:max_children]:
        print(f"{indent}    file    {k['id']}  {k['name']}")
    for k in folders[:max_children]:
        look(k["id"], max_children=40, depth=depth - 1, indent=indent + "    ")

print("\n=== syn26712693: 'shared raw cross-spectrum with encrypted ID' (the multinational data, per Li et al. 2022) ===")
look("syn26712693")
print("\n=== syn26712979: norms project (examined in September; 44 example subjects, one cohort) ===")
look("syn26712979", depth=1)
print("""
How to read this:
  canDownload=True and no unmet access requirement  -> the data are obtainable now; the pre-registered audit can be run.
  unmet access requirement = True                   -> open the entity on synapse.org, read and accept the conditions of use
                                                       (they may restrict use), then rerun this cell.
  CANNOT OPEN / canView=False                       -> not shared with your account; ask the HarMNqEEG authors, and say in
                                                       Supplementary Note 7 exactly what was tried and on what date.
Either way, Supplementary Note 7 and the Limitations need the outcome and the date of this check.""")
