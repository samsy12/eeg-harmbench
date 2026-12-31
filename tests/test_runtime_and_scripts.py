"""The run-time module, and the form of the analysis scripts."""
import ast
import importlib
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = sorted((ROOT / "analyses").glob("*/*.py"))


def test_root_and_scratch_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("EEG_HARMBENCH_ROOT", "/data/project"); monkeypatch.setenv("EEG_HARMBENCH_SCRATCH", "/tmp/scratch")
    import eegharmbench.runtime as rt
    rt = importlib.reload(rt)
    assert rt.EEG_HARMBENCH_ROOT == "/data/project" and rt.EEG_HARMBENCH_SCRATCH == "/tmp/scratch"
    monkeypatch.delenv("EEG_HARMBENCH_ROOT"); monkeypatch.delenv("EEG_HARMBENCH_SCRATCH")
    rt = importlib.reload(rt)
    assert rt.EEG_HARMBENCH_ROOT == "/content/drive/MyDrive/eeg_harmbench" and rt.EEG_HARMBENCH_SCRATCH == "/content"


def test_outside_colab_the_stand_ins_do_nothing(monkeypatch):
    import eegharmbench.runtime as rt
    if rt.on_colab():
        pytest.skip("on Google Colab")
    assert rt.drive.mount("/content/drive", force_remount=True) is None
    assert rt.colab_pip_install("-q", "a-package-that-does-not-exist", check=True) is None
    monkeypatch.setenv("SOME_TOKEN", "abc"); assert rt.userdata.get("SOME_TOKEN") == "abc"
    with pytest.raises(KeyError):
        rt.userdata.get("A_NAME_THAT_IS_NOT_SET")


def test_there_are_scripts():
    assert len(SCRIPTS) >= 70


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_script_compiles_has_a_description_and_imports_existing_names(script):
    import eegharmbench.runtime as rt
    src = script.read_text(encoding="utf-8"); tree = ast.parse(src); compile(src, str(script), "exec")
    doc = ast.get_docstring(tree); assert doc and "In the paper:" in doc and "Origin:" in doc
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module == "eegharmbench.runtime":
            assert all(hasattr(rt, a.name) for a in n.names)
        if isinstance(n, ast.ImportFrom) and n.module == "google.colab":
            assert all(a.name not in ("drive", "userdata") for a in n.names)
    assert '"/content/drive/MyDrive/eeg_harmbench"' not in src
