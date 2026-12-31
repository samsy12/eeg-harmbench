"""Where the analysis scripts find their data, and what they need from Google Colab.

The analyses of the paper were run on Google Colab with the project folder on Google Drive. The scripts under
``analyses/`` are those runs. They take the names below from this module, so that the same scripts run on Colab as
they did and can also be run elsewhere.

``EEG_HARMBENCH_ROOT``
    The project folder: ``data/`` and ``features/`` are read and written under it, and the scripts write their tables
    and figures to ``release/eeg-harmbench/results`` and ``release/eeg-harmbench/figures`` under it (this repository
    is that ``release/eeg-harmbench`` folder). Set the environment variable of the same name; the default is the path
    of the original runs on Google Drive.
``EEG_HARMBENCH_SCRATCH``
    A local directory for downloads and intermediate files. Environment variable of the same name; default
    ``/content``, the local disk of a Colab runtime.
``on_colab()``
    True when the code runs on Google Colab.
``drive``, ``userdata``
    Stand-ins for ``google.colab.drive`` and ``google.colab.userdata``. On Colab they call the real ones. Elsewhere
    ``drive.mount()`` does nothing, and ``userdata.get(name)`` returns the environment variable ``name``.
``colab_pip_install(*args, **kwargs)``
    On Colab, ``pip install`` with the arguments the original cell used. Elsewhere it does nothing: install the
    packages of ``requirements.txt`` beforehand.
"""
import importlib.util
import os
import subprocess
import sys

__all__ = ["EEG_HARMBENCH_ROOT", "EEG_HARMBENCH_SCRATCH", "on_colab", "drive", "userdata", "colab_pip_install"]

EEG_HARMBENCH_ROOT = os.environ.get("EEG_HARMBENCH_ROOT", "/content/drive/MyDrive/eeg_harmbench")
EEG_HARMBENCH_SCRATCH = os.environ.get("EEG_HARMBENCH_SCRATCH", "/content")


def on_colab():
    """True when the code runs on Google Colab."""
    try:
        return importlib.util.find_spec("google.colab") is not None
    except ModuleNotFoundError:      # no package named google at all
        return False


class _Drive:
    """Stand-in for ``google.colab.drive``."""

    @staticmethod
    def mount(mountpoint="/content/drive", force_remount=False, **kwargs):
        """Mount Google Drive when on Colab and the project folder lies on it; do nothing otherwise."""
        if on_colab() and EEG_HARMBENCH_ROOT.startswith(str(mountpoint)):
            from google.colab import drive as _drive
            return _drive.mount(mountpoint, force_remount=force_remount, **kwargs)
        return None

    @staticmethod
    def flush_and_unmount(*args, **kwargs):
        if on_colab() and EEG_HARMBENCH_ROOT.startswith("/content/drive"):
            from google.colab import drive as _drive
            return _drive.flush_and_unmount(*args, **kwargs)
        return None


class _UserData:
    """Stand-in for ``google.colab.userdata`` (the secrets of a Colab notebook)."""

    @staticmethod
    def get(name):
        """The secret ``name`` on Colab; elsewhere the environment variable of that name."""
        if on_colab():
            from google.colab import userdata as _userdata
            return _userdata.get(name)
        if name not in os.environ:
            raise KeyError(f"{name}: outside Google Colab, set this environment variable")
        return os.environ[name]


drive = _Drive()
userdata = _UserData()


def colab_pip_install(*args, **kwargs):
    """On Colab: ``python -m pip install *args`` as the original cell ran it (``kwargs`` go to ``subprocess.run``).

    Elsewhere nothing is installed and ``None`` is returned.
    """
    if on_colab():
        return subprocess.run([sys.executable, "-m", "pip", "install", *args], **kwargs)
    return None
