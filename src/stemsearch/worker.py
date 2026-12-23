"""Code that runs inside the scan's worker processes.

Nothing heavy is imported at the top: init_worker has to run before NumPy loads.
"""

from __future__ import annotations

import os
import signal
import sys


def init_worker() -> None:
    # One process per file already uses the cores, so stop each from starting its own thread pool.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is handled by the server process
    # Run below normal priority, so scanning does not slow down the API or the user's DAW.
    if sys.platform == "win32":
        import ctypes

        this_process, below_normal = ctypes.c_void_p(-1), 0x4000
        ctypes.windll.kernel32.SetPriorityClass(this_process, below_normal)
    else:
        os.nice(10)


def analyse_file(path: str):
    """Analyse one audio file. The reported duration is the file's full length."""
    import librosa

    from .analysis import analyse, load

    a = analyse(load(path))
    a.duration = round(librosa.get_duration(path=path), 2)
    return a
