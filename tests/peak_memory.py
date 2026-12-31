"""Peak memory of a piece of code, measured in an interpreter of its own (Linux: the numbers come from `/proc`)."""

from __future__ import annotations

import os
import subprocess
import sys

AVAILABLE = os.path.exists("/proc/self/clear_refs")

_BEFORE = """
import ctypes, gc, re, warnings
warnings.simplefilter("ignore")
def _peak():
    return int(re.search(r"VmHWM:\\s+(\\d+) kB", open("/proc/self/status").read())[1]) / 1024
"""
# The free part of the heap goes back to the system: the run would fill it without a trace (tens of MiB after the import of
# modules that have to be compiled). The number 5 lets the peak count from here.
_START = """
gc.collect()
_trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
if _trim is not None:
    _trim(0)
open("/proc/self/clear_refs", "w").write("5")
_start = _peak()
"""
_AFTER = """
print(_peak() - _start)
"""


def peak_mib(prepare: str, run: str, timeout: float = 300.0) -> float:
    """Growth of the resident memory [MiB] up to its peak while `run` is executed, after `prepare` (imports, a small first run)."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    code = _BEFORE + prepare + _START + run + _AFTER
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=timeout, env=env)
    return float(done.stdout.split()[-1])
