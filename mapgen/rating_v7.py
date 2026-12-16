"""Vector of exact 15-second QSS estimates at half-second spacing and the full-song rating."""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess

import numpy as np


@lru_cache(maxsize=1)
def _native_lib():
    source = Path(__file__).with_name("qss_v7.cpp")
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home()/".cache")) / "mapgen"
    root.mkdir(exist_ok=True, parents=True)
    lib = root / ("qss-" + hashlib.sha256(source.read_bytes()).hexdigest()[:16] + ".so")
    if not lib.is_file():
        temp = lib.with_suffix(f".{os.getpid()}.part")
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC", "-ffp-contract=off",
                        str(source), "-o", str(temp)], check=True)
        temp.replace(lib)
    cdll = ct.CDLL(str(lib))
    cdll.qss.restype = ct.c_double
    cdll.qss.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p]
    cdll.peak_prominences.restype = None
    cdll.peak_prominences.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p]
    cdll.select_peak_distance.restype = None
    cdll.select_peak_distance.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
    cdll.encode_notes.restype = ct.c_int
    cdll.encode_notes.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p]
    return cdll


def _qss():
    return _native_lib().qss


def rating_profile(notes):
    a = np.ascontiguousarray(notes, dtype=np.int32).reshape(-1, 3)
    if not len(a):
        return 0., np.array([0], np.int32), np.zeros(1)
    if np.any((a[:, 1] < 0) | (a[:, 1] > 3)):
        raise ValueError("QSS requires four lanes")
    if len(a) > 1 and np.any((a[1:, 0] < a[:-1, 0]) | ((a[1:, 0] == a[:-1, 0]) & (a[1:, 1] < a[:-1, 1]))):
        a = a[np.lexsort((a[:, 1], a[:, 0]))]
    start, stop = int(a[0, 0]), int(max(a[-1, 0], a[:, 2].max()))
    last = max(start, stop-15000)
    starts = np.append(np.arange(start, last, 500, dtype=np.int32), np.int32(last))
    ratings = np.empty(len(starts), np.float64)
    rating = _qss()(a.ctypes.data, len(a), starts.ctypes.data, len(starts), ratings.ctypes.data)
    return rating, starts, ratings
