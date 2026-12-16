"""Lightweight NumPy/PyTorch 1D signal primitives matching SciPy without importing scipy.signal/ndimage."""
from __future__ import annotations

import numpy as np


def expit(x):
    """Numerically stable logistic sigmoid matching scipy.special.expit."""
    arr = np.asarray(x, dtype=np.float64 if np.asarray(x).dtype == np.float64 else np.float32)
    out = np.empty_like(arr)
    pos = arr >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    e = np.exp(arr[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def _pad_1d(arr: np.ndarray, left: int, right: int, mode: str, cval=0):
    """Pad axis 0 of a 1D or 2D array using SciPy ndimage boundary conventions."""
    if left == 0 and right == 0:
        return arr
    pad_width = ((left, right),) + ((0, 0),) * (arr.ndim - 1)
    if mode == "reflect":
        # SciPy ndimage 'reflect' (d c b a | a b c d | d c b a) is NumPy 'symmetric'.
        return np.pad(arr, pad_width, mode="symmetric")
    if mode == "wrap":
        return np.pad(arr, pad_width, mode="wrap")
    if mode == "constant":
        return np.pad(arr, pad_width, mode="constant", constant_values=cval)
    if mode == "nearest":
        return np.pad(arr, pad_width, mode="edge")
    raise ValueError(f"Unsupported boundary mode: {mode!r}")


def uniform_filter1d(x, size: int, axis: int = -1, mode: str = "reflect", cval: float = 0.0, origin: int = 0):
    """Exact 1D moving average matching scipy.ndimage.uniform_filter1d."""
    arr = np.asarray(x)
    if size <= 1 or arr.size == 0:
        return arr.copy()
    ax = axis % arr.ndim
    if ax != 0:
        arr = np.moveaxis(arr, ax, 0)
    left = size // 2 + origin
    right = size - 1 - left
    padded = _pad_1d(arr, left, right, mode, cval=cval)
    cs = np.empty((len(padded) + 1, *padded.shape[1:]), dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(padded, axis=0, dtype=np.float64, out=cs[1:])
    out = ((cs[size:] - cs[:-size]) / size).astype(arr.dtype, copy=False)
    if ax != 0:
        out = np.moveaxis(out, 0, ax)
    return out


def _extrema_filter1d(x, size: int, *, maximum: bool, axis: int = -1, mode: str = "reflect",
                      cval: float = 0.0, origin: int = 0):
    """Exact O(N) sliding window min/max (van Herk-Gil-Werman) matching scipy.ndimage."""
    arr = np.asarray(x)
    if size <= 1 or arr.size == 0:
        return arr.copy()
    ax = axis % arr.ndim
    if ax != 0:
        arr = np.moveaxis(arr, ax, 0)
    n = arr.shape[0]
    left = size // 2 + origin
    right = size - 1 - left
    padded = _pad_1d(arr, left, right, mode, cval=cval)
    m = padded.shape[0]
    rem = m % size
    if rem:
        extra = size - rem
        pad_tail = ((0, extra),) + ((0, 0),) * (padded.ndim - 1)
        work = np.pad(padded, pad_tail, mode="edge")
    else:
        work = padded
    n_blocks = work.shape[0] // size
    blocks = work.reshape(n_blocks, size, *work.shape[1:])
    acc = np.maximum.accumulate if maximum else np.minimum.accumulate
    combine = np.maximum if maximum else np.minimum
    prefix = acc(blocks, axis=1).reshape(-1, *work.shape[1:])
    suffix = acc(blocks[:, ::-1], axis=1)[:, ::-1].reshape(-1, *work.shape[1:])
    out = combine(suffix[:n], prefix[size - 1 : size - 1 + n])
    if ax != 0:
        out = np.moveaxis(out, 0, ax)
    return out


def maximum_filter1d(x, size: int, axis: int = -1, mode: str = "reflect", cval: float = 0.0, origin: int = 0):
    return _extrema_filter1d(x, size, maximum=True, axis=axis, mode=mode, cval=cval, origin=origin)


def minimum_filter1d(x, size: int, axis: int = -1, mode: str = "reflect", cval: float = 0.0, origin: int = 0):
    return _extrema_filter1d(x, size, maximum=False, axis=axis, mode=mode, cval=cval, origin=origin)


def gaussian_filter1d(x, sigma: float, axis: int = -1, mode: str = "reflect", cval: float = 0.0,
                      truncate: float = 4.0):
    """Exact 1D Gaussian filter matching scipy.ndimage.gaussian_filter1d (order=0)."""
    arr = np.asarray(x)
    ax = axis % arr.ndim
    if ax != 0:
        arr = np.moveaxis(arr, ax, 0)
    radius = int(truncate * float(sigma) + 0.5)
    if radius <= 0 or arr.size == 0:
        out = arr.copy()
        return np.moveaxis(out, 0, ax) if ax != 0 else out
    k = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * (k / float(sigma)) ** 2)
    weights /= weights.sum()
    padded = _pad_1d(arr.astype(np.float64, copy=False), radius, radius, mode, cval=cval)
    if padded.ndim == 1:
        out = np.convolve(padded, weights, mode="valid")
    else:
        flat = padded.reshape(padded.shape[0], -1)
        out = np.column_stack([np.convolve(flat[:, j], weights, mode="valid") for j in range(flat.shape[1])])
        out = out.reshape(arr.shape)
    out = out.astype(arr.dtype, copy=False)
    return np.moveaxis(out, 0, ax) if ax != 0 else out


def binary_closing_1d(x, size: int):
    """Exact 1D binary closing matching scipy.ndimage.binary_closing(x, np.ones(size))."""
    mask = np.asarray(x, dtype=bool)
    if size <= 1 or mask.size == 0:
        return mask.copy()
    # In scipy.ndimage, binary_dilation uses the reflected structuring element
    # (for even sizes, origin=-1), while binary_closing's subsequent erosion uses origin=0.
    dilate_origin = -1 if (size % 2 == 0) else 0
    dilated = maximum_filter1d(mask, size, axis=0, mode="constant", cval=False, origin=dilate_origin)
    return minimum_filter1d(dilated, size, axis=0, mode="constant", cval=False, origin=0)


def _local_maxima_1d(x: np.ndarray) -> np.ndarray:
    """Exact port of scipy.signal._peak_finding_utils._local_maxima_1d (returns midpoints)."""
    n = len(x)
    if n < 3:
        return np.empty(0, dtype=np.intp)
    # Strict interior peaks (fast path for majority of cases without plateaus)
    gt_left = x[1:-1] > x[:-2]
    gt_right = x[1:-1] > x[2:]
    eq_right = x[1:-1] == x[2:]
    strict = np.flatnonzero(gt_left & gt_right) + 1
    plat_starts = np.flatnonzero(gt_left & eq_right) + 1
    if len(plat_starts) == 0:
        return strict
    mids = []
    for s in plat_starts.tolist():
        val = x[s]
        e = s + 1
        while e < n - 1 and x[e] == val:
            e += 1
        if x[e] < val:
            mids.append((s + e - 1) // 2)
    if not mids:
        return strict
    return np.sort(np.concatenate((strict, np.asarray(mids, dtype=np.intp))))


def find_peaks_1d(x, *, height=None, distance=None, prominence=None):
    """Exact 1D peak finder matching scipy.signal.find_peaks for height, distance, and prominence."""
    from .rating_v7 import _native_lib

    arr = np.ascontiguousarray(x, dtype=np.float64)
    peaks = np.ascontiguousarray(_local_maxima_1d(arr), dtype=np.int64)
    if len(peaks) == 0:
        return peaks, {}
    if height is not None:
        peaks = np.ascontiguousarray(peaks[arr[peaks] >= height], dtype=np.int64)
        if len(peaks) == 0:
            return peaks, {}
    if distance is not None:
        dist = int(np.ceil(distance))
        if dist > 1 and len(peaks) > 1:
            order = np.ascontiguousarray(np.argsort(arr[peaks]), dtype=np.int64)
            keep = np.empty(len(peaks), dtype=np.uint8)
            _native_lib().select_peak_distance(peaks.ctypes.data, order.ctypes.data, len(peaks), dist, keep.ctypes.data)
            peaks = np.ascontiguousarray(peaks[keep.astype(bool)], dtype=np.int64)
            if len(peaks) == 0:
                return peaks, {}
    if prominence is not None:
        proms = np.empty(len(peaks), dtype=np.float64)
        _native_lib().peak_prominences(arr.ctypes.data, len(arr), peaks.ctypes.data, len(peaks), proms.ctypes.data)
        peaks = peaks[proms >= prominence]
    return peaks, {}


def savgol_linear(x, window_length: int) -> np.ndarray:
    """Exact polyorder=1 Savitzky-Golay filter matching scipy.signal.savgol_filter(x, w, 1)."""
    arr = np.asarray(x, dtype=np.float64)
    w = int(window_length)
    if w <= 1 or len(arr) == 0:
        return arr.copy()
    h = w // 2
    out = np.empty_like(arr)
    # Interior: direct convolution avoids cumulative-sum drift on large timestamps.
    out[h : len(arr) - h] = np.convolve(arr, np.full(w, 1.0 / w, dtype=np.float64), mode="valid")
    # Edges: degree-1 OLS on first/last window evaluated at edge positions.
    t = np.arange(w, dtype=np.float64) - h
    denom = float(t @ t)
    for dst, seg, eval_t in (
        (slice(0, h), arr[:w], t[:h]),
        (slice(len(arr) - h, len(arr)), arr[-w:], t[w - h :]),
    ):
        mean = float(seg.mean())
        slope = float((seg @ t) / denom)
        out[dst] = mean + slope * eval_t
    return out
