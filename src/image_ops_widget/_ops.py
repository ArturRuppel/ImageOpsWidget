"""Operation registry and implementations.

All heavy lifting uses OpenCV (cv2) and scipy. No external project dependencies.
Each op function receives a 2-D (or N-D for full_array ops) numpy array and
returns an array of the same shape (unless shape_changes=True).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Generator, Literal

import numpy as np

LayerKind = Literal["image", "labels", "both"]


# ── Parameter spec ─────────────────────────────────────────────────────────

@dataclass
class ParamSpec:
    name: str
    label: str
    kind: Literal["int", "float", "choice", "text"]
    default: Any
    minimum: float = 0.0
    maximum: float = 100.0
    step: float = 1.0
    decimals: int = 2
    choices: list[str] = field(default_factory=list)


# ── Op definition ──────────────────────────────────────────────────────────

@dataclass
class OpDef:
    key: str
    name: str
    group: str
    layer_kind: LayerKind
    params: list[ParamSpec]
    fn: Callable
    full_array: bool = False   # fn receives the full N-D array, not per-slice
    shape_changes: bool = False  # output shape may differ from input


# ── dtype helpers ──────────────────────────────────────────────────────────

def _f32(arr: np.ndarray) -> np.ndarray:
    return arr.astype(np.float32)


def _norm(arr: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Normalize to [0, 1] float32. Returns (normalized, original_min, original_max)."""
    mn, mx = float(arr.min()), float(arr.max())
    if mx == mn:
        return np.zeros_like(arr, dtype=np.float32), mn, mx
    return (arr.astype(np.float32) - mn) / (mx - mn), mn, mx


def _denorm(f: np.ndarray, mn: float, mx: float, dtype: np.dtype) -> np.ndarray:
    out = f * (mx - mn) + mn
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.round(np.clip(out, info.min, info.max)).astype(dtype)
    return out.astype(dtype)


def _kernel(radius: int):
    import cv2
    r = max(1, int(radius))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _to_u8(arr: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.normalize(_f32(arr), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


# ── Morphological ops (image + labels) ────────────────────────────────────

def _morph(arr: np.ndarray, cv2_op: int, radius: int) -> np.ndarray:
    import cv2
    orig = arr.dtype
    f = _f32(arr)
    out = cv2.morphologyEx(f, cv2_op, _kernel(radius))
    return np.round(out).astype(orig) if np.issubdtype(orig, np.integer) else out.astype(orig)


def erode(arr: np.ndarray, *, radius: int = 1) -> np.ndarray:
    import cv2
    orig = arr.dtype
    out = cv2.erode(_f32(arr), _kernel(radius))
    return np.round(out).astype(orig) if np.issubdtype(orig, np.integer) else out.astype(orig)


def dilate(arr: np.ndarray, *, radius: int = 1) -> np.ndarray:
    import cv2
    orig = arr.dtype
    out = cv2.dilate(_f32(arr), _kernel(radius))
    return np.round(out).astype(orig) if np.issubdtype(orig, np.integer) else out.astype(orig)


def morph_open(arr: np.ndarray, *, radius: int = 1) -> np.ndarray:
    import cv2
    return _morph(arr, cv2.MORPH_OPEN, radius)


def morph_close(arr: np.ndarray, *, radius: int = 1) -> np.ndarray:
    import cv2
    return _morph(arr, cv2.MORPH_CLOSE, radius)


def fill_holes(arr: np.ndarray) -> np.ndarray:
    from scipy import ndimage as ndi
    return ndi.binary_fill_holes(arr.astype(bool)).astype(arr.dtype)


def _smooth_contour_spline(contour: np.ndarray, smoothness: float) -> np.ndarray:
    from scipy.interpolate import UnivariateSpline
    if len(contour) < 4:
        return contour
    contour_closed = np.vstack([contour, contour[0:1]])
    t = np.arange(len(contour_closed))
    try:
        s_val = smoothness * len(contour) ** 2
        k = min(3, len(contour_closed) - 1)
        spl_row = UnivariateSpline(t, contour_closed[:, 0], s=s_val, k=k)
        spl_col = UnivariateSpline(t, contour_closed[:, 1], s=s_val, k=k)
        t_smooth = np.linspace(0, len(contour) - 1, len(contour) * 2)
        return np.column_stack([spl_row(t_smooth), spl_col(t_smooth)])
    except Exception:
        return contour


def smooth_boundary(arr: np.ndarray, *, smoothness: float = 0.5) -> np.ndarray:
    """Smooth label boundaries via per-label spline contour fitting."""
    from skimage.measure import find_contours
    from skimage.draw import polygon
    H, W = arr.shape[-2], arr.shape[-1]
    result = np.zeros_like(arr)
    for label_id in np.unique(arr):
        if label_id == 0:
            continue
        mask = (arr == label_id).astype(np.uint8)
        contours = find_contours(mask, level=0.5)
        if not contours:
            result[arr == label_id] = label_id
            continue
        contour = contours[0]
        if len(contour) > 3:
            smoothed = _smooth_contour_spline(contour, smoothness=float(smoothness))
            try:
                rows = np.clip(smoothed[:, 0].astype(int), 0, H - 1)
                cols = np.clip(smoothed[:, 1].astype(int), 0, W - 1)
                rr, cc = polygon(rows, cols, shape=(H, W))
                result[rr, cc] = label_id
            except Exception:
                result[arr == label_id] = label_id
        else:
            result[arr == label_id] = label_id
    return result


def remove_small_labels(arr: np.ndarray, *, min_area: int = 100) -> np.ndarray:
    """Zero out labels whose pixel count is below min_area."""
    ids, counts = np.unique(arr, return_counts=True)
    small = ids[(ids != 0) & (counts < min_area)]
    if small.size == 0:
        return arr
    result = arr.copy()
    result[np.isin(arr, small)] = 0
    return result


# ── Filter ops (image) ────────────────────────────────────────────────────

def gaussian_blur(arr: np.ndarray, *, sigma: float = 1.0) -> np.ndarray:
    import cv2
    f, mn, mx = _norm(arr)
    out = cv2.GaussianBlur(f, (0, 0), float(sigma))
    return _denorm(out, mn, mx, arr.dtype)


def median_filter(arr: np.ndarray, *, radius: int = 1) -> np.ndarray:
    import cv2
    ksize = 2 * max(1, int(radius)) + 1
    f, mn, mx = _norm(arr)
    out = cv2.medianBlur(f, ksize)
    return _denorm(out, mn, mx, arr.dtype)


def bilateral_filter(arr: np.ndarray, *, sigma_color: float = 0.1, sigma_space: float = 3.0) -> np.ndarray:
    import cv2
    f, mn, mx = _norm(arr)
    out = cv2.bilateralFilter(f, d=-1, sigmaColor=float(sigma_color), sigmaSpace=float(sigma_space))
    return _denorm(out, mn, mx, arr.dtype)


# ── Threshold ops (image) ─────────────────────────────────────────────────

def threshold_otsu(arr: np.ndarray) -> np.ndarray:
    import cv2
    _, out = cv2.threshold(_to_u8(arr), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return out.astype(arr.dtype)


def threshold_triangle(arr: np.ndarray) -> np.ndarray:
    import cv2
    _, out = cv2.threshold(_to_u8(arr), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
    return out.astype(arr.dtype)


def threshold_manual(arr: np.ndarray, *, value: float = 0.5) -> np.ndarray:
    return (arr > float(value)).astype(arr.dtype)


def threshold_percentile(arr: np.ndarray, *, percentile: float = 50.0) -> np.ndarray:
    thresh = np.percentile(arr, float(percentile))
    return (arr > thresh).astype(arr.dtype)


def threshold_li(arr: np.ndarray) -> np.ndarray:
    from skimage.filters import threshold_li as ski_li
    thresh = ski_li(arr)
    return (arr > thresh).astype(arr.dtype)


def threshold_yen(arr: np.ndarray) -> np.ndarray:
    from skimage.filters import threshold_yen as ski_yen
    thresh = ski_yen(arr)
    return (arr > thresh).astype(arr.dtype)


# ── Contrast ops (image) ──────────────────────────────────────────────────

def contrast_stretch(arr: np.ndarray, *, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    lo = float(np.percentile(arr, float(p_low)))
    hi = float(np.percentile(arr, float(p_high)))
    orig_min, orig_max = float(arr.min()), float(arr.max())
    f = np.clip(_f32(arr), lo, hi)
    if hi > lo:
        f = (f - lo) / (hi - lo)
    return _denorm(f, orig_min, orig_max, arr.dtype)


def gamma_correction(arr: np.ndarray, *, gamma: float = 1.0) -> np.ndarray:
    f, mn, mx = _norm(arr)
    out = np.power(np.clip(f, 1e-8, 1.0), float(gamma))
    return _denorm(out, mn, mx, arr.dtype)


def clahe(arr: np.ndarray, *, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    import cv2
    f, mn, mx = _norm(arr)
    u16 = (f * 65535.0).astype(np.uint16)
    c = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_size), int(tile_size)),
    )
    out = c.apply(u16).astype(np.float32) / 65535.0
    return _denorm(out, mn, mx, arr.dtype)


# ── Geometry ops (full array) ─────────────────────────────────────────────

def resize_scale(arr: np.ndarray, *, scale: float = 1.0) -> np.ndarray:
    """Resize the last two axes by a uniform scale factor."""
    import cv2
    if arr.ndim < 2:
        return arr
    s = float(scale)
    h, w = arr.shape[-2], arr.shape[-1]
    new_h, new_w = max(1, int(round(h * s))), max(1, int(round(w * s)))
    orig = arr.dtype
    interp = cv2.INTER_NEAREST if np.issubdtype(orig, np.integer) else cv2.INTER_LINEAR

    if arr.ndim == 2:
        return cv2.resize(_f32(arr), (new_w, new_h), interpolation=interp).astype(orig)

    leading = arr.shape[:-2]
    result = np.empty((*leading, new_h, new_w), dtype=orig)
    for idx in np.ndindex(*leading):
        result[idx] = cv2.resize(_f32(arr[idx]), (new_w, new_h), interpolation=interp).astype(orig)
    return result


def flip_axis(arr: np.ndarray, *, axis: int = 0) -> np.ndarray:
    return np.flip(arr, axis=int(axis)).copy()


def rotate90(arr: np.ndarray, *, times: int = 1) -> np.ndarray:
    """Rotate 90° in the last two (spatial) dimensions."""
    return np.rot90(arr, k=int(times), axes=(-2, -1)).copy()


def transpose_axes(arr: np.ndarray, *, order: str = "") -> np.ndarray:
    """Reorder axes. order is comma-separated indices, e.g. '0,2,1,3'."""
    s = order.strip()
    if not s:
        raise ValueError("Provide an axis order like '0,2,1' or '2,0,1,3'")
    try:
        perm = [int(x.strip()) for x in s.split(",")]
    except ValueError:
        raise ValueError(f"Cannot parse axis order: {order!r}")
    if sorted(perm) != list(range(arr.ndim)):
        raise ValueError(
            f"Axis order {perm} is not a valid permutation for a {arr.ndim}-D array"
        )
    return np.transpose(arr, perm).copy()


# ── Registry ───────────────────────────────────────────────────────────────

GROUPS: list[str] = ["Morphology", "Filters", "Thresholding", "Contrast", "Geometry"]

P = ParamSpec

OPS: dict[str, OpDef] = {
    # ── Morphology ──────────────────────────────────────────────────────
    "erode": OpDef("erode", "Erode", "Morphology", "both",
        [P("radius", "Radius", "int", 1, 1, 50, 1)], erode),

    "dilate": OpDef("dilate", "Dilate", "Morphology", "both",
        [P("radius", "Radius", "int", 1, 1, 50, 1)], dilate),

    "open": OpDef("open", "Open", "Morphology", "both",
        [P("radius", "Radius", "int", 1, 1, 50, 1)], morph_open),

    "close": OpDef("close", "Close", "Morphology", "both",
        [P("radius", "Radius", "int", 1, 1, 50, 1)], morph_close),

    "fill_holes": OpDef("fill_holes", "Fill Holes", "Morphology", "both", [], fill_holes),

    "smooth_boundary": OpDef("smooth_boundary", "Smooth Boundary", "Morphology", "labels",
        [P("smoothness", "Smoothness", "float", 0.5, 0.0, 1.0, 0.05, decimals=2)],
        smooth_boundary),

    "remove_small_labels": OpDef("remove_small_labels", "Remove Small Labels", "Morphology", "labels",
        [P("min_area", "Min Area (px)", "int", 100, 1, 1_000_000, 1)],
        remove_small_labels),

    # ── Filters ─────────────────────────────────────────────────────────
    "gaussian_blur": OpDef("gaussian_blur", "Gaussian Blur", "Filters", "image",
        [P("sigma", "Sigma", "float", 1.0, 0.1, 50.0, 0.1, decimals=1)],
        gaussian_blur),

    "median_filter": OpDef("median_filter", "Median Filter", "Filters", "image",
        [P("radius", "Radius (px)", "int", 1, 1, 30, 1)], median_filter),

    "bilateral_filter": OpDef("bilateral_filter", "Bilateral Filter", "Filters", "image",
        [
            P("sigma_color", "σ Color", "float", 0.1, 0.01, 2.0, 0.01, decimals=2),
            P("sigma_space", "σ Space", "float", 3.0, 0.5, 50.0, 0.5, decimals=1),
        ], bilateral_filter),

    # ── Thresholding ─────────────────────────────────────────────────────
    "threshold_otsu": OpDef("threshold_otsu", "Otsu", "Thresholding", "image", [], threshold_otsu),

    "threshold_triangle": OpDef("threshold_triangle", "Triangle", "Thresholding", "image", [], threshold_triangle),

    "threshold_li": OpDef("threshold_li", "Li", "Thresholding", "image", [], threshold_li),

    "threshold_yen": OpDef("threshold_yen", "Yen", "Thresholding", "image", [], threshold_yen),

    "threshold_manual": OpDef("threshold_manual", "Manual", "Thresholding", "image",
        [P("value", "Threshold", "float", 0.5, -1e6, 1e6, 0.01, decimals=4)],
        threshold_manual),

    "threshold_percentile": OpDef("threshold_percentile", "Percentile", "Thresholding", "image",
        [P("percentile", "Percentile %", "float", 50.0, 0.0, 100.0, 1.0, decimals=1)],
        threshold_percentile),

    # ── Contrast ─────────────────────────────────────────────────────────
    "contrast_stretch": OpDef("contrast_stretch", "Contrast Stretch", "Contrast", "image",
        [
            P("p_low",  "Low %",  "float", 1.0,  0.0, 49.9, 0.5, decimals=1),
            P("p_high", "High %", "float", 99.0, 50.1, 100.0, 0.5, decimals=1),
        ], contrast_stretch),

    "gamma": OpDef("gamma", "Gamma Correction", "Contrast", "image",
        [P("gamma", "Gamma", "float", 1.0, 0.05, 10.0, 0.05, decimals=2)],
        gamma_correction),

    "clahe": OpDef("clahe", "CLAHE", "Contrast", "image",
        [
            P("clip_limit", "Clip limit", "float", 2.0, 0.1, 20.0, 0.1, decimals=1),
            P("tile_size",  "Tile size",  "int",   8,   2,   64,   2),
        ], clahe),

    # ── Geometry ─────────────────────────────────────────────────────────
    "resize": OpDef("resize", "Resize (scale)", "Geometry", "both",
        [P("scale", "Scale", "float", 1.0, 0.05, 20.0, 0.05, decimals=2)],
        resize_scale, full_array=True, shape_changes=True),

    "flip": OpDef("flip", "Flip", "Geometry", "both",
        [P("axis", "Axis index", "int", 0, 0, 10, 1)],
        flip_axis, full_array=True),

    "rotate90": OpDef("rotate90", "Rotate 90°", "Geometry", "both",
        [P("times", "Times", "int", 1, 1, 3, 1)],
        rotate90, full_array=True),

    "transpose": OpDef("transpose", "Transpose", "Geometry", "both",
        [P("order", "New axis order (e.g. 0,2,1)", "text", "")],
        transpose_axes, full_array=True, shape_changes=True),
}


# ── Apply helpers ──────────────────────────────────────────────────────────

def apply_op(op_key: str, arr: np.ndarray, spatial_axes: list[int], **params) -> np.ndarray:
    """Apply op to arr, iterating over non-spatial axes."""
    op = OPS[op_key]
    arr = np.asarray(arr)

    if op.full_array:
        return op.fn(arr, **params)

    all_axes = set(range(arr.ndim))
    iter_axes = sorted(all_axes - set(spatial_axes))

    if not iter_axes:
        return op.fn(arr, **params)

    result = arr.copy()
    iter_shape = tuple(arr.shape[ax] for ax in iter_axes)
    for idx in np.ndindex(*iter_shape):
        slc = [slice(None)] * arr.ndim
        for ax, i in zip(iter_axes, idx):
            slc[ax] = i
        slc = tuple(slc)
        result[slc] = op.fn(arr[slc], **params)
    return result


def apply_op_with_progress(
    op_key: str,
    arr: np.ndarray,
    spatial_axes: list[int],
    **params,
) -> Generator[tuple[int, int, str], None, np.ndarray]:
    """
    Like apply_op but yields (done, total, label) for progress reporting.
    The final return value carries the result array (accessed via StopIteration.value
    inside a thread_worker, or via the 'returned' signal).
    """
    op = OPS[op_key]
    arr = np.asarray(arr)

    if op.full_array:
        result = op.fn(arr, **params)
        yield (1, 1, "done")
        return result

    all_axes = set(range(arr.ndim))
    iter_axes = sorted(all_axes - set(spatial_axes))

    if not iter_axes:
        result = op.fn(arr, **params)
        yield (1, 1, "done")
        return result

    result = arr.copy()
    iter_shape = tuple(arr.shape[ax] for ax in iter_axes)
    total = int(np.prod(iter_shape))

    for n, idx in enumerate(np.ndindex(*iter_shape)):
        slc = [slice(None)] * arr.ndim
        for ax, i in zip(iter_axes, idx):
            slc[ax] = i
        slc = tuple(slc)
        result[slc] = op.fn(arr[slc], **params)
        yield (n + 1, total, str(idx))

    return result
