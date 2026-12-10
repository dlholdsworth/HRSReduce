"""
Order rectification in ONE resampling.

This maps every output pixel straight back to the raw frame:

    x_src(x, dy) = x + dy * tilt(x) + dy**2 * shear(x)
    y_src(x, dy) = y_trace(x_src) + dy

with dy the row offset from the order centre, and interpolates the raw frame
ONCE at that position (bilinear by default, Lanczos optional).  With a tilt the
trace is taken at the source column, so consecutive output rows of one column
are h = 1 + y_trace' * tilt apart in the raw frame, not exactly 1.  An interpolating 
kernel sampled at such a step does not conserve the
column sum: Lanczos-2, renormalised per output pixel, leaves a ripple of up to
0.8 % peak to peak that follows the sub-pixel phase of the trace, in flats and
science alike.  The "<kernel>_overlap" kernels avoid it: the kernel along x, and
across the slit the exact interval overlap of each output row's source interval
[y_src - h/2, y_src + h/2], so the rows tile the column and its sum is the flux
between the first and last edge.  When no tilt
is given the result is a plain vertical rectification (x untouched, y shifted
by the trace), which is what the slit-tilt measurement should be run on.
When a tilt solution is given (the *_Curvature.npz written by
slit_correction.py) the rectified image comes out straight, and it is
written as both RECT and STRAIGHT so that the rest of the pipeline runs
unchanged (SlitCorrection sees STRAIGHT and does nothing).

The variance (VAR extension, if present) and the bad-pixel mask are mapped
with the same weights and written as RECT_VAR and RECT_MASK (RECT_VAR keeps the input
noise power, so sums over its pixels, i.e. extracted spectra, carry the right variance).

Constructor:
    OrderRectification(sci_frame, flat_frame, order_trace_file, sarm, mode,
                       base_dir, super_arc=None, processes=None,
                       mapping_cache_dir=None,
                       tilt_file=None, kernel="linear", overwrite=False)

    tilt_file : *_Curvature.npz from slit_correction (tilt[n_row, n_col],
                shear[...], trace_rows[n_row] = the row of the order trace
                of each tilt row); None -> vertical rectification only.
    kernel    : "linear" (bilinear, no overshoot) or "lanczos2" / "lanczos3"
                (sharper, small ringing beside bright lines), or one of these
                with "_overlap" ("lanczos2_overlap", the pipeline default): the
                kernel along x, flux-conserving interval overlap across the slit.
    overwrite : replace an existing RECT/STRAIGHT instead of returning early
                (needed to re-rectify the arc once its tilt is known).

Scattered light of SCIENCE frames (other frame types are not touched here) is removed before the resampling
with the trace-masked model, science variant (hrsreduce.utils.scattered_light): it samples the gaps the trace
leaves clear, so light in the second fibre (sky, reference lamp) is not taken for background.  What was done is
written to the primary header (BKGTYPE, BKGMETH, BKGNODE, BKGRMS, BKGSHIFT, BKGFLAG).

Typical use (per mode, per night, no super arc):
    rect = OrderRectification(arc, flat, trace, arm, mode, base_dir, super_arc=arc).perform()
    SlitCorrection(arc, 'RECT', rect, arm[0], mode, base_dir, night, super_arc=arc).correct()
    tilt = os.path.splitext(arc)[0] + '_Curvature.npz'
    OrderRectification(arc, flat, trace, arm, mode, base_dir, super_arc=arc, tilt_file=tilt, overwrite=True).perform()
    for frame in flats + arcs + science:
        OrderRectification(frame, flat, trace, arm, mode, base_dir, super_arc=arc, tilt_file=tilt).perform()
"""

from __future__ import annotations

import glob
import logging
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from hrsreduce.utils.scattered_light import fit_background, header_cards
from hrsreduce.utils.provenance import stamp, is_current

logger = logging.getLogger(__name__)

# Extensions derived from RECT (extraction, normalisation, wavelengths): dropped when RECT is made again, so that the
# steps that read them rebuild them from the new RECT instead of reusing results of the old one.
DERIVED_FROM_RECT = ("NORMALISED", "FIBRE_U", "FIBRE_L", "FIBRE_U_VAR", "FIBRE_L_VAR", "BLAZE_U", "BLAZE_L",
                     "BLAZE_U_VAR", "BLAZE_L_VAR", "WAVE_U", "WAVE_L", "WAVE_U_PRE", "WAVE_L_PRE")


def _lanczos(t: np.ndarray, a: int) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    inside = np.abs(t) < a
    tt = t[inside]
    with np.errstate(invalid="ignore", divide="ignore"):
        out[inside] = np.where(tt == 0, 1.0, np.sinc(tt) * np.sinc(tt / a))
    return out


def _kernel_weights(frac: np.ndarray, kernel: str):
    """Weights and integer offsets of a separable 1-D kernel at fractional position ``frac``
    (0 <= frac < 1) relative to the floor pixel.  Returns (offsets[list], weights[list of arrays])."""
    if kernel == "linear":
        return [0, 1], [1.0 - frac, frac]
    if kernel.startswith("lanczos"):
        a = int(kernel[-1])
        offsets = list(range(-a + 1, a + 1))
        weights = [_lanczos(frac - k, a) for k in offsets]
        norm = np.sum(weights, axis=0)
        weights = [w / np.where(norm == 0, 1.0, norm) for w in weights]
        return offsets, weights
    raise ValueError(f"unknown kernel {kernel!r}")


def _overlap_weights(y_src: np.ndarray):
    """Interval-overlap weights across the slit for the "<kernel>_overlap" kernels.

    Output row j of a column (axis 0 of ``y_src``) takes the flux in [y_src - h/2, y_src + h/2] of the source column,
    h = |d y_src / d row| the local step between output rows, with source pixels centred on integer rows.  The
    intervals of consecutive rows touch, so every source pixel gives exactly its full value to the rows of the
    column and the column sum is independent of the trace's sub-pixel phase.  The weights of one output pixel sum
    to h.  Returns (nearest source row, offsets, weights)."""
    h = np.abs(np.gradient(y_src, axis=0)) if y_src.shape[0] > 1 else np.ones_like(y_src)
    c = np.floor(y_src + 0.5)
    lo, hi = y_src - h / 2.0, y_src + h / 2.0
    offsets = [-1, 0, 1]                              # enough for h < 2
    weights = [np.clip(np.minimum(hi, c + k + 0.5) - np.maximum(lo, c + k - 0.5), 0.0, None) for k in offsets]
    return c.astype(int), offsets, weights


def resample_strip(data: np.ndarray, var: np.ndarray | None, mask: np.ndarray,
                   x_src: np.ndarray, y_src: np.ndarray, kernel: str = "linear"):
    """Sample ``data`` at the (non-integer) positions (x_src, y_src) with a separable kernel.
    Masked source pixels contribute zero (as in the original polygon mapping) and flag the
    output pixel.  The variance is propagated with the (signed) kernel weights, not their squares:
    resampling correlates neighbouring output pixels, so the squared-weight rule gives the variance
    of one output pixel on its own (about half the input noise power for Lanczos-2) and under-
    estimates every sum over pixels, which is what the extraction forms.  With the weights summing
    to one per output pixel the propagated noise power equals the input's, so extracted variances
    are right; the small negative Lanczos lobes are harmless on the smooth variance maps and the
    result is clipped at zero by the caller.  All arrays have the shape of x_src/y_src on output.

    "<kernel>_overlap": ``kernel`` along x and the interval overlap of _overlap_weights across the slit (rows on
    axis 0 of y_src).  Its weights per output pixel sum to the row step h, and every source pixel's weights along
    the column sum to one, so the propagated variance of a column sum is again exactly the input's."""
    ny, nx = data.shape
    overlap = kernel.endswith("_overlap")
    fx = np.floor(x_src)
    ox, wx = _kernel_weights(x_src - fx, kernel[:-len("_overlap")] if overlap else kernel)
    ix0 = fx.astype(int)
    if overlap:
        iy0, oy, wy = _overlap_weights(y_src)
        expect = np.sum(wy, axis=0)                 # h per output pixel (the x weights sum to one)
    else:
        fy = np.floor(y_src)
        oy, wy = _kernel_weights(y_src - fy, kernel)
        iy0 = fy.astype(int); expect = 1.0
    out = np.zeros(x_src.shape); outv = np.zeros(x_src.shape) if var is not None else None
    outm = np.zeros(x_src.shape, dtype=bool); cover = np.zeros(x_src.shape)
    for ky, wyk in zip(oy, wy):
        iy = iy0 + ky; vy = (iy >= 0) & (iy < ny); iyc = np.clip(iy, 0, ny - 1)
        for kx, wxk in zip(ox, wx):
            ix = ix0 + kx; vx = (ix >= 0) & (ix < nx); ixc = np.clip(ix, 0, nx - 1)
            w = wxk * wyk * (vx & vy)
            m = mask[iyc, ixc]
            out += np.where(m, 0.0, w * data[iyc, ixc])
            if var is not None:
                outv += np.where(m, 0.0, w * var[iyc, ixc])          # weights, not squared weights: see the docstring
            outm |= m & (np.abs(w) > 1e-9)
            cover += w
    # pixels whose stencil fell partly outside the detector
    outm |= np.abs(cover - expect) > 1e-6
    return out, outv, outm


class OrderRectification:
    """Rectify (and, with a tilt solution, straighten) the orders in one resampling."""

    NORMAL = 0
    VERTICAL = 1
    NoRECT = 2
    METHOD_NAME = "vertical-onepass"

    def __init__(self, sci_frame: str, flat_frame: str, order_trace_file: str, sarm: str, mode: str,
                 base_dir: str, super_arc: str | None = None, processes: int | None = None,
                 mapping_cache_dir: str | Path | None = None,
                 tilt_file: str | None = None, kernel: str = "linear", overwrite: bool = False):
        self.input_spectrum = sci_frame
        self.input_flat = flat_frame
        self.order_trace_file = order_trace_file
        self.rectification_method = self.VERTICAL
        self.arm = sarm
        self.mode = mode
        self.base_dir = base_dir
        self.logger = logger
        self.super_arc = super_arc
        self.tilt_file = tilt_file
        self.kernel = kernel
        self.overwrite = overwrite
        self._bkg_cards = []
        self.mapping_cache_hit = False

        if self.arm == "Blu":
            self.sarm = "H"; mask_name = "BPM_H.fits"
        elif self.arm == "Red":
            self.sarm = "R"; mask_name = "BPM_R.fits"
        else:
            raise ValueError(f"Unsupported arm: {self.arm}")
        mask_file = os.path.join(".", "hrsreduce", "utils", mask_name)
        if not os.path.isfile(mask_file):                       # run from anywhere, not only the package root
            mask_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "utils", mask_name)
        with fits.open(mask_file, memmap=True) as mask_hdul:
            self._bpm = np.asarray(mask_hdul[0].data, dtype=bool)

        with fits.open(self.input_spectrum, memmap=True) as hdul:
            data = np.ascontiguousarray(hdul[0].data, dtype=np.float64)
            self._spectrum_header = hdul[0].header.copy()
            self._data_type = hdul[0].header["OBSTYPE"]
            self._var = np.ascontiguousarray(hdul["VAR"].data, dtype=np.float64) if "VAR" in hdul else None
        if self._data_type == "Science":
            data = self._subtract_background(data)
        self._data = data
        self._image_shape = data.shape
        if self._bpm.shape != self._image_shape:
            raise ValueError(f"bad-pixel mask shape {self._bpm.shape} does not match the frame {self._image_shape}")

        if not order_trace_file:
            raise ValueError("order_trace_file is required")
        self.order_trace_data = pd.read_csv(order_trace_file, header=0, index_col=0)
        coeff_cols = [c for c in self.order_trace_data.columns if c.startswith("Coeff")]
        self._coeffs = self.order_trace_data[coeff_cols].to_numpy(dtype=float)        # Coeff0 .. CoeffN
        self.o_set = np.arange(self.order_trace_data.shape[0])

        self._tilt = self._shear = None
        self._tilt_lines = "ThAr"                 # what the tilt was measured on; files written before the comb mode are ThAr
        if self.tilt_file:
            with np.load(self.tilt_file, allow_pickle=True) as tf:
                tilt = np.asarray(tf["tilt"], dtype=float)
                shear = np.asarray(tf["shear"], dtype=float) if "shear" in tf.files else np.zeros_like(tilt)
                # The tilt has one row per row of the rectified order table it was measured on. That table lacks the
                # orderlets perform() leaves out (outside the image); trace_rows says which row of the order trace
                # each tilt row belongs to (files written before 1.4.1: one tilt row per row of the trace).
                rows = np.asarray(tf["trace_rows"], dtype=int) if "trace_rows" in tf.files else np.arange(len(self.o_set))
                if "tilt_lines" in tf.files:
                    self._tilt_lines = str(tf["tilt_lines"])
            n_trace, nx = len(self.o_set), self._image_shape[1]
            if tilt.shape != (len(rows), nx) or shear.shape != tilt.shape or rows.min() < 0 or rows.max() >= n_trace:
                raise ValueError(f"tilt solution {self.tilt_file} has shape {tilt.shape}, expected "
                                 f"({len(rows)}, {nx}) for an order trace of {n_trace} rows: different order table?")
            self._tilt = np.full((n_trace, nx), np.nan); self._tilt[rows] = tilt      # NaN: orderlet without a tilt
            self._shear = np.full((n_trace, nx), np.nan); self._shear[rows] = shear


    def _subtract_background(self, data: np.ndarray) -> np.ndarray:
        """Scattered light of a science frame, subtracted (trace-masked model, science variant).

        The model handles a missing or mismatched trace itself (order positions from the frame, or a constant
        level) and says so in its flags.  If it fails altogether the frame goes on as it is.  Every case is logged
        and written to the header (BKGMETH, BKGFLAG), and none of them stops the reduction."""
        try:
            self.logger.info("Subtracting Background (trace-masked model, science variant)...")
            bkg, info = fit_background(data, self.order_trace_file, frame="science",
                                       bpm=self._bpm if self._bpm.shape == data.shape else None)
            self._bkg_cards = [(k, v if not (isinstance(v, float) and not np.isfinite(v)) else "nan", c)
                               for k, v, c in header_cards(info)]
            if info["method"] != "trace":
                self.logger.warning("OrderRectification: scattered light fitted without the order trace (%s)", info["method"])
            if info["flags"]:
                self.logger.info("OrderRectification: scattered-light model flags: %s", ",".join(info["flags"]))
            return np.ascontiguousarray(data - bkg, dtype=np.float64)
        except Exception as e:
            self.logger.warning("OrderRectification: background subtraction failed (%r); frame used as it is", e)
            self._bkg_cards = [("BKGTYPE", "science", "scattered-light model variant: flat or science"),
                               ("BKGMETH", "none", "scattered light from: trace, image or constant"),
                               ("BKGFLAG", "FAILED", "scattered-light model flags")]
            return data

    def _order_geometry(self, i: int, previous=None):
        """Centre row, edges and x range of orderlet ``i`` in the output, as the original module defines
        them: the centre row is floor of the mid-range of the trace (evaluated up to X2 + 1), the edges
        are clipped to the image, and the second orderlet of a pair is pushed up to leave a 2-row gap
        above the first (``previous`` = (y_center, upper) of the first orderlet of the pair)."""
        ny, nx = self._image_shape
        x1, x2 = int(self.order_trace_data["X1"].iloc[i]), int(self.order_trace_data["X2"].iloc[i])
        x = np.arange(max(0, x1), min(nx - 1, x2) + 1)
        y_mid = np.polyval(self._coeffs[i][::-1], x)                       # y of the trace along x
        # the original evaluates the trace up to X2 + 1 (its border column) for the centre row
        y_ext = np.polyval(self._coeffs[i][::-1], np.arange(max(0, x1), min(nx - 1, x2) + 2))
        y_center = int(math.floor(0.5 * (np.amax(y_ext) + np.amin(y_ext))))
        bottom = int(self.order_trace_data["BottomEdge"].iloc[i]); top = int(self.order_trace_data["TopEdge"].iloc[i])
        lower = min(bottom, y_center); upper = min(top, ny - 1 - y_center)
        if previous is not None:
            pre_center, pre_upper = previous
            if y_center < pre_center + pre_upper + lower + 2:
                y_center = pre_center + pre_upper + lower + 2
        return x, y_mid, y_center, lower, upper

    def _rectification_is_done(self) -> bool:
        """Only the presence of the RECT extension in the file itself counts.  The earlier shortcut that
        also accepted an existing <mode>_Master_Wave_<arm><frame>.fits for an arc skipped the rectification
        of a bgo file that had just been rebuilt from raw (no RECT inside), and SlitCorrection then failed
        with "Extension 'RECT' not found" on every night whose wavelength solution already existed."""
        if self.overwrite:
            return False
        with fits.open(self.input_spectrum, memmap=True) as hdul:
            if "RECT" not in hdul:
                return False
            h = hdul["RECT"].header
            tilt = os.path.basename(self.tilt_file) if self.tilt_file else "none"
            same = (is_current(h, 'rect') and str(h.get("RECTTILT", "")).strip() == tilt
                    and str(h.get("RECTTRC", "")).strip() == os.path.basename(str(self.order_trace_file))
                    and str(h.get("RECTKERN", "")).strip() == self.kernel)
        if not same:
            # made by an older recipe, or with another tilt, trace or kernel (e.g. a flat borrowed from another night)
            self.logger.info("OrderRectification: RECT of %s was made by an older recipe or with another tilt, trace or "
                             "kernel; made again", os.path.basename(self.input_spectrum))
        return same


    def perform(self) -> str:
        if self.super_arc is None:
            raise ValueError("super_arc is required to name the rectified order table")
        order_output = os.path.splitext(self.super_arc)[0] + "_Orders_Rect.csv"
        if self._rectification_is_done():
            self.logger.info("OrderRectification: Already done...")
            return order_output

        ny, nx = self._image_shape
        rect = np.zeros((ny, nx)); rect_var = np.zeros((ny, nx)) if self._var is not None else None
        rect_mask = np.zeros((ny, nx), dtype=np.uint8)
        rows = []
        self.logger.info("OrderRectification: one-pass %s rectification of %d orderlets (%s kernel%s)",
                         "straightening" if self._tilt is not None else "vertical", len(self.o_set), self.kernel,
                         f", tilt from {os.path.basename(self.tilt_file)}" if self.tilt_file else "")
        previous = None
        for i in self.o_set:
            x, y_mid, y_center, lower, upper = self._order_geometry(int(i), previous if int(i) % 2 == 1 else None)
            previous = (y_center, upper)
            dy = np.arange(-lower, upper, dtype=float)
            coeff0 = y_center - 20
            to_pos = coeff0 - lower
            if to_pos < 0 or to_pos + dy.size > ny:
                # not in RECT nor in the rectified order table; the tilt measured on that table has no row for it
                self.logger.warning("OrderRectification: orderlet %d falls outside the image, skipped", i)
                continue
            if self._tilt is not None and not np.all(np.isfinite(self._tilt[i, x])):
                self.logger.warning("OrderRectification: orderlet %d has no tilt solution, skipped", i)
                continue
            if self._tilt is not None:
                t = self._tilt[i, x]; s = self._shear[i, x]
                x_src = x[None, :] + dy[:, None] * t[None, :] + dy[:, None] ** 2 * s[None, :]
                # The tilt is measured on the vertically rectified frame R(x, dy) = I(x, y_trace(x) + dy), so the
                # straightened pixel is R(x_src, dy) = I(x_src, y_trace(x_src) + dy): the trace is taken at the
                # source column. Taking it at the output column (as until 1.3.6) shears narrow features by
                # 1/(1 - t y'), up to ~3 % in line flux, with opposite signs at the two ends of an order.
                y_src = np.polyval(self._coeffs[i][::-1], x_src) + dy[:, None]
            else:
                y_src = y_mid[None, :] + dy[:, None]
                x_src = np.broadcast_to(x[None, :].astype(float), y_src.shape)
            strip, strip_var, strip_mask = resample_strip(self._data, self._var, self._bpm, x_src, y_src, self.kernel)
            sl = slice(to_pos, to_pos + strip.shape[0])
            rect[sl, x] += strip                                             
            if rect_var is not None:
                rect_var[sl, x] += np.clip(strip_var, 0.0, None)
            rect_mask[sl, x] |= strip_mask.astype(np.uint8)
            # columns outside the traced span hold no data: bit 2 of RECT_MASK (bit 1 = bad or off-chip pixel)
            rect_mask[sl, :x[0]] |= 2; rect_mask[sl, x[-1] + 1:] |= 2
            rows.append({"order": int(i), "Coeff0": coeff0, "BottomEdge": lower, "TopEdge": upper,
                         "X1": int(x[0]), "X2": int(x[-1])})

        with fits.open(self.input_spectrum) as hdul:
            dropped = [n for n in DERIVED_FROM_RECT if n in hdul]
            for name in ("RECT", "STRAIGHT", "RECT_VAR", "RECT_MASK") + DERIVED_FROM_RECT:
                while name in hdul:
                    del hdul[name]
            if dropped:
                self.logger.info("OrderRectification: extensions made from the old RECT removed, to be rebuilt: %s", ", ".join(dropped))
            hdr = fits.Header()
            hdr["RECTMETH"] = (self.METHOD_NAME, "rectification: vertical, one resampling")
            hdr["RECTKERN"] = (self.kernel, "interpolation kernel")
            hdr["RECTTILT"] = (os.path.basename(self.tilt_file) if self.tilt_file else "none", "slit tilt folded into the mapping")
            hdr["RECTTRC"] = (os.path.basename(str(self.order_trace_file)), "order trace used")
            stamp(hdr, 'rect')
            hdul.append(fits.ImageHDU(data=rect, header=hdr, name="RECT"))
            if self._tilt is not None:
                hdul.append(fits.ImageHDU(data=rect, header=hdr, name="STRAIGHT"))   # already straight: same image
            if rect_var is not None:
                hdul.append(fits.ImageHDU(data=rect_var, name="RECT_VAR"))
            hdul.append(fits.ImageHDU(data=rect_mask, name="RECT_MASK"))
            for key, value, comment in self._bkg_cards:                      # science frames: how the scattered light was removed
                hdul[0].header[key] = (value, comment)
            if self.tilt_file:                                               # kept in the product, which drops the RECT extension
                hdul[0].header["TILTFILE"] = (os.path.basename(self.tilt_file), "slit tilt solution used")
                hdul[0].header["TILTLINE"] = (self._tilt_lines, "lines the tilt was measured on: ThAr or LFC")
            hdul.writeto(self.input_spectrum, overwrite=True)

        pd.DataFrame(rows).to_csv(order_output)
        return order_output


__all__ = ["OrderRectification", "resample_strip"]
