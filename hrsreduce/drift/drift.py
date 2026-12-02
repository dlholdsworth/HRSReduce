"""
Drift of the High Stability mode from the simultaneous ThAr.

In HS the star is in fibre O (extracted as FIBRE_L) and fibre P (FIBRE_U) carries reference light: the ThAr lamp or
the laser comb. During a science exposure the ThAr lamp on the HS stage is switched on for the
first FLASH_S seconds. The position of those ThAr lines against the night's 'ThAr->Fibre P' arc (the same lamp through
the same fibre, taken minutes from the arc that gives the wavelength solution) is the drift of the spectrograph since
the calibration, as it was at the start of the exposure.

The fibres can be the other way round (star in P, ThAr in O: the usual set-up until July 2019, and some frames of
2020-2023). The reference fibre of a frame is therefore an argument (`fibre`, from hrsreduce/utils/fibre_id.py); with
the ThAr in fibre O the zero point is the night's 'ThAr->Fibre O' arc. REF_FIBRE and STAR_FIBRE are the usual roles.

    reference_lines     the lines of the reference arc: isolated, unsaturated, bright
    match_lines         shift of each of those lines in another frame, by template matching
    combine             robust weighted mean of the line shifts, in m/s, with a plane in (x, order)
    foreign_lines       number of lines in a spectrum that the ThAr lamp does not explain (a laser comb gives thousands)
    DriftReference      a one-fibre ThAr arc ('ThAr->Fibre P' or 'ThAr->Fibre O'): its reference-fibre spectrum and line list
    DriftReferences     picks the reference arc that goes with each Master Wave of a night
    SimultaneousDrift   the pipeline step for one science frame: measures the drift, writes the header cards and,
                        when the drift is applied (DRIFTFLG OK or POOR FIT), the extensions WAVE_L_DRIFT and
                        WAVE_U_DRIFT

Three things are needed for a drift good to about 1 m/s (tests of 2026-12-01 on 2023-2026 nights):

  - The zero point is the 'ThAr->Fibre P' arc. Against the 'Reference Fibre' arc, which lights both fibres through
    another path, the same lines sit up to 100 m/s away, with a slope along the order.
  - The reference fibre is extracted by a plain sum, in the arc and in the science frame. The optimal extraction
    weights the science frame with the flat's profile and moves the ThAr lines by 20-60 m/s.
  - The shift of a line is found by matching the line as it is in the arc (shifted and scaled) to the frame. Gaussian
    fits to both gave offsets of 10-20 m/s.

What is in the reference fibre is decided from the spectrum, never from I2STAGE: frames labelled 'ThAr->Fibre P' can
carry the ThAr flash, the laser comb, both, or nothing. With the comb in the fibre a tooth falls into nearly every
ThAr line window and the ThAr drift is wrong by up to 20 m/s, so it is measured but not applied.

Sign: DRIFT > 0 means the lines sit at larger x (redder pixels) than in the reference arc. A star line then reads too
red on the arc's wavelength scale, so the drift-corrected wavelengths are WAVE x (1 - DRIFT / c).

Not handled here: the flash is at the start of the exposure, so for a long exposure the drift is not that of the
mid-exposure (the instrument moves by up to about 1 m/s per minute); and the P-only arc is taken a few minutes from the
arc of the wavelength solution, which leaves a zero point of that size per night.
"""
import copy
import logging
import os

import numpy as np
from astropy.io import fits
from scipy import signal
from scipy.interpolate import CubicSpline
from scipy.ndimage import median_filter, percentile_filter
from scipy.optimize import curve_fit

from hrsreduce.extraction.extraction import observation_start

logger = logging.getLogger(__name__)

C_MS = 299792458.0

REF_FIBRE = 'U'                 # HS: the usual reference fibre (fibre P)
STAR_FIBRE = 'L'                # HS: the usual star fibre (fibre O)
OTHER_FIBRE = {'L': 'U', 'U': 'L'}
ARC_OF_FIBRE = {'U': 'ThAr->Fibre P', 'L': 'ThAr->Fibre O'}     # I2STAGE of the arc that lights one fibre only
FLASH_S = 10.0                  # the simultaneous ThAr is on for the first FLASH_S seconds of an exposure (SALT, 2026-12)
SATURATION = {'H': 120000., 'R': 170000.}    # extracted counts (e-) per pixel above which a line is left out

REF_LINE_SNR = 30.0             # lines of the reference arc: peak / noise of the arc spectrum
REF_LINE_SEP = 8                # ... with no other line above 10 % of it within this many pixels
MATCH_HALF = 5                  # half width (px) of the window a line is matched in
MATCH_SNR = 8.0                 # a line counts in a frame when its fitted peak / noise reaches this
MATCH_MAX_SHIFT = 1.5           # px; larger shifts are mismatches
LINE_FLOOR_MS = 2.0             # added in quadrature to the error of every line shift
CLIP_SIGMA = 4.0                # lines further than this from the median are left out of the mean

MIN_REF_LINES = 150             # a reference arc needs this many lines (typically 590 red, 770 blue)
MIN_LINES = 100                 # lines needed in a science frame for a drift
MIN_THAR_LINES = 20             # fewer lines than this: no ThAr in the reference fibre
MIN_FRACTION = 0.5              # ... and this fraction of the reference lines (comb-only frames reach 0.06-0.28)
MAX_CHI2 = 2.5                  # reduced chi^2 of the line shifts above which the frame is flagged POOR FIT (most
                                # frames 1.0-2.0). The drift is applied all the same: these are the frames with the
                                # largest drifts, which come with a slope along the order (2.6-4.4 for drifts of
                                # 50-200 m/s, 2023-2024). Comb teeth under the ThAr lines also give 3-4; those frames
                                # are found by their lines (COMB+THAR) and are not applied.
COMB_MIN_LINES = 500            # lines the ThAr lamp does not explain; a comb gives 3800-6400, cosmic rays tens
FOREIGN_SNR = 10.0              # such a line: peak / noise from the variance
FOREIGN_SEP = 5                 # ... at least this many pixels from the next
FOREIGN_THAR = 0.03             # ... with ThAr light below this fraction of it within FOREIGN_WINDOW px,
FOREIGN_THAR_NOISE = 4.0        #     or below this many times the noise of the ThAr spectrum
FOREIGN_WINDOW = 7
MAX_REF_TRIES = 3               # one-fibre arcs tried, nearest in time first, for one Master Wave

# flags (DRIFTFLG)
OK, POOR_FIT, FEW_LINES, NO_THAR, COMB, COMB_THAR, NO_REFERENCE = 'OK', 'POOR FIT', 'FEW LINES', 'NO THAR', 'COMB', 'COMB+THAR', 'NO REFERENCE'
APPLIED_FLAGS = (OK, POOR_FIT)  # flags with which the drift is applied (WAVE_L_DRIFT, WAVE_U_DRIFT written)
FLAG_TEXT = {OK: 'drift measured and applied',
             POOR_FIT: 'line shifts scatter more than usual; applied',
             FEW_LINES: 'too few ThAr lines; not applied',
             NO_THAR: 'no ThAr light in the reference fibre',
             COMB: 'comb light and no ThAr in the ref fibre',
             COMB_THAR: 'comb and ThAr in ref fibre; not applied',
             NO_REFERENCE: 'no usable ThAr arc of the ref fibre'}


def _baseline(f):
    """the spectrum of one order with its slowly varying floor (20th percentile over 201 px) taken off"""
    f = np.nan_to_num(np.asarray(f, float))
    return f - percentile_filter(f, 20, size=201, mode='nearest')


def _gauss(x, a, mu, s, c0, c1):
    return a * np.exp(-0.5 * ((x - mu) / s) ** 2) + c0 + c1 * (x - mu)


def _fit_line(f, x0, half=4):
    """Gaussian on a sloping background around x0: (centre, amplitude, sigma), or None when the fit is not a line"""
    p = int(round(x0)); lo, hi = p - half, p + half + 1
    if lo < 0 or hi > len(f):
        return None
    xx = np.arange(lo, hi, dtype=float); yy = f[lo:hi]
    if not np.all(np.isfinite(yy)):
        return None
    amp = yy.max() - np.median(yy)
    if amp <= 0:
        return None
    try:
        po, pc = curve_fit(_gauss, xx, yy, p0=[amp, float(x0), 1.05, float(np.min(yy)), 0.0], maxfev=600)
    except Exception:
        return None
    if not np.all(np.isfinite(pc)) or po[0] <= 0 or not (0.6 < abs(po[2]) < 2.5) or abs(po[1] - x0) > 1.5:
        return None
    return float(po[1]), float(po[0]), float(abs(po[2]))


def reference_lines(F, W, sat, snr_min=REF_LINE_SNR, min_sep=REF_LINE_SEP):
    """The lines of an arc spectrum F (orders x pixels) to measure a drift on: isolated, below `sat`, peak / noise of
    at least snr_min. W gives the wavelength of every pixel. Rows of (order row, x, amplitude, dispersion in m/s per
    pixel, Gaussian sigma in px)."""
    out = []; px = np.arange(F.shape[1])
    for r in range(F.shape[0]):
        f = np.nan_to_num(F[r]); v = _baseline(f)
        noise = 1.4826 * np.median(np.abs(v - median_filter(v, size=201, mode='nearest'))) + 1e-9
        pk, _ = signal.find_peaks(v, height=snr_min * noise, distance=3)
        allpk, _ = signal.find_peaks(v, height=5 * noise, distance=2)
        for p in pk:
            if p < 10 or p > len(v) - 11 or f[max(0, p - 3):p + 4].max() >= sat:
                continue
            near = allpk[(np.abs(allpk - p) < min_sep) & (allpk != p)]
            if len(near) and v[near].max() > 0.1 * v[p]:
                continue
            res = _fit_line(v, p)
            if res is None:
                continue
            x = res[0]
            lam = np.interp(x, px, W[r])
            if not np.isfinite(lam) or lam <= 0:
                continue
            disp = abs(np.interp(x + 0.5, px, W[r]) - np.interp(x - 0.5, px, W[r])) / lam * C_MS
            out.append((r, x, res[1], disp, res[2]))
    return np.array(out).reshape(-1, 5)


def match_lines(F, V, Fref, Vref, lines, sat=None, half=MATCH_HALF, min_snr=MATCH_SNR):
    """Shift of each reference line in the spectrum F (variance V) by template matching: the line as it is in the
    reference arc, T(x), is shifted and scaled to the frame, f(x) = a T(x - dx) + c, weighted with the frame's variance
    plus the scaled variance of the reference. No line shape is assumed, so a frame against itself gives exactly zero
    and asymmetric or blended lines do not bias the shift. Lines saturated in the frame (`sat`) are left out.
    Rows of (order row, x in the reference, dx, error of dx, peak / noise, dispersion in m/s per pixel, scale a)."""
    out = []; base = {}; bref = {}
    npx = F.shape[1]
    for r, x0, amp0, disp, s0 in lines:
        r = int(r)
        if r not in base:
            base[r] = _baseline(F[r]); bref[r] = _baseline(Fref[r])
        p = int(round(x0)); lo, hi = p - half, p + half + 1
        if lo - 3 < 0 or hi + 3 > npx:
            continue
        xx = np.arange(lo, hi, dtype=float); y = base[r][lo:hi]; var = np.asarray(V[r][lo:hi], float)
        vref = np.asarray(Vref[r][lo:hi], float) if Vref is not None else np.zeros(len(xx))
        vref = np.where(np.isfinite(vref), vref, 0.0)
        if not (np.all(np.isfinite(y)) and np.all(np.isfinite(var)) and np.all(var > 0)):
            continue
        if sat is not None and np.nanmax(F[r][lo:hi]) >= sat:
            continue
        T = CubicSpline(np.arange(lo - 3, hi + 3, dtype=float), bref[r][lo - 3:hi + 3])
        dx = 0.0; a = max(y.max(), 1e-9) / max(T(xx).max(), 1e-9); ok = True
        for _ in range(6):
            t = T(xx - dx); dt = -T(xx - dx, 1)                              # d model / d dx = -a T'
            w = 1.0 / (var + a * a * np.clip(vref, 0, None))
            A = np.c_[t, a * dt, np.ones(len(xx))]
            try:
                cov = np.linalg.inv((A * w[:, None]).T @ A)
            except np.linalg.LinAlgError:
                ok = False; break
            sol = cov @ ((A * w[:, None]).T @ y)
            a = sol[0]; step = sol[1]
            if not np.isfinite(step) or a <= 0:
                ok = False; break
            dx += float(np.clip(step, -1.0, 1.0))
            if abs(step) < 1e-4:
                break
        if not ok or abs(dx) > MATCH_MAX_SHIFT:
            continue
        err = float(np.sqrt(cov[1, 1]))
        snr = a * T(xx).max() / np.sqrt(np.median(var))
        if snr < min_snr or err > 0.3:
            continue
        out.append((r, x0, dx, err, snr, disp, a))
    return np.array(out).reshape(-1, 7)


def combine(M, nrow, npx, clip=CLIP_SIGMA):
    """Statistics of the line shifts M (rows of match_lines): the weighted mean drift in m/s with its error, the number
    of lines kept, their robust scatter, the reduced chi^2 about the mean, and a plane dv = a + b u + c w with u the x
    position and w the order row, both scaled to [-1, 1]. None with fewer than 10 lines."""
    if len(M) < 10:
        return None
    dv = M[:, 2] * M[:, 5]; e = np.sqrt((M[:, 3] * M[:, 5]) ** 2 + LINE_FLOOR_MS ** 2)
    keep = np.ones(len(dv), bool)
    for _ in range(5):
        med = np.median(dv[keep]); mad = 1.4826 * np.median(np.abs(dv[keep] - med)) + 1e-9
        k2 = np.abs(dv - med) < clip * np.sqrt(mad ** 2 + e ** 2)
        if k2.sum() == keep.sum():
            break
        keep = k2
    w = 1.0 / e[keep] ** 2
    mean = float(np.sum(w * dv[keep]) / np.sum(w))
    chi2 = float(np.sum(w * (dv[keep] - mean) ** 2) / max(1, keep.sum() - 1))
    err = float(np.sqrt(1.0 / np.sum(w)) * max(1.0, np.sqrt(chi2)))
    u = 2 * M[keep, 1] / (npx - 1) - 1; ww = 2 * M[keep, 0] / max(1, nrow - 1) - 1
    A = np.c_[np.ones(keep.sum()), u, ww]
    coef, *_ = np.linalg.lstsq(A * np.sqrt(w)[:, None], dv[keep] * np.sqrt(w), rcond=None)
    return dict(mean=mean, err=err, n=int(keep.sum()), chi2=chi2, plane=coef,
                scatter=float(1.4826 * np.median(np.abs(dv[keep] - np.median(dv[keep])))),
                scale=float(np.median(M[keep, 6])), keep=keep)


def foreign_lines(F, V, thar, thar_var, sat):
    """Number of lines in the spectrum F (variance V) that the ThAr lamp does not explain: local maxima of at least
    FOREIGN_SNR times the noise, unsaturated, FOREIGN_SEP px apart, where the ThAr spectrum `thar` (floor taken off,
    scaled to the frame; variance `thar_var`) shows nothing within FOREIGN_WINDOW px: it stays below FOREIGN_THAR of
    the peak, or within FOREIGN_THAR_NOISE times its own noise. A frame with the ThAr flash alone gives a few tens
    (cosmic rays, starlight spilling over); the laser comb gives thousands."""
    n = 0
    for r in range(F.shape[0]):
        b = _baseline(F[r]); var = np.asarray(V[r], float)
        sn = b / np.sqrt(np.where(np.isfinite(var) & (var > 0), var, np.inf))
        pk, _ = signal.find_peaks(np.where(sn >= FOREIGN_SNR, b, 0.0), height=1e-9, distance=FOREIGN_SEP)
        if not len(pk):
            continue
        t = np.nan_to_num(thar[r])
        tv = np.asarray(thar_var[r], float) if thar_var is not None else None
        for p in pk:
            lo, hi = max(0, p - FOREIGN_WINDOW), p + FOREIGN_WINDOW + 1
            if p < 12 or p > F.shape[1] - 13 or np.nanmax(F[r][max(0, p - 4):p + 5]) >= sat:
                continue
            t_noise = 0.0
            if tv is not None:
                w = tv[lo:hi]; w = w[np.isfinite(w) & (w > 0)]
                t_noise = np.sqrt(np.median(w)) if len(w) else 0.0
            if t[lo:hi].max() < max(FOREIGN_THAR * b[p], FOREIGN_THAR_NOISE * t_noise):
                n += 1
    return n


def flash_jd(header):
    """JD (UTC) of the middle of the ThAr flash of a frame: its start plus half of FLASH_S. None without a start time."""
    try:
        t, _, _ = observation_start(header, None)
    except Exception:
        return None
    return t.jd + 0.5 * FLASH_S / 86400.0


class DriftReference:
    """The reference-fibre spectrum of a one-fibre ThAr arc (extracted by sum) with its line list.

    file : the extracted arc; wave_file : the Master Wave whose WAVE of that fibre gives the dispersion at every line;
    fibre : the reference fibre, 'U' (the arc is a 'ThAr->Fibre P' arc) or 'L' ('ThAr->Fibre O')."""

    def __init__(self, file, wave_file, arm, fibre=REF_FIBRE):
        self.file = file; self.arm = arm; self.sat = SATURATION[arm]; self.fibre = fibre
        with fits.open(file) as h:
            self.header = h[0].header.copy()
            self.flux = np.array(h[f'FIBRE_{fibre}'].data, dtype=float)
            self.var = np.array(h[f'FIBRE_{fibre}_VAR'].data, dtype=float)
        with fits.open(wave_file) as h:
            self.wave = np.array(h[f'WAVE_{fibre}'].data, dtype=float)
            self.arc_flux = np.array(h[f'FIBRE_{fibre}'].data, dtype=float)
            self.arc_var = np.array(h[f'FIBRE_{fibre}_VAR'].data, dtype=float) if f'FIBRE_{fibre}_VAR' in h else None
            self.wave_jd = flash_jd(h[0].header)
        self.jd = flash_jd(self.header)
        self.lines = reference_lines(self.flux, self.wave, self.sat)
        self.base = np.array([_baseline(row) for row in self.flux])
        # the raw frame name (the pipeline's intermediate files carry the prefixes b, g, o)
        self.name = os.path.basename(file)
        for prefix in ('bgo', 'go', 'b'):
            if self.name.startswith(prefix + arm):
                self.name = self.name[len(prefix):]
                break

    def check(self):
        """(usable, reason). The arc must show the ThAr lines of the Master Wave's arc in the reference fibre, enough
        isolated lines of its own, and no comb."""
        arc_lines = reference_lines(self.arc_flux, self.wave, self.sat)
        if len(arc_lines) < MIN_REF_LINES:
            return False, f'the Master Wave arc gives only {len(arc_lines)} lines to compare with'
        M = match_lines(self.flux, self.var, self.arc_flux, self.arc_var, arc_lines, sat=self.sat)
        frac = len(M) / len(arc_lines)
        scale = float(np.median(M[:, 6])) if len(M) >= MIN_THAR_LINES else 1.0
        extra = foreign_lines(self.flux, self.var, scale * np.array([_baseline(row) for row in self.arc_flux]),
                              scale ** 2 * self.arc_var if self.arc_var is not None else None, self.sat)
        if extra >= COMB_MIN_LINES:
            return False, f'{extra} lines that are not ThAr (comb light)'
        if frac < MIN_FRACTION:
            return False, f'only {len(M)} of the {len(arc_lines)} ThAr lines of the wavelength arc are there'
        if len(self.lines) < MIN_REF_LINES:
            return False, f'only {len(self.lines)} isolated lines'
        return True, f'{len(self.lines)} lines; {100 * frac:.0f} % of the ThAr lines of the wavelength arc found'


class DriftReferences:
    """The drift reference of each Master Wave of a night.

    candidates : the night's one-fibre ThAr arcs, 'ThAr->Fibre P' and 'ThAr->Fibre O' (bias-subtracted frames)
    prepare    : callable(arc_file, wave_file) that takes an arc through rectification and sum extraction
    The reference of a Master Wave is the usable candidate nearest in time to its arc; at most MAX_REF_TRIES are tried.
    A night without a usable one gives None, and its science frames are flagged NO REFERENCE."""

    def __init__(self, candidates, arm, prepare):
        self.candidates = list(candidates); self.arm = arm; self.prepare = prepare
        self._by_wave = {}; self._by_file = {}; self._of_fibre = {}

    def arcs_of(self, fibre):
        """the candidates that light the fibre `fibre` only (by I2STAGE; DriftReference.check() looks at the light)"""
        if fibre not in self._of_fibre:
            out = []
            for f in self.candidates:
                try:
                    if str(fits.getheader(f).get('I2STAGE', '')).strip() == ARC_OF_FIBRE[fibre]:
                        out.append(f)
                except Exception:
                    pass
            self._of_fibre[fibre] = out
        return self._of_fibre[fibre]

    def for_wave(self, wave_file, fibre=REF_FIBRE):
        """the reference of the Master Wave `wave_file` for frames whose reference fibre is `fibre`"""
        key = (wave_file, fibre); label = ARC_OF_FIBRE[fibre]
        if key in self._by_wave:
            return self._by_wave[key]
        self._by_wave[key] = None
        candidates = self.arcs_of(fibre)
        if not candidates or not wave_file:
            logger.warning(f"Drift: no '{label}' arc for this night; the HS science frames with the reference light in fibre {fibre} get no drift")
            return None
        try:
            t_wave = flash_jd(fits.getheader(wave_file))
        except Exception:
            t_wave = None
        def gap(f):
            try:
                t = flash_jd(fits.getheader(f))
            except Exception:
                t = None
            return abs(t - t_wave) if t is not None and t_wave is not None else np.inf
        for cand in sorted(candidates, key=gap)[:MAX_REF_TRIES]:
            if cand not in self._by_file:
                self._by_file[cand] = None
                try:
                    self.prepare(cand, wave_file)
                    ref = DriftReference(cand, wave_file, self.arm, fibre)
                    usable, why = ref.check()
                except Exception as e:
                    usable, why, ref = False, f'{e.__class__.__name__}: {e}', None
                if usable:
                    self._by_file[cand] = ref
                    logger.info(f"Drift reference {os.path.basename(cand)}: {why}")
                else:
                    logger.warning(f"Drift: {os.path.basename(cand)} is not usable as the reference ({why})")
            if self._by_file[cand] is not None:
                ref = copy.copy(self._by_file[cand]); ref.wave_jd = t_wave         # the arc of this Master Wave, for DRIFTWDT
                self._by_wave[key] = ref
                dt = (ref.jd - t_wave) * 24.0 if ref.jd is not None and t_wave is not None else np.nan
                logger.info(f"Drift reference of {os.path.basename(wave_file)}: {ref.name}, {dt:+.2f} h from its arc")
                return ref
        logger.warning(f"Drift: no usable '{label}' arc for {os.path.basename(wave_file)}; its science frames with the reference light in fibre {fibre} get no drift")
        return None


def _card(value, digits=2):
    """a number for a header card, 'nan' when there is none (as the other cards of the pipeline)"""
    return round(float(value), digits) if value is not None and np.isfinite(value) else 'nan'


class SimultaneousDrift:
    """Drift of one HS science frame from the ThAr in its reference fibre.

    sci_file  : the extracted science frame (reference fibre by sum; FIBRE_x, FIBRE_x_VAR of that fibre, WAVE_L, WAVE_U)
    reference : the DriftReference of the frame's Master Wave for that fibre, or None when the night has none
    arm       : 'H' or 'R'
    fibre     : the reference fibre of the frame, 'U' (usual) or 'L' (star in P, ThAr in O)

    execute() writes into the primary header (and so into the product):

        DRIFT     [m/s] drift of the reference fibre against the reference arc, at the start of the exposure
        DRIFTERR  [m/s] its error
        DRIFTFLG  OK | POOR FIT | FEW LINES | NO THAR | COMB | COMB+THAR | NO REFERENCE
        DRIFTAPP  T when WAVE_L_DRIFT and WAVE_U_DRIFT were written (DRIFTFLG = OK or POOR FIT)
        DRIFTN    lines used                      
        DRIFTNRF  lines of the reference arc
        DRIFTCHI  reduced chi^2 of the line shifts   
        DRIFTSCT  [m/s] their robust scatter
        DRIFTSLX  [m/s] slope along the order, centre to last pixel
        DRIFTSLO  [m/s] slope across the orders, centre to last row
        DRIFTAMP  ThAr flux relative to the reference arc
        DRIFTNCB  lines in the reference fibre that are not ThAr (comb light when in the thousands)
        DRIFTREF  the reference arc               
        DRIFTFIB  the reference fibre
        DRIFTJD   JD (UTC) the drift refers to: the middle of the ThAr flash
        DRIFTDT   [h] that time minus the flash of the reference arc
        DRIFTWDT  [h] reference arc minus the arc of the wavelength solution

    and, when the drift is applied, the extensions WAVE_L_DRIFT and WAVE_U_DRIFT = WAVE x (1 - DRIFT / c). WAVE_L and
    WAVE_U are never changed. Returns the result as a dict.
    """

    def __init__(self, sci_file, reference, arm, fibre=REF_FIBRE):
        self.sci_file = sci_file; self.reference = reference; self.arm = arm; self.fibre = fibre

    def measure(self, flux, var):
        """the drift of a reference-fibre spectrum: dict with flag and numbers (no file access)"""
        ref = self.reference
        out = dict(flag=NO_REFERENCE, drift=np.nan, err=np.nan, n=0, nref=0, chi2=np.nan, scatter=np.nan, slx=np.nan, slo=np.nan,
                   amp=np.nan, foreign=0)
        if ref is None:
            return out
        nrow, npx = ref.flux.shape
        M = match_lines(flux, var, ref.flux, ref.var, ref.lines, sat=ref.sat)
        c = combine(M, nrow, npx)
        out['nref'] = len(ref.lines)
        scale = c['scale'] if c is not None and c['n'] >= MIN_THAR_LINES else 1.0
        out['foreign'] = foreign_lines(flux, var, scale * ref.base, scale ** 2 * ref.var, ref.sat)
        comb = out['foreign'] >= COMB_MIN_LINES
        n = c['n'] if c is not None else len(M)
        out['n'] = n
        frac = n / max(1, len(ref.lines))
        if comb and frac < MIN_FRACTION:
            out['flag'] = COMB
            return out
        if c is None or n < MIN_THAR_LINES:
            out['flag'] = NO_THAR
            return out
        out.update(drift=c['mean'], err=c['err'], chi2=c['chi2'], scatter=c['scatter'], slx=float(c['plane'][1]), slo=float(c['plane'][2]), amp=c['scale'])
        if comb:
            out['flag'] = COMB_THAR
        elif n < MIN_LINES or frac < MIN_FRACTION:
            out['flag'] = FEW_LINES
        elif c['chi2'] > MAX_CHI2:
            out['flag'] = POOR_FIT
        else:
            out['flag'] = OK
        return out

    def execute(self):
        name = os.path.basename(self.sci_file); ref = self.reference
        with fits.open(self.sci_file) as hdul:
            H = hdul[0].header
            try:
                res = self.measure(np.array(hdul[f'FIBRE_{self.fibre}'].data, dtype=float), np.array(hdul[f'FIBRE_{self.fibre}_VAR'].data, dtype=float))
            except Exception as e:               # a frame is never lost to its drift
                logger.warning(f"Drift: measurement failed for {name} ({e.__class__.__name__}: {e})")
                res = self.measure(None, None) if ref is None else dict(flag=FEW_LINES, drift=np.nan, err=np.nan, n=0, nref=len(ref.lines), chi2=np.nan,
                                                                        scatter=np.nan, slx=np.nan, slo=np.nan, amp=np.nan, foreign=0)
            applied = res['flag'] in APPLIED_FLAGS and np.isfinite(res['drift'])
            t_sci = flash_jd(H)
            dt = (t_sci - ref.jd) * 24.0 if ref is not None and t_sci is not None and ref.jd is not None else None
            wdt = (ref.jd - ref.wave_jd) * 24.0 if ref is not None and ref.jd is not None and ref.wave_jd is not None else None
            H['DRIFT'] = (_card(res['drift']), '[m s^-1] ref-fibre drift, start of exposure')
            H['DRIFTERR'] = (_card(res['err']), '[m s^-1] error of DRIFT')
            H['DRIFTFLG'] = (res['flag'], FLAG_TEXT[res['flag']])
            H['DRIFTAPP'] = (bool(applied), 'WAVE_L_DRIFT and WAVE_U_DRIFT written')
            H['DRIFTN'] = (int(res['n']), 'ThAr lines used for DRIFT')
            H['DRIFTNRF'] = (int(res['nref']), 'lines of the reference arc')
            H['DRIFTCHI'] = (_card(res['chi2']), 'reduced chi^2 of the line shifts')
            H['DRIFTSCT'] = (_card(res['scatter'], 1), '[m s^-1] robust scatter of the line shifts')
            H['DRIFTSLX'] = (_card(res['slx'], 1), '[m s^-1] slope along x, centre to last pixel')
            H['DRIFTSLO'] = (_card(res['slo'], 1), '[m s^-1] slope across orders, centre to last')
            H['DRIFTAMP'] = (_card(res['amp'], 3), 'ThAr flux relative to the reference arc')
            H['DRIFTNCB'] = (int(res['foreign']), 'lines that are not ThAr (comb: thousands)')
            H['DRIFTREF'] = (ref.name if ref is not None else 'none', f"reference arc ('{ARC_OF_FIBRE[self.fibre]}')")
            H['DRIFTFIB'] = (self.fibre, 'reference fibre')
            H['DRIFTJD'] = (_card(t_sci, 6), 'JD (UTC) of DRIFT: middle of the ThAr flash')
            H['DRIFTDT'] = (_card(dt, 4), '[h] DRIFTJD minus flash of the reference arc')
            H['DRIFTWDT'] = (_card(wdt, 4), '[h] reference arc minus wavelength arc')
            for ext in ('WAVE_L_DRIFT', 'WAVE_U_DRIFT'):
                if ext in hdul:
                    hdul.pop(ext)
            if applied:
                drift = _card(res['drift'])          # the value of the DRIFT card, so that the card reproduces the wavelengths
                for fib in (OTHER_FIBRE[self.fibre], self.fibre):
                    w = np.array(hdul[f'WAVE_{fib}'].data, dtype=float) * (1.0 - drift / C_MS)
                    e = fits.ImageHDU(data=w, name=f'WAVE_{fib}_DRIFT')
                    e.header['DRIFT'] = (drift, '[m s^-1] drift taken off')
                    e.header['DRIFTFLG'] = (res['flag'], FLAG_TEXT[res['flag']])
                    e.header['WAVESRC'] = (f'WAVE_{fib} x (1 - DRIFT / c)', 'how these wavelengths were made')
                    hdul.append(e)
            hdul.writeto(self.sci_file, overwrite=True)
        if res['flag'] == NO_REFERENCE:
            logger.warning(f"Drift of {name}: {FLAG_TEXT[NO_REFERENCE]}")
        elif np.isfinite(res['drift']):
            logger.info(f"Drift of {name}: {res['drift']:+.1f} +- {res['err']:.1f} m/s from {res['n']} of {res['nref']} lines, chi2 {res['chi2']:.2f}, "
                        f"against {ref.name} ({dt if dt is not None else np.nan:+.2f} h); {res['flag']}: {FLAG_TEXT[res['flag']]}")
        else:
            logger.info(f"Drift of {name}: {res['flag']} ({FLAG_TEXT[res['flag']]}); {res['n']} of {res['nref']} ThAr lines, "
                        f"{res['foreign']} other lines")
        res['applied'] = applied
        return res
