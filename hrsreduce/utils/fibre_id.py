"""
Which fibre of a science frame holds the target, measured on the frame itself.

HRS records two fibres per order (lower trace L, upper trace U). Which of them carries the target is a matter of the
set-up: in HS the star is in fibre O (L) and the simultaneous ThAr or the laser comb in fibre P (U) now, but the
other way round in 2015-2019 and in some frames of 2020-2023; in HR and MR the target is in L and the sky in U, in LR
the target is in U. This module decides it from the bias-subtracted frame, the trace of the night's flat and the flat
itself, before the frame is rectified or extracted.

    load_traces         the traces of an order file (pairs: L then U of every order)
    fibre_spectrum      the light of one fibre along one order: in every column the flat's cross-order profile is
                        fitted to the frame, with a free constant and slope (so bias, scattered light and the wing of
                        the neighbouring fibre drop out)
    measure_fibre       the numbers of one fibre over all orders: continuum, and narrow emission lines
    identify_fibres     the decision, with its reason; FibreRoles.cards() gives the header cards
    FibreIdentification the pipeline step for one science frame: decides, writes the cards, returns the FibreRoles

'Lamp' in this module is the wavelength reference of HS: the simultaneous ThAr lamp (the ThAr flash) or the laser comb. 

The decision (identify_fibres):

  HS    1. ThAr or comb light is unmistakable and does not depend on how faint the star is: a fibre with many narrow
           emission lines (ThAr flash or comb teeth) is the reference fibre and the target is in the other one. Such
           lines in both fibres decide nothing.
        2. Without ThAr or comb light, the fibre with a clear continuum (CONT_MIN_SNR per column), at least RATIO_MIN
           times that of the other, holds the target.
        3. Otherwise nothing is decided: the fibre that goes with the header (I2STAGE names the fibre the ThAr lamp
           is sent into), or the usual one of the mode, is taken, and the source says so.
  other The fibre whose continuum, relative to the flat, is clearly above that of the other holds the target
        (target + sky against sky). A faint target on a bright sky is not decided: the usual fibre is taken.

The frame itself moves a target away from the usual fibre only on clear evidence: ThAr or comb lines far above what
cosmic rays leave, or a continuum of S/N 1 per column or more.
"""
import logging
import os

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import find_peaks

logger = logging.getLogger(__name__)

USUAL_STAR = {'HS': 'L', 'HR': 'L', 'MR': 'L', 'LR': 'U'}      # fibre of the target in the usual set-up
OTHER = {'L': 'U', 'U': 'L'}
FIBRE_NAME = {'HS': {'L': 'O', 'U': 'P'}}                     # instrument names of the HS fibres

PAD = 2                 # rows added below and above the aperture of a trace (the foot of the profile)
CR_WIDTH = 3            # px: running median along the dispersion that takes cosmic-ray hits out
FLAT_SMOOTH = 9         # px: the flat's profile is averaged over this many columns
FLAT_MIN = 0.2          # columns where the flat is below this fraction of the order's maximum are not used
BASE_WIDTH = 31         # px: running median that separates narrow lines from the continuum
LINE_SNR = 8.0          # a narrow emission line: this many times the noise above the running median ...
LINE_CONTRAST = 3.0     # ... and this many times the running median itself (ThAr lamp lines; a star has none)
HALF_SHARE = 0.2        # ... seen in the lower and in the upper half of the fibre, each with at least this share (a
HALF_REACH = 3          #     cosmic-ray hit sits in one half), within this many columns (the lines are tilted)
LAMP_MIN_LINES = 30     # a fibre with at least this many such lines ...
LAMP_LINES_PER_S = 0.02 # ... or this many per second of exposure if that is more (what cosmic rays can leave) ...
LAMP_MIN_ORDERS = 6     # ... in at least this many orders carries light of the ThAr lamp (a comb: COMB_MIN_LINES)
TOOTH_CONTRAST = 0.3    # comb teeth stand on the light of their neighbours: a lower contrast, counted separately
CONT_MIN_SNR = 1.0      # a continuum that decides: S/N per column (median over the orders) ...
CONT_MIN_Z = 20.0       # ... significance over the whole frame ...
CONT_MIN_ORDERS = 0.8   # ... and this fraction of the orders above zero
RATIO_MIN = {'HS': 5.0, 'HR': 2.0, 'MR': 2.0, 'LR': 2.0}     # target fibre / other fibre, at least (sky alone: 0.7-1.3)
COMB_MIN_LINES = 1500   # a comb: at least this many teeth ...
COMB_REGULAR = 0.35     # ... regularly spaced: interquartile range / median of the spacing (in units of the order's median spacing)


def load_traces(order_file):
    """The traces of an order file as a list of dicts (c: polynomial coefficients, lowest first; bottom, top: rows of
    the aperture below and above the centre; x1, x2). Traces come in pairs: fibre L then fibre U of every order."""
    df = pd.read_csv(order_file, index_col=0)
    cols = [c for c in df.columns if c.startswith('Coeff')]
    return [dict(c=df[cols].iloc[i].to_numpy(dtype=float), bottom=int(df['BottomEdge'].iloc[i]), top=int(df['TopEdge'].iloc[i]),
                 x1=int(df['X1'].iloc[i]), x2=int(df['X2'].iloc[i])) for i in range(len(df))]


def read_noise(img):
    """Read noise (e-) of a frame from the faint half of its pixels, when the header does not give it."""
    d = (img[:, 1::2][:, :img.shape[1] // 2 - 1] - img[:, 0::2][:, :img.shape[1] // 2 - 1]).ravel()[::7]
    m = (img[:, 0::2][:, :img.shape[1] // 2 - 1]).ravel()[::7]
    d = d[m < np.nanpercentile(m, 50)]
    return float(1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d))) / np.sqrt(2.0))


def _stamp(img, tr):
    """The rows of one trace, straightened by whole pixels: array (rows, columns) and the usable columns."""
    ny, nx = img.shape
    x = np.arange(nx)
    y0 = np.rint(np.polyval(tr['c'][::-1], x)).astype(int) - tr['bottom'] - PAD
    rows = y0[None, :] + np.arange(tr['bottom'] + tr['top'] + 1 + 2 * PAD)[:, None]
    ok = ((rows >= 0) & (rows < ny)).all(axis=0) & (x >= tr['x1']) & (x <= tr['x2'])
    return np.asarray(img[np.clip(rows, 0, ny - 1), x[None, :]], dtype=float), ok


def fibre_spectrum(sci, flat, tr, ron):
    """Light of one fibre along one order.

    In every column the flat's profile p (rows of the trace, sum 1) is fitted to the frame together with a constant
    and a slope across the rows. Returns e (electrons per column in the fibre), its error, the flat's electrons per
    column, the usable columns, and the parts of e that come from the lower and from the upper half of the rows."""
    S, ok_s = _stamp(sci, tr)
    P, ok_p = _stamp(flat, tr)
    S = median_filter(S, size=(1, CR_WIDTH), mode='nearest')
    P = uniform_filter1d(P, FLAT_SMOOTH, axis=1, mode='nearest')
    P = P - np.min(P, axis=0)[None, :]                          # the foot of the flat's own profile
    F = P.sum(axis=0)
    good = ok_s & ok_p & np.isfinite(F) & (F > FLAT_MIN * np.nanmax(median_filter(F, 101, mode='nearest')))
    with np.errstate(divide='ignore', invalid='ignore'):
        p = P / F
        h = np.arange(P.shape[0]) - (P.shape[0] - 1) / 2.0
        q = p - p.mean(axis=0) - h[:, None] * (h[:, None] * p).sum(axis=0) / (h ** 2).sum()     # p without constant and slope
        den = (q ** 2).sum(axis=0)
        e = (q * S).sum(axis=0) / den
        lo = (q * S)[:P.shape[0] // 2].sum(axis=0) / den       # the part of e from the lower and from the upper rows
        hi = e - lo
        v = ron ** 2 + np.clip(median_filter(S, size=(1, 9), mode='nearest'), 0, None)
        err = np.sqrt(0.45 * (q ** 2 * v).sum(axis=0)) / den   # 0.45: variance left by the 3 px running median
    good &= np.isfinite(e) & np.isfinite(err) & (err > 0)
    return e, err, F, good, lo, hi


def measure_fibre(spectra):
    """Numbers of one fibre from its order spectra [fibre_spectrum(...), ...]:

        cont      continuum per column (e-): median over the orders of the median along each order
        rel       the same relative to the flat
        z         its significance over the frame (the medians of the orders, combined)
        snr       signal-to-noise ratio per column (median over the orders)
        pos       fraction of the orders with a continuum above zero
        ord_cont, ord_rel, ord_err   per order
        lines     narrow emission lines (LINE_SNR, LINE_CONTRAST), over all orders
        line_orders   orders with at least one
        line_flux     their summed peak heights (e-)
        teeth     the same with the lower contrast TOOTH_CONTRAST
        spacing   interquartile range / median of the spacing of neighbouring teeth, in units of the order's median
                  spacing (small: a comb)
    """
    oc, orl, oe, osn = [], [], [], []
    n_lines = 0; n_ord = 0; flux = 0.0; n_teeth = 0; gaps = []
    for e, err, F, good, lo, hi in spectra:
        if good.sum() < 200:
            oc.append(np.nan); orl.append(np.nan); oe.append(np.nan)
            continue
        n = int(good.sum())
        oc.append(float(np.median(e[good]))); orl.append(float(np.median(e[good] / F[good])))
        oe.append(float(1.2533 * np.median(err[good]) / np.sqrt(n / CR_WIDTH)))      # columns are correlated over CR_WIDTH
        osn.append(float(np.median(e[good] / err[good]) * np.sqrt(0.45)))             # per column, before the running median
        base = median_filter(e, BASE_WIDTH, mode='nearest')
        hgt = np.where(good, e - base, 0.0)
        pk, _ = find_peaks(hgt, distance=3)
        pk = pk[hgt[pk] >= LINE_SNR * err[pk]]
        if len(pk):
            # a line of the fibre shows in both halves of its rows; a cosmic-ray hit in one
            hl = maximum_filter1d(np.where(good, lo - median_filter(lo, BASE_WIDTH, mode='nearest'), 0.0), 2 * HALF_REACH + 1)
            hh = maximum_filter1d(np.where(good, hi - median_filter(hi, BASE_WIDTH, mode='nearest'), 0.0), 2 * HALF_REACH + 1)
            pk = pk[(hl[pk] >= HALF_SHARE * hgt[pk]) & (hh[pk] >= HALF_SHARE * hgt[pk])]
        floor = np.abs(base) + 3.0 * err
        teeth = pk[hgt[pk] >= TOOTH_CONTRAST * floor[pk]]
        pk = pk[hgt[pk] >= LINE_CONTRAST * floor[pk]]
        if len(pk):
            n_lines += len(pk); n_ord += 1; flux += float(hgt[pk].sum())
        n_teeth += len(teeth)
        if len(teeth) > 10:
            g = np.diff(teeth)
            gaps.append(g / np.median(g))
    oc = np.array(oc); orl = np.array(orl); oe = np.array(oe)
    ok = np.isfinite(oc) & np.isfinite(oe) & (oe > 0)
    out = dict(ord_cont=oc, ord_rel=orl, ord_err=oe, lines=n_lines, line_orders=n_ord, line_flux=flux, teeth=n_teeth,
               cont=np.nan, rel=np.nan, z=0.0, pos=0.0, spacing=np.nan, snr=float(np.median(osn)) if osn else np.nan)
    if ok.any():
        out['cont'] = float(np.median(oc[ok])); out['rel'] = float(np.median(orl[ok]))
        out['z'] = float(np.sum(oc[ok] / oe[ok]) / np.sqrt(ok.sum()))
        out['pos'] = float(np.mean(oc[ok] > 0))
    if gaps:
        g = np.concatenate(gaps)
        if len(g) >= 50:
            out['spacing'] = float((np.percentile(g, 75) - np.percentile(g, 25)) / np.median(g))
    return out


class FibreRoles:
    """Result of identify_fibres.

        star      'L' or 'U': the fibre taken as the target's
        other     the other fibre
        source    how it was decided: 'lamp' (ThAr or comb lines in one fibre only; not the flat lamp), 'continuum',
                  'header' or 'usual'
        decided   True when the frame itself decided it (source lamp or continuum)
        swapped   True when the target is not in the usual fibre of the mode
        content   {'L': ..., 'U': ...}: STAR, THAR, COMB, SKY, NONE or LIGHT (light that is not classified)
        reason    one line for the log
        L, U      the numbers of measure_fibre for the two fibres
    """

    def __init__(self, mode, star, source, content, reason, L, U):
        self.mode = mode; self.star = star; self.other = OTHER[star]; self.source = source
        self.decided = source in ('lamp', 'continuum'); self.swapped = star != USUAL_STAR[mode]
        self.content = content; self.reason = reason; self.L = L; self.U = U

    def cards(self):
        """Header cards: (keyword, value, comment)."""
        m = {'L': self.L, 'U': self.U}
        out = [('STARFIB', self.star, 'fibre holding the target'),
               ('STARFSRC', self.source, 'from lamp (ThAr/comb), continuum, header, usual'),
               ('STARFSWP', bool(self.swapped), 'target not in the usual fibre of the mode')]
        for f in ('L', 'U'):
            out += [(f'FIB{f}CONT', self.content[f], f'light in fibre {f}'),
                    (f'FIB{f}FLUX', round(float(m[f]["cont"]), 2) if np.isfinite(m[f]['cont']) else 'nan', f'[e-] continuum per column, fibre {f}'),
                    (f'FIB{f}SNR', round(float(m[f]["snr"]), 2) if np.isfinite(m[f]['snr']) else 'nan', f'S/N per column of the continuum, fibre {f}'),
                    (f'FIB{f}NLIN', int(m[f]["lines"]), f'narrow emission lines, fibre {f}'),
                    (f'FIB{f}NTTH', int(m[f]["teeth"]), f'lines incl. low contrast (comb teeth), fibre {f}')]
        return out


def _comb(m):
    return m['teeth'] >= COMB_MIN_LINES and np.isfinite(m['spacing']) and m['spacing'] < COMB_REGULAR


def _lamp(m, exptime=None):
    """True when the fibre carries the wavelength reference: ThAr lamp lines or a comb (never the flat lamp)."""
    need =max(LAMP_MIN_LINES, LAMP_LINES_PER_S * exptime) if exptime is not None and np.isfinite(exptime) else LAMP_MIN_LINES
    return (m['lines'] >= need and m['line_orders'] >= LAMP_MIN_ORDERS) or _comb(m)


def _lamp_kind(m):
    return 'COMB' if _comb(m) else 'THAR'


def _continuum(m):
    return m['snr'] >= CONT_MIN_SNR and m['z'] >= CONT_MIN_Z and m['pos'] >= CONT_MIN_ORDERS and m['cont'] > 0


def identify_fibres(sci, flat, traces, mode, ron=None, header_hint=None, exptime=None):
    """Which fibre of the frame `sci` (2D, electrons, bias-subtracted) holds the target.

    flat        the night's flat on the same pixels (2D)
    traces      load_traces(order file of that flat)
    mode        'HS', 'HR', 'MR' or 'LR'
    ron         read noise (e-); measured on the frame when None
    header_hint 'L' or 'U': the fibre the ThAr lamp is sent into according to the header (HS: I2STAGE), used only when
                the frame cannot decide
    exptime     exposure time (s): long exposures need more lines before they count as ThAr light (cosmic rays)
    """
    if ron is None or not np.isfinite(ron) or ron <= 0:
        ron = read_noise(sci)
    spec = {'L': [], 'U': []}
    for k in range(0, len(traces) - 1, 2):
        spec['L'].append(fibre_spectrum(sci, flat, traces[k], ron))
        spec['U'].append(fibre_spectrum(sci, flat, traces[k + 1], ron))
    L = measure_fibre(spec['L']); U = measure_fibre(spec['U'])
    m = {'L': L, 'U': U}
    usual = USUAL_STAR[mode]
    content = {}
    for f in ('L', 'U'):
        content[f] = _lamp_kind(m[f]) if _lamp(m[f], exptime) else ('LIGHT' if _continuum(m[f]) else 'NONE')
    star = None; source = None; reason = ''
    if mode == 'HS':
        lamp = [f for f in ('L', 'U') if _lamp(m[f], exptime)]
        if len(lamp) == 1:
            ref = lamp[0]; star = OTHER[ref]; source = 'lamp'
            reason = f"{m[ref]['lines']} narrow emission lines in fibre {ref} ({content[ref]}), {m[star]['lines']} in fibre {star}"
        elif len(lamp) == 0:
            c = [f for f in ('L', 'U') if _continuum(m[f])]
            if c:
                a = max(c, key=lambda f: m[f]['cont']); b = OTHER[a]
                if m[a]['cont'] >= RATIO_MIN[mode] * max(m[b]['cont'], 0.0):
                    star = a; source = 'continuum'
                    reason = f"continuum {m[a]['cont']:.1f} e- per column in fibre {a} ({m[a]['z']:.0f} sigma), {m[b]['cont']:.1f} in fibre {b}; no ThAr or comb lines"
                else:
                    reason = f"continuum in both fibres ({m['L']['cont']:.1f} and {m['U']['cont']:.1f} e- per column), no ThAr or comb lines"
            else:
                reason = f"no ThAr or comb lines and no significant continuum (L {m['L']['z']:.1f}, U {m['U']['z']:.1f} sigma)"
        else:
            reason = f"ThAr or comb lines in both fibres ({m['L']['lines']} and {m['U']['lines']})"
        if star is None:
            if header_hint in ('L', 'U'):
                star = OTHER[header_hint]; source = 'header'
            else:
                star = usual; source = 'usual'
        if star is not None:
            if content[star] == 'LIGHT':
                content[star] = 'STAR'
    else:
        # target + sky against sky, both relative to the flat
        ok = np.isfinite(L['ord_rel']) & np.isfinite(U['ord_rel'])
        if ok.sum() >= 3:
            dl = L['ord_rel'][ok] - U['ord_rel'][ok]
            scl = L['ord_rel'][ok] / np.where(L['ord_cont'][ok] != 0, L['ord_cont'][ok], np.nan)        # e- -> relative, per order
            scu = U['ord_rel'][ok] / np.where(U['ord_cont'][ok] != 0, U['ord_cont'][ok], np.nan)
            de = np.hypot(L['ord_err'][ok] * np.abs(scl), U['ord_err'][ok] * np.abs(scu))
            fin = np.isfinite(dl) & np.isfinite(de) & (de > 0)
            if fin.sum() >= 3:
                z = float(np.sum(dl[fin] / de[fin]) / np.sqrt(fin.sum()))
                a = 'L' if z > 0 else 'U'; b = OTHER[a]
                agree = float(np.mean((dl[fin] > 0) == (z > 0)))
                ratio = m[a]['rel'] / m[b]['rel'] if m[b]['rel'] > 0 else np.inf
                if abs(z) >= CONT_MIN_Z and agree >= CONT_MIN_ORDERS and ratio >= RATIO_MIN[mode] and _continuum(m[a]):
                    star = a; source = 'continuum'
                    reason = f"fibre {a} is {ratio:.1f} times fibre {b} relative to the flat ({abs(z):.0f} sigma, {agree:.0%} of the orders)"
                else:
                    reason = f"fibres not told apart (ratio {ratio:.2f} relative to the flat, {abs(z):.1f} sigma, {agree:.0%} of the orders)"
        if star is None:
            star = usual; source = 'usual'
            reason = reason or 'too few orders measured'
        content[star] = 'STAR' if _continuum(m[star]) else 'NONE'
        content[OTHER[star]] = 'SKY'
    return FibreRoles(mode, star, source, content, reason, L, U)


HS_LAMP_FIBRE = {'ThAr->Fibre O': 'L', 'ThAr->Fibre P': 'U'}     # I2STAGE: the fibre the ThAr lamp was sent into


class FibreIdentification:
    """Pipeline step: the fibre of the target in one science frame, found before the frame is rectified.

    sci_file    : the bias-subtracted science frame (primary HDU, electrons)
    master_flat : the night's master flat on the same pixels (primary HDU)
    order_file  : the trace of that flat (not the rectified one)
    mode        : 'HS', 'HR', 'MR' or 'LR'

    execute() writes STARFIB, STARFSRC, STARFSWP and the numbers of the two fibres (FibreRoles.cards) into the primary
    header and returns the FibreRoles. The extraction (HS: which fibre is summed), the drift (HS: which fibre is the
    reference) and the order merge (which fibre is the target, which the sky) follow STARFIB. A frame is never lost to
    this step: when it fails, the usual fibre of the mode is taken and the header says so.
    """

    def __init__(self, sci_file, master_flat, order_file, mode):
        self.sci_file = sci_file; self.master_flat = master_flat; self.order_file = order_file; self.mode = mode

    def execute(self):
        name = os.path.basename(self.sci_file)
        try:
            with fits.open(self.sci_file) as h:
                sci = np.array(h[0].data, dtype=float); hdr = h[0].header
                try:
                    ron = float(hdr.get('RONOISE'))
                except (TypeError, ValueError):
                    ron = None
                hint = HS_LAMP_FIBRE.get(str(hdr.get('I2STAGE', '')).strip()) if self.mode == 'HS' else None
                try:
                    exptime = float(hdr.get('EXPTIME'))
                except (TypeError, ValueError):
                    exptime = None
            flat = np.array(fits.getdata(self.master_flat, 0), dtype=float)
            roles = identify_fibres(sci, flat, load_traces(self.order_file), self.mode, ron=ron, header_hint=hint, exptime=exptime)
        except Exception as e:
            logger.warning(f"FibreIdentification: failed for {name} ({e.__class__.__name__}: {e}); the usual fibre is taken")
            nothing = dict(cont=np.nan, z=0.0, lines=0, teeth=0, snr=np.nan)
            roles = FibreRoles(self.mode, USUAL_STAR[self.mode], 'usual', {'L': 'NONE', 'U': 'NONE'}, 'identification failed', nothing, nothing)
        with fits.open(self.sci_file, mode='update') as h:
            for key, value, comment in roles.cards():
                h[0].header[key] = (value, comment)
        names = FIBRE_NAME.get(self.mode, {})
        fib = lambda f: f"{f} ({names[f]})" if f in names else f
        text = (f"FibreIdentification: {name}: target in fibre {fib(roles.star)} [{roles.source}]; fibre L: {roles.content['L']}, "
                f"fibre U: {roles.content['U']}; {roles.reason}")
        if roles.swapped:
            logger.warning(text + f". This is not the usual fibre of {self.mode}.")
        else:
            logger.info(text)
        return roles
