"""Which ThAr arc gives the wavelengths of a night: checks on the arcs, and the search through other nights.

An arc is tested twice.

  1. Before it is used for anything (check_frame): its spectrum, a plain sum along the order trace, is matched to the
     stored reference arcs of LR, MR, HR and HS. The margin is the match to the arc's own mode minus the best match to
     another mode (HR and HS look the same and count as one). Below MIN_MARGIN the arc is of another mode than its
     header says, or empty. Measured on 923 raw arcs of 2023-2026: every wrong or empty arc is at 0.09 or lower, every
     real one at 0.13 or higher.
  2. After the wavelength fit (check_wave): each fibre needs MIN_LINES of the usual number of lines, and a centroid
     error below MAX_CENTROID times the usual one. Good arcs of 2018-2026 have 0.53 or more of the usual lines; weak or
     empty arcs 0.33 or fewer.

The arcs of the night itself are used when one of them passes. Otherwise the other nights are tried, nearest first, up
to a number of nights either side (ARC_NIGHTS, option --arc-nights) and never across an intervention on the
spectrograph. When none passes, that arm and mode is not reduced. An arc named by hand (option --arc) is used whatever
the checks say, from any night; the checks then only warn.
"""
import os
import re
from collections import namedtuple

import arrow
import numpy as np
import pandas as pd
from astropy.io import fits

from .find_nearest_files import MAX_SEARCH_DAYS
from .provenance import file_is_current
from .sort_files import SortFiles
from .summed_arc import one_fibre_pair, P_ARC, O_ARC

ARC_NIGHTS = 30             # nights searched either side of the science night
MIN_MARGIN = 0.12           # test 1
MIN_LINES = 0.45            # test 2: fraction of the usual number of lines
MAX_CENTROID = 2.0          # test 2: times the usual centroid error

# Usual lines and centroid error (m/s) of an arc, the poorer of its two fibres: medians of the arcs of 2023-2026
USUAL = {('H', 'HR'): (648, 86), ('R', 'HR'): (490, 69), ('H', 'HS'): (935, 80), ('R', 'HS'): (502, 76),
         ('H', 'MR'): (609, 94), ('R', 'MR'): (497, 84), ('H', 'LR'): (355, 287), ('R', 'LR'): (382, 266)}

# First night after each change to the spectrograph, and the arms it moved. An arc from the other side of one of these
# is not used (across that of August 2024 the wavelengths differ by 7-12 km/s). Those up to 2022 are the nights on which
# the orders jumped on the flats by a pixel or more; the later ones are seen in the arc lines too.
INTERVENTIONS = (('20141022', 'H'), ('20150625', 'R'), ('20180827', 'HR'), ('20181113', 'HR'), ('20220210', 'HR'),
                 ('20240820', 'HR'), ('20261022', 'HR'), ('20261030', 'H'))

ROWS = range(8, 30, 3)      # orders compared (rows of the extracted arrays, in both arms)
MODES = ('LR', 'MR', 'HR', 'HS')
REFERENCE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'wave_cal')

Verdict = namedtuple('Verdict', 'good reason margin lines centroid')
_references = {}


# ---- the two tests --------------------------------------------------------------------------------------------------

def _contrast(flux):
    """an order ready to be matched: square root of the light above the median, mean removed"""
    y = np.nan_to_num(np.asarray(flux, dtype=float)[20:-20])
    y = np.sqrt(np.clip(y - np.median(y), 0, None))
    return y - y.mean()


def _reference(arm, mode):
    if (arm, mode) not in _references:
        with fits.open(os.path.join(REFERENCE_DIR, f'{mode}_Super_Arc_{arm}_Reference.fits')) as hdul:
            flux = np.array(hdul['FIBRE_U'].data)
        _references[arm, mode] = {o: _contrast(flux[o]) for o in ROWS}
    return _references[arm, mode]


def mode_margin(orders, arm, mode):
    """Match of an arc to its own mode minus its best match to another mode. `orders`: {row: flux} of fibre U. The match
    is the highest point of the normalised cross-correlation with the reference arc, median over the orders."""
    match = {}
    for m in MODES:
        peaks = []
        for o, flux in orders.items():
            x, y = _contrast(flux), _reference(arm, m)[o]
            n = 2 * len(x)
            c = np.fft.irfft(np.fft.rfft(x, n) * np.conj(np.fft.rfft(y, n)))
            peaks.append(c.max() / np.sqrt((x ** 2).sum() * (y ** 2).sum() + 1e-9))
        match[m] = float(np.median(peaks))
    others = [m for m in MODES if m != mode and {m, mode} != {'HR', 'HS'}]
    return match[mode] - max(match[m] for m in others)


def _trace_sum(frame, order_file):
    """{row: flux} of fibre U: the frame summed along the order trace, straight up the columns"""
    image = np.asarray(fits.getdata(frame, 0), dtype=np.float32)
    trace = pd.read_csv(order_file, index_col=0)
    coeffs = trace[[c for c in trace.columns if c.startswith('Coeff')]].to_numpy(dtype=float)
    ny, nx = image.shape
    x = np.arange(nx)
    orders = {}
    for o in ROWS:
        i = 2 * o + 1                               # the traces come in pairs: fibre L, fibre U
        y = np.floor(np.polyval(coeffs[i][::-1], x)).astype(int)
        flux = np.zeros(nx)
        for dy in range(-int(trace['BottomEdge'].iloc[i]), int(trace['TopEdge'].iloc[i])):
            flux += image[np.clip(y + dy, 0, ny - 1), x]
        outside = (x < trace['X1'].iloc[i]) | (x > trace['X2'].iloc[i])
        flux[outside] = np.median(flux[~outside])
        orders[o] = flux
    return orders


def _margin_reason(margin):
    if margin >= MIN_MARGIN:
        return ''
    return f'match margin {margin:.2f}, needs {MIN_MARGIN}: another mode or empty'


def check_frame(frame, order_file, arm, mode):
    """Test 1, on a bias-subtracted arc."""
    try:
        margin = mode_margin(_trace_sum(frame, order_file), arm, mode)
    except Exception as e:
        return Verdict(False, f'could not be checked ({e.__class__.__name__}: {e})', np.nan, 0, np.nan)
    reason = _margin_reason(margin)
    return Verdict(not reason, reason, margin, 0, np.nan)


def check_wave(master_wave, arm, mode):
    """Both tests, on a Master Wave (also on those made before the checks existed)."""
    try:
        with fits.open(master_wave) as hdul:
            flux = hdul['FIBRE_U'].data
            margin = mode_margin({o: np.array(flux[o]) for o in ROWS}, arm, mode)
            stats = [hdul[ext].header for ext in ('WAVE_U', 'WAVE_L')]
            lines = min(int(h['WAVENLIN']) for h in stats)
            centroid = max(float(h['WAVECERR']) for h in stats)
    except Exception as e:
        return Verdict(False, f'wavelength solution could not be checked ({e.__class__.__name__}: {e})', np.nan, 0, np.nan)
    usual_lines, usual_centroid = USUAL[arm, mode]
    reasons = [_margin_reason(margin)] if margin < MIN_MARGIN else []
    if lines < MIN_LINES * usual_lines:
        reasons.append(f'only {lines} lines fitted (usually {usual_lines})')
    if not centroid < MAX_CENTROID * usual_centroid:
        reasons.append(f'line positions good to {centroid:.0f} m s^-1 (usually {usual_centroid})')
    return Verdict(not reasons, '; '.join(reasons), margin, lines, centroid)


# ---- the search -----------------------------------------------------------------------------------------------------

def stamp_of(name):
    """'202612190004' from the name of a frame or of anything named after it ('' without one)"""
    found = re.search(r'[HR](\d{12})', os.path.basename(str(name)))
    return found.group(1) if found else ''


class ArcNight(namedtuple('ArcNight', 'night arcs drift pair')):
    """The raw arcs of one night: `arcs` those that light both fibres, `drift` the HS one-fibre arcs. An HS night before
    August 2019 has no arc in both fibres: its arc is the sum of the two one-fibre arcs of `pair` (otherwise None), made
    once they are bias-subtracted."""
    @property
    def names(self):
        """raw frames the wavelength arcs are made of"""
        return [os.path.basename(f)[:-5] for f in self.arcs or self.pair[:2]]

    @property
    def stamps(self):
        """stamps of the wavelength arcs, as in the names of their Master Waves"""
        if self.arcs:
            return [stamp_of(f) for f in self.arcs]
        p = stamp_of(self.pair[0])
        return [f'{p[:8]}9{int(p[8:]) % 1000:03d}']         # the name summed_arc() gives


class ArcSearch:
    """The arcs a run for `night` may use, night by night, and what is known about them. `arcs` and `drift` are the raw
    arcs of the night itself, as SortFiles returns them."""

    def __init__(self, night, arm, mode, base_dir, arm_colour, logger, arcs, drift, limit=ARC_NIGHTS, named=None):
        self.night, self.arm, self.mode = night, arm, mode
        self.root = os.path.join(base_dir, arm_colour)
        self.limit, self.logger = int(limit), logger
        self.refused = {}                   # stamp: reason, of the arcs refused in this run
        self.named = None
        self._nights, self._stored = {night: self._arc_night(night, arcs, drift)}, {}
        if named:
            self.named = self._named_night(named)

    # -- arcs of a night
    def raw_dir(self, night):
        return os.path.join(self.root, night[:4], night[4:8], 'raw/')

    def reduced_dir(self, night):
        return os.path.join(self.root, night[:4], night[4:8], 'reduced/')

    @staticmethod
    def _arc_night(night, arcs, drift):
        pair = None if arcs else one_fibre_pair(drift)
        return ArcNight(night, arcs, drift, pair) if arcs or pair else None

    def _arcs_of(self, night):
        """ArcNight, or None when the night has no arc of the mode"""
        if night not in self._nights:
            found = None
            if os.path.isdir(self.raw_dir(night)):
                sorted_files = SortFiles(self.raw_dir(night), self.logger, [self.arm], mode=self.mode, with_drift=True)
                found = self._arc_night(night, sorted_files[2], sorted_files[5])
            self._nights[night] = found
        return self._nights[night]

    def _named_night(self, name):
        stamp = stamp_of(name)
        night = stamp[:8]
        path = self.raw_dir(night) + self.arm + stamp + '.fits'
        if not os.path.isfile(path):
            raise FileNotFoundError(f'the arc named by hand, {path}, does not exist')
        drift = []
        if self.mode == 'HS':
            drift = SortFiles(self.raw_dir(night), self.logger, [self.arm], mode=self.mode, with_drift=True)[5]
            stage = str(fits.getheader(path).get('I2STAGE', '')).strip()
            if stage in (P_ARC, O_ARC):     # one fibre only: summed with the arc of the other fibre nearest to it
                drift = [f for f in drift if stamp_of(f) == stamp or str(fits.getheader(f).get('I2STAGE', '')).strip() != stage]
                pair = one_fibre_pair(drift)
                if pair is None:
                    raise ValueError(f'{path} lights one fibre only and that night has no arc of the other fibre to add to it')
                return ArcNight(night, [], drift, pair)
        return ArcNight(night, [path], drift, None)

    def _shift(self, days):
        return arrow.get(self.night, 'YYYYMMDD').shift(days=days).format('YYYYMMDD')

    def _intervention(self, night):
        """the first night after the change that lies between `night` and the science night ('' if none does)"""
        first, last = sorted((night, self.night))
        return next((d for d, arms in INTERVENTIONS if self.arm in arms and first < d <= last), '')

    def nights(self, limit=None):
        """The nights with arcs, in the order they are to be tried: the night itself, then outwards (the night before
        first). Only the arc named by hand when there is one."""
        if self.named:
            yield self.named
            return
        for step in range(0, (self.limit if limit is None else limit) + 1):
            for shift in ((-step, step) if step else (0,)):
                night = self._shift(shift)
                if not self._intervention(night) and self._arcs_of(night):
                    yield self._arcs_of(night)

    # -- what is known about an arc
    def stored(self, stamp):
        """Verdict on the Master Wave on disk of an arc; None when there is none, or when it says nothing about the arc:
        made by an older recipe, or a bad solution with a tilt from another arc that is bad itself"""
        if stamp not in self._stored:
            path = os.path.join(self.reduced_dir(stamp[:8]), f'{self.mode}_Master_Wave_{self.arm}{stamp}.fits')
            verdict = None
            if os.path.isfile(path) and file_is_current(path, 'wave'):
                verdict = check_wave(path, self.arm, self.mode)
                tilt = stamp_of(fits.getheader(path).get('TILTFILE', ''))
                if not verdict.good and tilt != stamp and self.is_bad(tilt):
                    verdict = None
            self._stored[stamp] = verdict
        return self._stored[stamp]

    def is_bad(self, stamp):
        """True when the arc was refused in this run or its Master Wave on disk fails the checks"""
        return stamp in self.refused or (bool(stamp) and self.stored(stamp) is not None and not self.stored(stamp).good)

    def refuse(self, arc_file, reason):
        self.logger.warning(f'Arc {self.arm}{stamp_of(arc_file)} is not used: {reason}')
        self.refused[stamp_of(arc_file)] = reason

    def accept(self, arc_file, verdict):
        """Whether to go on with an arc after a test. One named by hand is always used."""
        if verdict.good:
            return True
        if self.named:
            self.logger.warning(f'Arc {self.arm}{stamp_of(arc_file)}, named by hand, is used although it fails the check: {verdict.reason}')
            return True
        self.refuse(arc_file, verdict.reason)
        return False

    def frame_passes(self, arc_file, order_file):
        """Test 1; an arc whose Master Wave on disk is good or bad already is not tested again"""
        stored = self.stored(stamp_of(arc_file))
        return self.accept(arc_file, stored or check_frame(arc_file, order_file, self.arm, self.mode))

    def wave_passes(self, arc_file, master_wave):
        """Both tests on the Master Wave of an arc just made or read"""
        self._stored[stamp_of(arc_file)] = verdict = check_wave(master_wave, self.arm, self.mode)
        return self.accept(arc_file, verdict)

    def tilt_is_bad(self, wave_file):
        """True when the slit tilt in a Master Wave was measured on another arc, one that fails the checks"""
        tilt = stamp_of(fits.getheader(wave_file).get('TILTFILE', ''))
        return tilt != stamp_of(wave_file) and self.is_bad(tilt)

    # -- products already on disk
    def product_is_settled(self, header):
        """True when a product already has the arc this run would give it: it, and the arc its tilt comes from, pass the
        checks, and every arc that comes before it in the search was refused. A product made with an arc named by hand
        is left alone, unless this run names another."""
        used, tilt = stamp_of(header.get('MSTRWAVE', '')), stamp_of(header.get('TILTFILE', ''))
        if self.named:
            return used in self.named.stamps
        if header.get('ARCHAND', False):
            return True
        refused = {str(header[k]).split()[0][1:] for k in header if k.startswith('ARCREJ')}
        for arcs in self.nights(max(self.limit, int(header.get('ARCLIMIT', 0)))):
            if used in arcs.stamps:
                known = self.stored(used) is not None or 'ARCMARG' in header
                return known and not self.is_bad(used) and not self.is_bad(tilt)
            if any(s not in refused and not self.is_bad(s) for s in arcs.stamps):
                return False
        return False

    # -- records
    def cards(self, wave_file):
        """Header cards of a science frame about its wavelength arc"""
        stamp = stamp_of(wave_file)
        verdict = self.stored(stamp)
        nights = (arrow.get(stamp[:8], 'YYYYMMDD') - arrow.get(self.night, 'YYYYMMDD')).days
        out = [('ARCCHK', 'PASS' if verdict.good else 'FAIL', 'checks of the wavelength arc'),
               ('ARCMARG', round(verdict.margin, 3) if np.isfinite(verdict.margin) else 'nan', 'arc: match to its mode minus best other mode'),
               ('ARCNLIN', verdict.lines, 'arc: lines fitted, poorer fibre'),
               ('ARCCERR', round(verdict.centroid, 1) if np.isfinite(verdict.centroid) else 'nan', '[m s^-1] arc: centroid error, poorer fibre'),
               ('ARCNIGHT', nights, 'nights from the science frame to the arc'),
               ('ARCLIMIT', self.limit, 'nights searched for an arc either side'),
               ('ARCHAND', bool(self.named), 'arc named by hand')]
        for k, (refused, reason) in enumerate(list(self.refused.items())[:99], 1):
            out.append((f'ARCREJ{k:02d}', f'{self.arm}{refused} {reason}'[:67], ''))
        return out

    def report_none(self):
        """Log that no arc is usable, what was refused, and the nearest arcs that were not looked at"""
        lines = [f'No usable {self.mode} arc for {self.night} within {self.limit} nights: {self.mode} of the {self.arm} arm is not reduced']
        if self.named:
            lines = [f'The arc named by hand gives no wavelength solution: {self.mode} of the {self.arm} arm of {self.night} is not reduced']
        lines += [f'   not used: {self.arm}{s}: {why}' for s, why in self.refused.items()]
        further = []
        for step in range(1, MAX_SEARCH_DAYS + 1):
            for shift in (-step, step):
                night = self._shift(shift)
                change = self._intervention(night)
                if (step > self.limit or change) and self._arcs_of(night):
                    side = 'before' if shift < 0 else 'after'
                    further.append(f'   {" ".join(self._arcs_of(night).names)}: {step} night{"s" if step > 1 else ""} {side}'
                                   + (f', across the change to the spectrograph of {change}' if change else ''))
            if len(further) >= 3:
                break
        if further:
            lines += ['Nearest arcs not looked at (not checked). Search further with --arc-nights N, or name one with --arc:'] + further
        self.logger.error('\n'.join(lines))
