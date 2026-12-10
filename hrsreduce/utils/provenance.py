"""Recipe keys of the cached products.

The pipeline reuses a product it finds on disk (master bias, master flat, order trace, rectified images, variance,
Master Wave, science product) instead of making it again. To stop products made by older code from being reused, each
product carries a recipe key: the version of the last code change that alters it. A product whose key is missing
(made before 1.3.7) or differs from the value below is rebuilt.

When a change alters a product, set its value here to the new version; products made before are then rebuilt on the
next run. A version bump that does not alter a product leaves its key alone, so nothing is redone needlessly.

The science product is the end of the chain: it carries every key of the table and is reduced again when any of
them differs. So changing the value of any row redoes the science frames as well; a change in a step without a row
of its own (extraction, drift, order merge, fibre identification, slit tilt, ...) is recorded in the 'sci' row.

Products in electrons (master bias, master flat, Master Wave) are also rebuilt when the gain they were made with
differs from the gain L0Corrections applies now (file_is_current with `gain`), so a change of
hrsreduce/L0_Corrections/gain_table.csv redoes only the products of the nights it changes.
"""
import os

from astropy.io import fits

from hrsreduce import __version__
from hrsreduce.L0_Corrections.gain_table import gains_for

#            kind      header key   recipe   what made it change
RECIPES = {'bias':  ('RCPBIAS',  '1.3.3'),  # read noise from bias pairs (1.3.2); noise-model stacking (1.3.3)
           'flat':  ('RCPFLAT',  '1.4.1'),  # noise-model stacking (1.3.3), flat check (1.3.5), no red column-minimum background (1.3.6); frames stacked at a common lamp level (1.4.1)
           'trace': ('RCPTRACE', '1.3.7'),  # reference tracer (1.3.6); top-pair span (1.3.7)
           'rect':  ('RCPRECT',  '1.3.9'),  # trace taken at the source column, real X1/X2 (1.3.7); interval overlap across the slit (1.3.9)
           'var':   ('RCPVAR',   '1.3.7'),  # no flat term; the master flat's own VAR = UNC^2 (1.3.7)
           'wave':  ('RCPWAVE',  '1.3.11'),  # 2027 HR/MR line lists (1.3.1); rectification fix and top-pair span (1.3.7); exact linear solve, no duplicate WAVE_*, line-fit cap, interval overlap across the slit (1.3.9); HS seed lists without bad entries, _2027 (1.3.10); red HS: far-red line 8103.693 in row 27 of the seed lists, tilt from the night's arc (1.3.11)
           'sci':   ('RCPSCI',   '1.4.2'),  # the steps of a science frame without a row above: extraction, drift, order merge, fibre identification, slit tilt (key added in 1.4.1); order merge: counts per Angstrom in straight lines between the pixel centres, no steps at the pixel edges (1.4.2)
           }


def rows(kind):
    """The rows of RECIPES a product of `kind` answers to: its own, and for the science product ('sci') every row."""
    return list(RECIPES) if kind == 'sci' else [kind]


def stamp(header, kind):
    """Write the recipe key (for the science product: every key) of `kind`, and the pipeline version, into a FITS
    header."""
    for row in rows(kind):
        key, value = RECIPES[row]
        header[key] = (value, f'hrsreduce recipe of the {row} step')
    header['HRSVERS'] = (str(__version__), 'hrsreduce version that wrote this')


def is_current(header, kind):
    """True when the header carries the current recipe key (for the science product: every key) of `kind`."""
    return all(str(header.get(RECIPES[row][0], '')).strip() == RECIPES[row][1] for row in rows(kind))


def gain_of(header):
    """The gain (e-/ADU) a frame or product was made with: AVG_GAIN, else the first GAIN value (None if neither)."""
    for key in ('AVG_GAIN', 'GAIN'):
        try:
            return float(str(header[key]).split()[0])
        except (KeyError, ValueError, IndexError):
            continue
    return None


def frame_gain(path, ext=0):
    """gain_of() of a FITS file (None if it cannot be read)."""
    try:
        return gain_of(fits.getheader(path, ext))
    except Exception:
        return None


def file_is_current(path, kind, ext=0, gain=None):
    """True when extension `ext` of the FITS file carries the current recipe key of `kind` (False if unreadable) and,
    when `gain` is given, was made with that gain (to 1e-4)."""
    try:
        header = fits.getheader(path, ext)
    except Exception:
        return False
    if not is_current(header, kind):
        return False
    if gain is None:
        return True
    made = gain_of(header)
    return made is not None and abs(made - gain) <= 1e-4 * abs(gain)


def raw_frame_gain(path, arm, night):
    """The gain (e-/ADU) L0Corrections gives a raw frame of `night` now: the mean over its amplifiers, as it writes to
    AVG_GAIN (None if the frame cannot be read)."""
    try:
        header = fits.getheader(path)
        gains, _ = gains_for(header, arm, night, header.get('NAMPS', 1))
        return sum(gains) / len(gains)
    except Exception:
        return None


def product_is_current(product, kind, raw_files, arm, night):
    """True when the product (`kind` 'bias', 'flat' or 'sci') made from `raw_files`, the raw frames of `night`, is on
    disk and current: the recipe key of today's code and the gain those frames get now. The same test MasterBias and
    MasterFlat make on the processed frames, made here on the raw ones, so that they need not be processed to find
    out."""
    if not raw_files or not os.path.isfile(product):
        return False
    gain = raw_frame_gain(raw_files[0], arm, night)
    return gain is not None and file_is_current(product, kind, gain=gain)
