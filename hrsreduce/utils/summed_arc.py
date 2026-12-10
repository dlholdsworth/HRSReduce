"""
The wavelength arc of an HS night that has no both-fibre arc.

Until July 2019 the daily HS arcs were a 'ThAr->Fibre P' arc and a 'ThAr->Fibre O' arc; the 'Reference Fibre' arc, which
lights both fibres at once, came in August 2019. The wavelength solution and the line tilt are taken from one frame
with the lines of both fibres. For a night without such a frame the two one-fibre arcs are added: each fibre of the sum
holds the lines of its own arc, and everything after that runs as on any other night.

Checked on 20180102, 20180223 and 20180225 against solving each fibre on its own arc: the same line widths (to
0.03 %) and the same wavelengths (within 2 m/s on average).

    one_fibre_pair    the 'ThAr->Fibre P' arc and the 'ThAr->Fibre O' arc of a list that are closest in time, when both
                      carry light (from August 2019 the lamp sent into fibre O alone gives about 1 % of the light of
                      the P arc: such a pair is not used)
    summed_arc        adds two bias-subtracted arcs and writes the sum next to them
"""
import logging
import os
import re

import numpy as np
from astropy.io import fits

logger = logging.getLogger(__name__)

P_ARC = 'ThAr->Fibre P'
O_ARC = 'ThAr->Fibre O'
MAX_GAP_MIN = 30.0              # a pair further apart than this is still used, with a warning
MAX_LIGHT_RATIO = 30.0          # the two arcs must be within this factor of each other in light. 2015 to July 2019
                                # the O arc has up to 19 times the light of the P arc (9-11 times for months in the
                                # blue arm); from August 2019 the O arc has 1-2 % of the P arc (a factor 40-80)


def _start(header):
    """start of the exposure in days (from DATE-OBS and TIME-OBS), or None"""
    try:
        d = str(header['DATE-OBS']).strip()[:10]; t = str(header['TIME-OBS']).strip()
        y, mo, da = (int(v) for v in d.split('-')); hh, mm, ss = t.split(':')[:3]
        return (np.datetime64(f'{y:04d}-{mo:02d}-{da:02d}') - np.datetime64('2000-01-01')).astype(float) + (int(hh) + int(mm) / 60.0 + float(ss) / 3600.0) / 24.0
    except Exception:
        return None


def _light(file):
    """light of an arc: mean of its brightest 0.1 % of pixels above the median (a quarter of the pixels is looked at)"""
    d = np.asarray(fits.getdata(file, 0), dtype=np.float32)[::2, ::2].ravel()
    n = max(10, len(d) // 1000)
    return float(np.mean(np.partition(d, len(d) - n)[-n:]) - np.median(d))


def one_fibre_pair(files):
    """(P arc, O arc, minutes between them) for the 'ThAr->Fibre P' and 'ThAr->Fibre O' arcs of `files` that are
    closest in time, or None when one of the two kinds is missing or one of the two is more than MAX_LIGHT_RATIO
    fainter than the other. Works on raw and on bias-subtracted frames."""
    kinds = {P_ARC: [], O_ARC: []}
    for f in files:
        try:
            h = fits.getheader(f)
        except Exception:
            continue
        stage = str(h.get('I2STAGE', '')).strip()
        if stage in kinds:
            kinds[stage].append((f, _start(h)))
    if not kinds[P_ARC] or not kinds[O_ARC]:
        return None
    best = None
    for fp, tp in kinds[P_ARC]:
        for fo, to in kinds[O_ARC]:
            gap = abs(tp - to) * 1440.0 if tp is not None and to is not None else np.inf
            if best is None or gap < best[2]:
                best = (fp, fo, gap)
    try:
        lp, lo = _light(best[0]), _light(best[1])
    except Exception as e:
        logger.warning(f"one_fibre_pair: {os.path.basename(best[0])} or {os.path.basename(best[1])} could not be read ({e.__class__.__name__}: {e})")
        return None
    if not (lp > 0 and lo > 0 and 1.0 / MAX_LIGHT_RATIO <= lo / lp <= MAX_LIGHT_RATIO):
        logger.info(f"one_fibre_pair: {os.path.basename(best[1])} has {lo / lp if lp > 0 else float('nan'):.3f} times the light of "
                    f"{os.path.basename(best[0])}; the two are not added")
        return None
    return best


def summed_arc(p_file, o_file):
    """Adds the bias-subtracted 'ThAr->Fibre P' arc and 'ThAr->Fibre O' arc and writes the sum next to them, under the
    name of the P arc with 9 as the first digit of its sequence number (bgoH201802250012.fits -> bgoH201802259012.fits).
    The header is that of the P arc, with ARCSUM, ARCSUMP, ARCSUMO naming what was added; the read noise is that of two
    frames. Returns the path."""
    with fits.open(p_file) as hp, fits.open(o_file) as ho:
        dp = np.asarray(hp[0].data, dtype=np.float32); do = np.asarray(ho[0].data, dtype=np.float32)
        if dp.shape != do.shape:
            raise ValueError(f'{os.path.basename(p_file)} {dp.shape} and {os.path.basename(o_file)} {do.shape} differ in size')
        H = hp[0].header.copy()
        try:
            H['RONOISE'] = (float(np.hypot(float(hp[0].header['RONOISE']), float(ho[0].header['RONOISE']))), 'Read noise of the two frames added (e-)')
        except Exception:
            pass
        H['I2STAGE'] = 'ThAr->Fibre P + O'
        H['ARCSUM'] = (True, 'sum of a ThAr->Fibre P and a ThAr->Fibre O arc')
        H['ARCSUMP'] = (os.path.basename(p_file), 'the ThAr->Fibre P arc')
        H['ARCSUMO'] = (os.path.basename(o_file), 'the ThAr->Fibre O arc')
        name = os.path.basename(p_file)
        m = re.match(r'(.*?)(\d{4})(\.fits)$', name)
        if m is None:
            raise ValueError(f'no sequence number in {name}')
        out = os.path.join(os.path.dirname(p_file), f'{m.group(1)}9{int(m.group(2)) % 1000:03d}{m.group(3)}')
        fits.PrimaryHDU(data=dp + do, header=H).writeto(out, overwrite=True)
    return out
