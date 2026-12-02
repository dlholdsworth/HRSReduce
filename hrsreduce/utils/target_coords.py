"""
Astrometry of a target from its name, asked of SIMBAD at more than one server.

The barycentric correction (extraction.py, barycentric) needs the position, proper motion, parallax and radial
velocity of the target. They come from SIMBAD, by the OBJECT name of the frame. SIMBAD runs at two sites with the same
database: the CDS in Strasbourg, and a mirror at Harvard. This module asks Strasbourg first and Harvard second, so that
an outage of one site (Strasbourg, from late November 2026) does not send every frame to the header RA/DEC, which
carry no proper motion and no parallax.

    resolve_target      name -> (star, source); star is None when no server gave the star
    forget              empty the memory of this module (answers and failed servers)

How it behaves:

  - A name is asked once per run. Answers are kept, and so is 'SIMBAD does not know this name'.
  - A server that fails, or does not answer within QUERY_DEADLINE_S, is not asked again for SERVER_RETRY_S: a dead
    server costs one wait, not one wait per frame. A name that no server could be asked about is not kept, so it is
    asked again once a server is due.
  - A server that answers 'unknown name' is not treated as failed, and the next server is still asked.
  - Nothing here raises. Without a star the caller uses the header coordinates.

The query is barycorrpy's own (barycorrpy.utils.get_stellar_data), so the values are exactly those barycorrpy uses
when it is given the name. It runs in a thread that is abandoned at the deadline, because the time limit of astroquery
depends on its version (60 s per request up to 0.4.7; no limit on the request from 0.4.8).
"""
import logging
import threading
import time

import astroquery.simbad as aq_simbad
from barycorrpy.utils import get_stellar_data

logger = logging.getLogger(__name__)

# (server, value written to BARYSRC), in the order in which they are asked
SIMBAD_SERVERS = (
    ("simbad.cds.unistra.fr", "SIMBAD"),
    ("simbad.harvard.edu", "SIMBAD (Harvard mirror)"),
)
QUERY_DEADLINE_S = 20.      # longest wait for the answer of one server
SERVER_RETRY_S = 600.       # a server that failed is not asked again for this long

STAR_KEYS = ("ra", "dec", "pmra", "pmdec", "px", "rv", "epoch")     # the barycorrpy arguments that describe the star

_lock = threading.Lock()
_answers = {}       # name -> (star, source), or (None, reason) when SIMBAD does not know the name
_retry_after = {}   # server -> time.monotonic() from which it is asked again


def forget():
    """Empty the memory of this module: the answers of this run and the servers that failed."""
    with _lock:
        _answers.clear()
        _retry_after.clear()


def _unknown_name(error):
    """True if the error means that SIMBAD answered and does not know the name.

    barycorrpy raises ValueError('... target not found ...') on an empty answer of astroquery < 0.4.8, and runs into
    an IndexError on the empty table of astroquery >= 0.4.8.
    """
    return isinstance(error, IndexError) or (isinstance(error, ValueError) and "not found" in str(error))


def _short(error, n=100):
    """First line of an error message, at most n characters."""
    lines = str(error).strip().splitlines()
    return lines[0][:n] if lines else ""


def _ask(server, name, deadline_s):
    """Return the star of get_stellar_data(name) from one server; raise if it fails or takes longer than deadline_s."""
    cls = aq_simbad.SimbadClass
    saved = (aq_simbad.conf.server, getattr(cls, "SIMBAD_URL", None), getattr(cls, "TIMEOUT", None))
    result = {}

    def work():
        try:
            result["star"] = get_stellar_data(name)[0]
        except BaseException as e:
            result["error"] = e

    try:
        aq_simbad.conf.server = server
        # astroquery < 0.4.8 (script interface) fixes the address and the time limit when it is imported
        if saved[1] is not None:
            cls.SIMBAD_URL = "https://" + server + "/simbad/sim-script"
        if saved[2] is not None:
            cls.TIMEOUT = deadline_s
        thread = threading.Thread(target=work, name="simbad " + server, daemon=True)
        thread.start()
        thread.join(deadline_s)
    finally:
        aq_simbad.conf.server = saved[0]
        if saved[1] is not None:
            cls.SIMBAD_URL = saved[1]
        if saved[2] is not None:
            cls.TIMEOUT = saved[2]

    if thread.is_alive():
        raise TimeoutError(f"no answer within {deadline_s:.0f} s")
    if "error" in result:
        raise result["error"]
    return result["star"]


def resolve_target(name):
    """Return (star, source) for the name of a target.

    star    dict with ra, dec [deg, ICRS], pmra, pmdec [mas/yr], px [mas], rv [m/s] and epoch [JD], ready to be passed
            to barycorrpy.get_BC_vel and barycorrpy.JDUTC_to_BJDTDB; None if no server gave the star
    source  the BARYSRC value of the server that answered; if star is None, the reason

    Never raises.
    """
    name = str(name or "").strip()
    if not name:
        return None, "no target name"

    with _lock:
        if name in _answers:
            return _answers[name]

        unknown = False     # a server answered that it does not know the name
        notes = []
        for server, source in SIMBAD_SERVERS:
            wait = _retry_after.get(server, 0.) - time.monotonic()
            if wait > 0.:
                notes.append(f"{server} failed earlier, asked again in {wait:.0f} s")
                continue
            try:
                found = _ask(server, name, QUERY_DEADLINE_S)
                star = {k: found[k] for k in STAR_KEYS}
            except Exception as e:
                if _unknown_name(e):
                    unknown = True
                    notes.append(f"{server} does not know the name")
                else:
                    _retry_after[server] = time.monotonic() + SERVER_RETRY_S
                    notes.append(f"{server} failed, {type(e).__name__}")
                    logger.warning(f"target_coords: SIMBAD at {server} failed for {name!r} ({type(e).__name__}: "
                                   f"{_short(e)}); not asked again for {SERVER_RETRY_S:.0f} s")
                continue
            if server != SIMBAD_SERVERS[0][0]:
                logger.info(f"target_coords: {name!r} resolved at {server} ({'; '.join(notes)})")
            _answers[name] = (star, source)
            return _answers[name]

        reason = "; ".join(notes)
        if unknown:
            _answers[name] = (None, reason)
        return None, reason
