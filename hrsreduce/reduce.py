"""
HRSReduce: SALT High Resolution Spectrograph Reduction Pipeline
==========================================================

This script provides the main entry point for reducing SALT HRS data.
It coordinates the full reduction workflow including calibration,
order tracing, spectral extraction, wavelength calibration, and
order merging.

The pipeline performs the following major steps:

    1. Sort raw files by type (science, arc, flat, bias, etc.)
    2. Apply Level-0 detector corrections (overscan, gain, orientation)
    3. Construct master calibration frames (bias, flat)
    4. Trace echelle orders
    5. Correct slit tilt and curvature
    6. Extract spectra
    7. Compute wavelength calibration
    8. Apply blaze correction
    9. Merge spectral orders

Authors
-------
Daniel Holdsworth
daniel.l.holdsworth@gmail.com

Version
-------
1.0 – Initial HRSReduce implementation

License
-------
TBD – Insert project license (e.g. MIT, BSD, GPL).
"""

# -----------------------------------------------------------------------------
# Standard library imports
# -----------------------------------------------------------------------------

import logging
import os
from os.path import dirname, join
import os.path as _osp
import numpy as np
import arrow

from datetime import datetime
# -----------------------------------------------------------------------------
# Local package imports
# -----------------------------------------------------------------------------

from . import __version__, util

# Utility modules
from hrsreduce.utils.sort_files import SortFiles
from hrsreduce.utils.cr_masking import CosmicRayMasking
from hrsreduce.utils.find_nearest_files import FindNearestFiles
from hrsreduce.utils.flat_check import usable_flats

# Level-0 detector corrections
from hrsreduce.L0_Corrections.level0corrections import L0Corrections

# Calibration frame construction
from hrsreduce.master_bias.master_bias import MasterBias, SubtractBias
from hrsreduce.master_flat.master_flat import MasterFlat, FlatBackground
from hrsreduce.master_flat.normalisation import FlatNormalisation

# Variance frame generation
from hrsreduce.var_ext.var_ext import VarExts

# Order tracing and rectification
from hrsreduce.order_trace.order_trace import OrderTrace
from hrsreduce.extraction.order_rectification import OrderRectification
from hrsreduce.extraction.slit_correction import SlitCorrection
   
RECT_KERNEL = 'lanczos2_overlap'   # one-pass rectification: Lanczos-2 along x, flux-conserving interval overlap across
                                   # the slit 
MAX_LFC_TILT_TRIES = 3             # tilt_source='lfc': comb frames tried in turn before the arc is used (a comb frame
                                   # can be dark)

# Spectral extraction
from hrsreduce.extraction.extraction import SpectralExtraction, frame_mid_jd
from hrsreduce.utils.provenance import file_is_current, frame_gain, product_is_current

# Wavelength calibration
from hrsreduce.wave_cal.wave_cal import WavelengthCalibration

# Drift of the HS mode from the simultaneous ThAr
from hrsreduce.drift.drift import DriftReferences, SimultaneousDrift
# Which fibre holds the target, from the frame itself
from hrsreduce.utils.fibre_id import FibreIdentification
# HS nights without a both-fibre arc: the sum of the two one-fibre arcs
from hrsreduce.utils.summed_arc import one_fibre_pair, summed_arc, MAX_GAP_MIN as MAX_ARC_PAIR_GAP_MIN
# Which arc gives the wavelengths: checks on the arcs, and the search through other nights
from hrsreduce.utils.arc_check import ArcSearch, ARC_NIGHTS

# Final spectral processing
from hrsreduce.order_merge.order_merge import OrderMerge

# -----------------------------------------------------------------------------
# Logger configuration
# -----------------------------------------------------------------------------

# Module-level logger used throughout the pipeline.
logger = logging.getLogger(__name__)


def nearest_master_wave(sci_file, master_waves):
    """The Master Wave whose arc mid-exposure is nearest in time to that of the science frame (both from their
    headers, as in the extraction). When a time is unknown the last Master Wave is used, as up to 1.3.6."""
    from astropy.io import fits
    waves = [w for w in master_waves if w]
    if not waves:
        return None
    try:
        t_sci = frame_mid_jd(fits.getheader(sci_file))
        t_arc = [frame_mid_jd(fits.getheader(w)) for w in waves]
    except Exception:
        t_sci, t_arc = None, [None]
    if t_sci is None or any(t is None for t in t_arc):
        logger.warning(f"No time for {os.path.basename(sci_file)} or one of its arcs; using {os.path.basename(waves[-1])}")
        return waves[-1]
    k = int(np.argmin([abs(t_sci - t) for t in t_arc]))
    logger.info(f"Wavelength scale of {os.path.basename(sci_file)}: {os.path.basename(waves[k])}, "
                f"{(t_sci - t_arc[k]) * 24.:+.2f} h from the science frame")
    return waves[k]


def frames_for_master(kind, raw_files, base_dir, arm_colour, sarm, night, mode=None):
    """The raw bias or flat frames of `night` when its master still has to be made; [] when the master is on disk and
    current (recipe and gain). These frames are only used to make the master, so with a current one there is nothing
    to do with them: processing them anyway meant trimming, gain-correcting and (the flats) bias-subtracting them on
    every run, only to delete them again. MasterBias and MasterFlat read the master from disk when given no frames."""
    reduced = base_dir + arm_colour + "/" + night[0:4] + "/" + night[4:8] + "/reduced/"
    master = reduced + master_name(kind, sarm, night, mode)
    if not product_is_current(master, kind, raw_files, sarm, night):
        return raw_files
    logger.info(f"{os.path.basename(master)} is on disk and current: its {len(raw_files)} raw frames are not processed again")
    return []


def master_name(kind, sarm, night, mode=None):
    """File name of the Master Bias ('bias') or of the Master Flat of `mode` ('flat') of `night`."""
    return ("Master_Bias_" if kind == 'bias' else mode + "_Master_Flat_") + sarm + night + ".fits"


def science_frames_to_reduce(raw_files, reduced_dir, sarm, night, calibrations, arc_search):
    """The science frames of `raw_files` that still have to be reduced. A frame is left out when its product
    (<frame>_product.fits in `reduced_dir`) is on disk, current (recipe and gain) and made with the calibrations of
    this run: `calibrations` gives, for the header keys MSTRBIAS and MSTRFLAT, the file names this run would use, and
    `arc_search` says whether the wavelength arc is the one this run would take (ArcSearch.product_is_settled). Every
    other frame is reduced: no product, an older recipe, another gain, other calibrations or an arc that fails the
    checks."""
    from astropy.io import fits
    todo = []
    for raw in raw_files:
        product = reduced_dir + os.path.splitext(os.path.basename(raw))[0] + "_product.fits"
        if product_is_current(product, 'sci', [raw], sarm, night):
            header = fits.getheader(product)
            if (all(str(header.get(key, '')).strip() in names for key, names in calibrations.items())
                    and arc_search.product_is_settled(header)):
                logger.info(f"{os.path.basename(product)} is on disk and current: {os.path.basename(raw)} is not reduced again")
                continue
        todo.append(raw)
    return todo


def add_cards(file, cards):
    """Write (key, value, comment) cards into the primary header of a frame."""
    from astropy.io import fits
    with fits.open(file, mode='update') as hdul:
        for key, value, comment in cards:
            hdul[0].header[key] = (value, comment)


def main(
    night=None,
    modes=None,
    arm=None,
    loc=None,
    base_dir=None,
    input_dir=None,
    output_dir=None,
    plot=False,
    clean=False,
    cal_rvst=False,
    propid=None,
    tilt_source='arc',
    arc_nights=ARC_NIGHTS,
    named_arc=None,
    ):
    
    """
    Main entry point for HRSReduce scripts,
    default values can be changed as required if reduce is used as a script
    Finds input directories, and loops over observation night and instrument modes

    Parameters
    ----------
    night : str
        the observation night to reduce, as named in the folder structure.
    modes : str, list[str]
        the instrument modes to use, if None will use all known modes for the current instrument. See instruments for possible options
    arm : str
        the spectrograph arm to reduce.
    loc : str
        the location of the data to reduce.
    base_dir : str, optional
        base data directory that HRSReduce should work in, is prefixed on input_dir and output_dir.
    input_dir : str, optional
        input directory containing raw files. If relative will use base_dir as root.
    output_dir : str, optional
        output directory for intermediary and final results. If relative will use base_dir as root.
    plot : boolean 
        option for plotting or not. Default = False
    clean : boolean
        option for deleting intermediate files. Default = False
    cal_rvst : boolean
        reduce just the RV standard star for the other given inputs.
    propid : str
        reduce just the PROPID data for the other given inputs.
    tilt_source : str
        frame the slit tilt is measured on: 'arc' (default), the night's first ThAr arc; 'lfc', a comb frame of the
        night where one covers the orders of at least one fibre, otherwise the arc.
    arc_nights : int
        nights searched for an arc either side of `night` when it has no arc that passes the checks.
    named_arc : str
        raw frame (e.g. 'H201409100012') to use as the arc, from any night and whatever the checks say.
    """

    # Log the package version at the start of execution.
    logger.info(f"\n\n Version {__version__}\n\n")

    # If a single night string is supplied, derive year / mmdd / full date tokens.
    if isinstance(night, str):
        year = night[0:4]
        mmdd = night[4:8]
        yyyymmdd = year + mmdd
    else:
        logger.error("Night not a string.")

        
    # Map spectrograph arm code to colour name used in directory structure.
    if arm == 'H':
        arm_colour = 'Blu'
    elif arm == 'R':
        arm_colour = 'Red'
    else:
        logger.error("Arm not supported.")
        raise ValueError("Unsupported arm")
        
    # FITS extension name expected after rectification.
    header_ext = 'RECT'

    # Build standard SALT-style input/output paths from location choice.
    if loc == 'work':
        base_dir = "/home/sa/" + str(yyyymmdd) + "/hrs"
        input_dir = "/home/sa/" + str(yyyymmdd) + "/hrs/raw/"
        output_dir = "/home/sa/" + str(yyyymmdd) + "/hrs/product"
    elif loc == 'archive':
        base_dir = "/salt/data/" + str(year) + "/" + str(mmdd) + "/hrs"
        input_dir = "/salt/data/" + str(year) + "/" + str(mmdd) + "/hrs/raw/"
        output_dir = "/salt/data/" + str(year) + "/" + str(mmdd) + "/hrs/reduced/"
    else:
        logging.error("Location unknown. Exiting.")
        return 2
        
    # Local override for desktop testing / development.
    # This currently replaces the loc-based path definitions above.
    base_dir = "/Users/daniel/Desktop/SALT_HRS_DATA/"
    input_dir = arm_colour + "/" + year + "/" + mmdd + "/raw/"
    output_dir = arm_colour + "/" + year + "/" + mmdd + "/reduced/"
    
#    base_dir = "/Volumes/SALT_DATA/"
    
    # Placeholder return container.
    output = []

    # Normalise scalar inputs into lists for looping.
    if np.isscalar(modes):
        modes = [modes]

    if np.isscalar(arm):
        arm = [arm]

    # Convert input path to absolute path under base_dir.
    input_dir = join(base_dir, input_dir)

    # Test whether the input directory exists before continuing.
    exists = os.path.isdir(input_dir)
    if not exists:
        logger.error(f"Input directory {input_dir} does not exist. Exiting")
        return 2

    # Convert output path to absolute path under base_dir.
    output_dir = join(base_dir, output_dir)

    # Create main output directory if it does not already exist.
    try:
        os.mkdir(output_dir)
    except Exception:
        pass

    # Main reduction loop over observing modes.
    for m in modes:
    
        # Start a log file for this arm/mode/night combination.
        log_file = join(base_dir.format(mode=modes), "logs/%s_%s_%s.log" % (arm_colour, m, yyyymmdd))
        util.start_logging(log_file)
        
        #This decides if we are using the older flats and Super Flats or the new flats.
        date_obj = datetime.strptime(yyyymmdd, "%Y%m%d")
        ref_date = datetime.strptime("20260618", "%Y%m%d")
        
        if date_obj < ref_date:
            new_way=False
        else:
            new_way = True
        
        # Find input files and sort them by type.
        files = {}
        nights = {}
        types = ['sci', 'arc', 'lfc', 'flat', 'bias', 'drift']
        # 'drift': the HS 'ThAr->Fibre P' arcs, the zero point of the drift from the simultaneous ThAr (empty in the other modes)
        files['bias'], files['flat'], files['arc'], files['lfc'], files['sci'], files['drift'] = SortFiles(input_dir, logger, arm, mode=m, CAL_RVST=cal_rvst,propid=propid,new_flat=new_way,with_drift=True)

        # Saturated flats and flats without light are not used. If none of the night's flats are left, the nearest night with
        # usable flats is used (below), as for a night without flats.
        files['flat'] = usable_flats(files['flat'], logger)

        # Record the nominal night associated with each file type.
        # These may be updated later if fallback calibration files are used.
        nights['bias'] = yyyymmdd
        nights['flat'] = yyyymmdd
        nights['lfc'] = yyyymmdd
        nights['sci'] = yyyymmdd
        
        # If no bias frames exist for this night, search nearby nights.
        if not files['bias']:
            logger.warning(
                f"No BIAS files found for instrument: night: {yyyymmdd} in folder: {input_dir} \n    Looking elsewhere...\n"
            )
            # Now search to find a night with the files.
            files['bias'], nights['bias'] = FindNearestFiles('Bias', yyyymmdd, m, base_dir, arm_colour, logger)
            if not files['bias']:
                logger.error(f"No BIAS files within a year of {yyyymmdd}: {arm_colour} {m} is not reduced")
                continue
            # Create the corresponding output directory if needed.
            output_dir_bias = arm_colour + "/" + nights['bias'][0:4] + "/" + nights['bias'][4:8] + "/reduced/"
            try:
                os.mkdir(str(base_dir + output_dir_bias))
            except Exception:
                pass

            
        # If no flats exist for this night, search nearby nights.
        if not files['flat']:
            logger.warning(
                f"No FLAT files found for instrument: night: {yyyymmdd} in folder: {input_dir} \n    Looking elsewhere...\n"
            )
            
            # Now search to find a night with the files.
            files['flat'], nights['flat'] = FindNearestFiles('Flat', yyyymmdd, m, base_dir, arm_colour, logger,new_flat=new_way)
            if not files['flat']:
                logger.error(f"No usable FLAT files within a year of {yyyymmdd}: {arm_colour} {m} is not reduced")
                continue

            # Create the corresponding output directory if needed.
            output_dir_flat = arm_colour + "/" + nights['flat'][0:4] + "/" + nights['flat'][4:8] + "/reduced/"
            try:
                os.mkdir(str(base_dir + output_dir_flat))
            except Exception:
                pass
       
        # The arcs this run may use: those of the night, then of other nights (see arc_check). They are checked further
        # down, once there is an order trace to extract them with.
        try:
            arc_search = ArcSearch(yyyymmdd, arm[0], m, base_dir, arm_colour, logger, files.pop('arc'), files.pop('drift'),
                                   limit=arc_nights, named=named_arc)
        except (FileNotFoundError, ValueError) as e:
            logger.error(f"{e}: {arm_colour} {m} of {yyyymmdd} is not reduced")
            continue

        # Science files are mandatory for reduction output, but pipeline does not abort here.
        if not files['sci']:
            logger.warning(
                f"No SCI files found for instrument: night: {yyyymmdd} in folder: {input_dir} \n"
            )
            pass
            #return output
            
        # LFC handling is currently disabled / incomplete.
        if not files['lfc']:
            logger.warning(
                f"No LFC files found for instrument: night: {yyyymmdd} in folder: {input_dir} SKIPPING STEP FOR NOW\n"
            )
            pass  # TODO: Fix this when the LFC is on board
            
        '''
        Run through the reduction steps in the following order
            --  Apply level 0 corrections to remove overscan region, flip the red frames and corrects for gain
            --  Calculate the master bias, or read it for the night if already created. This also calculates the read noise
            --  Calculate the master flat, or read it for the night/mode if already created.
            --  Define the orders, or read them from file
            --  Remove the scattered light from the master flat (trace-masked model)
            --  Calculate the slit curvature, or read from file
            --  Calculate background scatter
            --  Normalise the Flat
            --  Calculate the slit illumination function, or read from file
            --  Extract the science frame
            --  Calculate the wavelength solution
            --  Blaze correction
            --  Merge orders
        '''
        
        # Science frames whose product is on disk, current and made with the calibrations of this run are left out
        # (see science_frames_to_reduce): the same master bias and master flat, and the arc this run would take.
        files['sci'] = science_frames_to_reduce(
            files['sci'], output_dir, arm[0], yyyymmdd,
            {'MSTRBIAS': {master_name('bias', arm[0], nights['bias'])},
             'MSTRFLAT': {master_name('flat', arm[0], nights['flat'], m)}}, arc_search)

        # Bias and flat frames whose master is on disk and current are left out (see frames_for_master).
        files['bias'] = frames_for_master('bias', files['bias'], base_dir, arm_colour, arm[0], nights['bias'])
        files['flat'] = frames_for_master('flat', files['flat'], base_dir, arm_colour, arm[0], nights['flat'], m)

        # Apply detector-level corrections (e.g. overscan, gain, orientation).
        files = L0Corrections(files, nights, yyyymmdd, input_dir, output_dir, base_dir, arm).run()

        # Calculate the master bias frame. It belongs to the night its bias frames come from: named for that night and
        # kept in its reduced folder, also when they were borrowed for this night.
        bias_dir = base_dir + arm_colour + "/" + nights['bias'][0:4] + "/" + nights['bias'][4:8]
        master_bias = MasterBias(files['bias'], bias_dir + "/raw/", bias_dir + "/reduced/", arm_colour, nights['bias'], plot).create_masterbias()
        if master_bias is None:
            logger.error(f"No master bias for {yyyymmdd}: {arm_colour} {m} is not reduced")
            continue
        
        # Remove intermediate bias frames after master bias creation.
        for redundant in files['bias']:
            try:
                os.remove(redundant)
            except:
                pass
        
        # The master bias for the frames of a night. Frames of the night the bias frames come from, and of the science night
        # when its bias frames were borrowed (it has none of its own), take the master bias just made; frames of any
        # other night take that night's own.
        other_biases = {}
        def master_bias_of(n):
            if n in (nights['bias'], yyyymmdd):
                return master_bias
            if n not in other_biases:
                input_dir_tmp, output_dir_tmp = arc_search.raw_dir(n), arc_search.reduced_dir(n)
                frames = {'bias': SortFiles(input_dir_tmp, logger, arm, mode=m)[0]}
                frames['bias'] = frames_for_master('bias', frames['bias'], base_dir, arm_colour, arm[0], n)
                frames = L0Corrections(frames, {'bias': n}, n, input_dir_tmp, output_dir_tmp, base_dir, arm).run()
                other_biases[n] = MasterBias(frames['bias'], input_dir_tmp, output_dir_tmp, arm_colour, n, plot).create_masterbias()
                if other_biases[n] is None:
                    logger.warning(f"No master bias for {n}; its frames use the master bias of {nights['bias']}")
                    other_biases[n] = master_bias
                for redundant in frames['bias']:
                    try:
                        os.remove(redundant)
                    except OSError:
                        pass
            return other_biases[n]

        # Subtract the bias from all non-bias frame types. The frames are written to the reduced folder of their own night.
        files_out = {}
        for type in ['sci', 'lfc', 'flat']:
            # nothing to do without frames: flats whose master is already on disk, no comb or science frames
            files_out[type] = (SubtractBias(master_bias_of(nights[type]), {type: files[type]}, base_dir, arm_colour, nights[type], type).subtract()
                               if files[type] else [])

        # Replace original files dictionary with bias-subtracted outputs.
        del files
        files = files_out

        # The arcs of a night (and the HS one-fibre arcs) corrected and bias-subtracted. An HS night before August 2019 has
        # no both-fibre ('Reference Fibre') arc, only a 'ThAr->Fibre P' and a 'ThAr->Fibre O' arc: its arc is their sum.
        arc_frames = []             # every arc frame made here, for the clean-up
        def prepare_arcs(cand):
            n = cand.night
            os.makedirs(arc_search.reduced_dir(n), exist_ok=True)
            got = L0Corrections({'arc': list(cand.arcs), 'drift': list(cand.drift)}, {'arc': n, 'drift': n}, n,
                                arc_search.raw_dir(n), arc_search.reduced_dir(n), base_dir, arm).run()
            for kind in ('arc', 'drift'):
                if got[kind]:
                    got[kind] = SubtractBias(master_bias_of(n), {kind: got[kind]}, base_dir, arm_colour, n, kind).subtract()
            if cand.pair:
                try:
                    p_arc, o_arc, gap = one_fibre_pair(got['drift'])
                    got['arc'] = [summed_arc(p_arc, o_arc)]
                    log = logger.warning if gap > MAX_ARC_PAIR_GAP_MIN else logger.info
                    log(f"No both-fibre arc on {n}: the wavelength arc is the sum of {os.path.basename(p_arc)} and "
                        f"{os.path.basename(o_arc)}, taken {gap:.1f} min apart ({os.path.basename(got['arc'][0])})")
                except Exception as e:
                    logger.error(f"No both-fibre arc on {n} and the two one-fibre arcs could not be added ({e.__class__.__name__}: {e})")
            arc_frames.extend(got['arc'] + got['drift'])
            return got['arc'], got['drift']

        # Delete the remaining intermediate files (option clean).
        def remove_frames():
            for file in files['sci'] + files['lfc'] + files['flat'] + arc_frames:
                try:
                    os.remove(file)
                except OSError:
                    pass
        
        # Calculate the master flat frame.
        master_flat = MasterFlat(files['flat'], nights, input_dir, output_dir, base_dir, arm_colour, yyyymmdd, m, plot).create_masterflat()
      
        # Remove intermediate flat files after master flat creation.
        for ff in files['flat']:
            try:
                os.remove(ff)
            except:
                pass

        if master_flat is None:
            logger.error(f"No master flat for {nights['flat']}: {arm_colour} {m} is not reduced")
            continue

        # Run cosmic ray masking on current files.
        _ = CosmicRayMasking(files, arm)
        
        # Trace the echelle orders on the night's own master flat, against the stored reference of the arm and mode
        # (hrsreduce/order_trace/references; no Super Flat). OrderTrace falls back to the cluster tracer when it cannot.
        try:
            order_file = OrderTrace(master_flat, nights, base_dir, arm_colour, m, plot).order_trace()
        except Exception as e:
            logger.error(f"No order trace for {os.path.basename(master_flat)} ({e.__class__.__name__}: {e}): {arm_colour} {m} is not reduced")   # not type(e): main's loops use "type" as a name
            continue
        
        # Remove the scattered light from the master flat (needs the trace; before the flat is rectified).
        FlatBackground(master_flat, order_file, arm_colour, m).run()
        
        # The Master Wave of an arc on disk, None when it has to be made: there is none, it was made by an older recipe or
        # with another gain, or with a slit tilt from an arc that fails the checks.
        def current_wave(arc_file):
            wave = os.path.dirname(arc_file) + "/" + m + "_Master_Wave_" + arm[0] + os.path.basename(arc_file)[-17:-5] + ".fits"
            if os.path.isfile(wave) and file_is_current(wave, 'wave', gain=frame_gain(arc_file)) and not arc_search.tilt_is_bad(wave):
                return wave
            return None

        # Slit tilt and wavelength solutions from the arcs of one night. Returns the frame the tilt was measured on, the
        # tilt file, the rectified order table and the Master Waves of the arcs that pass the checks; None when the first
        # arc, which gives the tilt, fails them.
        def wavelengths_from(arcs):
            super_arc = arcs[0]
            tilt_file = None

            # Tilt source. By default the night's first arc, in every mode and both arms (in HS the first 'Reference Fibre'
            # ThAr arc, which lights both fibres). With tilt_source='lfc' the night's comb frames are tried first: a comb has
            # several times as many lines and reaches the far red. A comb frame is used only when its lines cover the orders
            # of at least one fibre (SlitCorrection, tilt_lines='LFC'), which at present rules out the blue arm; otherwise the
            # arc is used. Which frames count as comb frames is decided in SortFiles alone.
            tilt_frame = None
            if tilt_source == 'lfc':
                for cand in files['lfc'][:MAX_LFC_TILT_TRIES]:
                    logger.info(f"Trying comb frame as tilt source: {cand}")
                    VarExts(cand, master_bias, master_flat).run()
                    rect_cand = OrderRectification(cand, master_flat, order_file, arm_colour, m, base_dir, super_arc=cand).perform()
                    SlitCorrection(cand, header_ext, rect_cand, arm[0], m, base_dir, yyyymmdd, plot=plot, super_arc=cand, tilt_lines='LFC').correct()
                    if _osp.isfile(_osp.splitext(cand)[0] + '_Curvature.npz'):
                        tilt_frame, order_file_rect = cand, rect_cand
                        logger.info(f"Using comb frame as tilt source: {cand}")
                        break
                    logger.warning(f"No tilt solution from comb frame {cand}")
                if tilt_frame is None:
                    logger.warning(f"No comb frame gives a tilt solution for {arm_colour} {m} {yyyymmdd}; using the first arc")
            elif tilt_source != 'arc':
                logger.warning(f"tilt_source '{tilt_source}' not known; using the first arc")
            if tilt_frame is None:
                tilt_frame = super_arc
                logger.info(f"Using the first arc of the night as tilt source: {super_arc}")
                VarExts(super_arc, master_bias, master_flat).run()
                order_file_rect = OrderRectification(super_arc, master_flat, order_file, arm_colour, m, base_dir, super_arc=super_arc).perform()
                SlitCorrection(super_arc, header_ext, order_file_rect, arm[0], m, base_dir, yyyymmdd, plot=plot, super_arc=super_arc).correct()
            tilt_file = _osp.splitext(tilt_frame)[0] + '_Curvature.npz'
            if _osp.isfile(tilt_file):
                order_file_rect = OrderRectification(tilt_frame, master_flat, order_file, arm_colour, m, base_dir, super_arc=tilt_frame,
                                                     tilt_file=tilt_file, kernel=RECT_KERNEL, overwrite=True).perform()
            else:
                logger.error(f"No tilt solution written for {tilt_frame}; continuing with the two-pass straightening")
                tilt_file = None
            super_lfc = tilt_frame     # name kept for the calls below: the frame the straightening is taken from

            logger.info(f"Processing Master Flat file: {master_flat}")
            # Rectify and tilt-correct the master flat once, since this product
            # is reused later in the pipeline.
            _ = OrderRectification(master_flat, master_flat, order_file, arm_colour, m, base_dir, super_arc=super_lfc, tilt_file=tilt_file, kernel=RECT_KERNEL).perform()
            SlitCorrection(master_flat, 'RECT', order_file_rect, arm[0], m, base_dir, yyyymmdd, plot=False, super_arc=super_lfc).correct()
        
            # Extract the spectrum of the tilt frame. (For arcs the 'optimal' extraction uses STRAIGHT/STRAIGHT, a flat of ones, as the
            # profile, so it is a uniform-weight sum; summing explicitly was tested in 1.3.7 and gave no better solutions.)
            SpectralExtraction(super_lfc, master_flat, super_lfc, order_file_rect, arm_colour, m, base_dir).extraction()
        
            # Pre-process arc frames if a Master_Wave does not already exist.
            for arc_file in arcs:
                logger.info(f"Processing arc file: {arc_file}")
                if current_wave(arc_file) is None:
                    VarExts(arc_file, master_bias, master_flat).run()
                    _ = OrderRectification(arc_file, master_flat, order_file, arm_colour, m, base_dir, super_arc=super_lfc, tilt_file=tilt_file, kernel=RECT_KERNEL).perform()
                    SlitCorrection(arc_file, header_ext, order_file_rect, arm[0], m, base_dir, yyyymmdd, plot=plot, super_arc=super_lfc).correct()
                else:
                    logger.info("Arc file already processed")

            # Create the normalised flat for blaze correction / extraction support.
            FlatNormalisation(master_flat, order_file_rect).normalise()
        
            # Calculate the blaze using the extraction module on the master flat.
            VarExts(master_flat, master_bias, master_flat).run()
            SpectralExtraction(master_flat, master_flat, super_arc, order_file_rect, arm_colour, m, base_dir).extraction()
        
            # Process any LFC frames: variance, rectification, slit correction, extraction.
            for lfc_file in files['lfc']:
                logger.info(f"Processing LFC file: {lfc_file}")
                VarExts(lfc_file, master_bias, master_flat).run()
                _ = OrderRectification(lfc_file, master_flat, order_file, arm_colour, m, base_dir, super_arc=super_lfc, tilt_file=tilt_file, kernel=RECT_KERNEL).perform()
                SlitCorrection(lfc_file, header_ext, order_file_rect, arm[0], m, base_dir, yyyymmdd, plot=plot, super_arc=super_lfc).correct()
                SpectralExtraction(lfc_file, master_flat, super_arc, order_file_rect, arm_colour, m, base_dir).extraction()
 
            # Extract arc frames and compute wavelength solution if needed.
            master_waves = []
            for arc_file in arcs:
                MasterWave = current_wave(arc_file)
                if MasterWave is None:
                    try:
                        SpectralExtraction(arc_file, master_flat, arc_file, order_file_rect, arm_colour, m, base_dir,extraction_method=1).extraction()
                        MasterWave = WavelengthCalibration(arc_file, super_arc, arm, m, base_dir, 'ThAr', plot).execute(remake=True)
                    except Exception as e:
                        arc_search.refuse(arc_file, f"no wavelength solution ({e.__class__.__name__}: {e})")
                else:
                    logger.info("Arc file already processed")
                if MasterWave is not None and arc_search.wave_passes(arc_file, MasterWave):
                    master_waves.append(MasterWave)
                elif arc_file == super_arc:
                    return None

            return super_lfc, tilt_file, order_file_rect, master_waves

        # The arcs of the night, then those of the nights around it, until an arc passes the checks. One that fails before
        # the wavelength fit is never used for the slit tilt; when the arc that gave the tilt fails after the fit, all is
        # made again with the next.
        solution = None
        for cand in arc_search.nights():
            if cand.night != yyyymmdd and not named_arc:
                logger.warning(f"No usable {m} arc on {yyyymmdd} or nearer than {cand.night}; trying {' '.join(cand.names)}")
            arcs, files['drift'] = prepare_arcs(cand)
            arcs = [a for a in arcs if arc_search.frame_passes(a, order_file)]
            while arcs and solution is None:
                solution = wavelengths_from(arcs)
                arcs = arcs[1:]
            if solution is not None:
                break
        if solution is None:
            arc_search.report_none()
            if clean:
                remove_frames()
            continue
        super_lfc, tilt_file, order_file_rect, master_waves = solution

        # HS: the drift of each science frame is measured from the ThAr in its reference fibre against a 'ThAr->Fibre P'
        # arc. Such an arc goes through the same steps as the other arcs (sum extraction) when a science frame needs it:
        # the one nearest in time to the arc of the frame's Master Wave.
        def prepare_drift_arc(drift_file, wave_file):
            VarExts(drift_file, master_bias, master_flat).run()
            _ = OrderRectification(drift_file, master_flat, order_file, arm_colour, m, base_dir, super_arc=super_lfc, tilt_file=tilt_file, kernel=RECT_KERNEL).perform()
            SlitCorrection(drift_file, header_ext, order_file_rect, arm[0], m, base_dir, yyyymmdd, plot=plot, super_arc=super_lfc).correct()
            SpectralExtraction(drift_file, master_flat, wave_file, order_file_rect, arm_colour, m, base_dir, extraction_method=1).extraction()
        drift_references = DriftReferences(files['drift'], arm[0], prepare_drift_arc)

        # Process science frames fully: variance, rectification, slit correction,
        # extraction, and order merging.
        for sci_file in files['sci']:
            logger.info(f"Processing Science file: {sci_file}")
            # the arc nearest in time (W19); ARCDT in the product gives the time between them
            MasterWave = nearest_master_wave(sci_file, master_waves)
            add_cards(sci_file, arc_search.cards(MasterWave))
            # Which fibre holds the target (STARFIB): found on the bias-subtracted frame with the flat and its trace,
            # before anything else is done to it. HS: the other fibre is the reference fibre (ThAr, comb or dark);
            # the other modes: the other fibre is the sky fibre (the order merge follows STARFIB).
            roles = FibreIdentification(sci_file, master_flat, order_file, m).execute()
            VarExts(sci_file, master_bias, master_flat).run()
            _ = OrderRectification(sci_file, master_flat, order_file, arm_colour, m, base_dir, super_arc=super_lfc, tilt_file=tilt_file, kernel=RECT_KERNEL).perform()
            SlitCorrection(sci_file, header_ext, order_file_rect, arm[0], m, base_dir, yyyymmdd, plot=plot, super_arc=super_lfc).correct()
            if m == 'HS':
                # the reference fibre by a plain sum, as in the drift reference arc; then the drift, which goes into the
                # header and, when it is applied (DRIFTFLG OK or POOR FIT), into the extensions WAVE_L_DRIFT and
                # WAVE_U_DRIFT (WAVE_L, WAVE_U stay)
                ref_fibre = roles.other
                SpectralExtraction(sci_file, master_flat, MasterWave, order_file_rect, arm_colour, m, base_dir, sum_fibres=(ref_fibre,)).extraction()
                SimultaneousDrift(sci_file, drift_references.for_wave(MasterWave, ref_fibre), arm[0], fibre=ref_fibre).execute()
            else:
                SpectralExtraction(sci_file, master_flat, MasterWave, order_file_rect, arm_colour, m, base_dir).extraction()
            OrderMerge(sci_file, master_flat, arm, m, plot=False).execute()
        
        # Optional cleanup of remaining intermediate files.
        if clean:
            remove_frames()

    return output
