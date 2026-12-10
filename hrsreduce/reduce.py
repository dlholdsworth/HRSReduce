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
import glob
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


def science_frames_to_reduce(raw_files, reduced_dir, sarm, night, calibrations):
    """The science frames of `raw_files` that still have to be reduced. A frame is left out when its product
    (<frame>_product.fits in `reduced_dir`) is on disk, current (recipe and gain) and made with the calibrations of
    this run: `calibrations` gives, for the header keys MSTRBIAS, MSTRFLAT and MSTRWAVE, the file names this run
    would use. Every other frame is reduced: no product, an older recipe, another gain or other calibrations."""
    from astropy.io import fits
    todo = []
    for raw in raw_files:
        product = reduced_dir + os.path.splitext(os.path.basename(raw))[0] + "_product.fits"
        if product_is_current(product, 'sci', [raw], sarm, night):
            header = fits.getheader(product)
            if all(str(header.get(key, '')).strip() in names for key, names in calibrations.items()):
                logger.info(f"{os.path.basename(product)} is on disk and current: {os.path.basename(raw)} is not reduced again")
                continue
        todo.append(raw)
    return todo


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
        nights['arc'] = yyyymmdd
        nights['lfc'] = yyyymmdd
        nights['sci'] = yyyymmdd
        nights['drift'] = yyyymmdd
        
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
       
        # HS nights before August 2019 have no both-fibre ('Reference Fibre') arc, only a 'ThAr->Fibre P' and a
        # 'ThAr->Fibre O' arc (both in the 'drift' list). Their wavelength arc is the sum of those two, made further down
        # once they are bias-subtracted; no arc of another night is looked for.
        sum_arcs = m == 'HS' and not files['arc'] and one_fibre_pair(files['drift']) is not None

        # If no arcs exist for this night, search nearby nights.
        if not files['arc'] and not sum_arcs:
            logger.warning(
                f"No ARC files found for instrument: night: {yyyymmdd} in folder: {input_dir} \n    Looking elsewhere...\n"
            )
            # Now search to find a night with the files.
            files['arc'], nights['arc'] = FindNearestFiles('Arc', yyyymmdd, m, base_dir, arm_colour, logger)
            if not files['arc']:
                logger.error(f"No ARC files within a year of {yyyymmdd}: {arm_colour} {m} is not reduced")
                continue

            # Create the corresponding output directory if needed.
            output_dir_arc = arm_colour + "/" + nights['arc'][0:4] + "/" + nights['arc'][4:8] + "/reduced/"
            try:
                os.mkdir(str(base_dir + output_dir_arc))
            except Exception:
                pass

            # The drift reference goes with the arc of the wavelength solution: the 'ThAr->Fibre P' arcs of that night.
            nights['drift'] = nights['arc']
            if m == 'HS':
                files['drift'] = SortFiles(join(base_dir, arm_colour + "/" + nights['arc'][0:4] + "/" + nights['arc'][4:8] + "/raw/"),
                                           logger, arm, mode=m, with_drift=True)[5]
            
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
        # (see science_frames_to_reduce): the same master bias and master flat, and the Master Wave of one of this
        # run's arcs.
        files['sci'] = science_frames_to_reduce(
            files['sci'], output_dir, arm[0], yyyymmdd,
            {'MSTRBIAS': {master_name('bias', arm[0], nights['bias'])},
             'MSTRFLAT': {master_name('flat', arm[0], nights['flat'], m)},
             'MSTRWAVE': {m + "_Master_Wave_" + arm[0] + os.path.basename(a)[-17:-5] + ".fits" for a in files['arc']}})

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
        
        # Subtract the bias from all non-bias frame types.
        # This loop ensures the correct night's bias is used for each frame type
        # when calibrations come from different nights.
        files_out = {}
        for type in ['sci', 'arc', 'lfc', 'flat', 'drift']:
            files_type = {}
            files_tmp = {}
            files_tmp2 = {}
            tmp_nights = {}
            files_type[str(type)] = files[type]
            tmp_nights['bias'] = nights[type]
            if not files[type]:
                # nothing of this type to subtract a bias from: no one-fibre arcs (always so outside HS), an HS night
                # whose arc is made below, flats whose master is already on disk, no comb or science frames
                files_out[type] = []
                continue

            # Use the already-constructed master bias if the nights match. The frames are written to the reduced folder of
            # their own night, which is not the science night when the bias and this type both come from another night.
            # Frames of this night when its bias frames were borrowed: this night has none, so master_bias is already
            # the master bias from the nearest night.
            if nights[type] == nights['bias'] or nights[type] == yyyymmdd:
                files_out[type] = SubtractBias(master_bias, files_type, base_dir, arm_colour, nights[type], type).subtract()
            else:
                # Otherwise create a new master bias for the relevant night.
                input_dir_tmp = str(base_dir + arm_colour + "/" + nights[type][0:4] + "/" + nights[type][4:8] + "/raw/")
                output_dir_tmp = str(base_dir + arm_colour + "/" + nights[type][0:4] + "/" + nights[type][4:8] + "/reduced/")
                
                files_tmp['bias'], _, _, _, _ = SortFiles(input_dir_tmp, logger, arm, mode=m)
                files_tmp['bias'] = frames_for_master('bias', files_tmp['bias'], base_dir, arm_colour, arm[0], nights[type])
                files_tmp2 = L0Corrections(files_tmp, tmp_nights, nights[type], input_dir_tmp, output_dir_tmp, base_dir, arm).run()
                
                master_bias_tmp = MasterBias(files_tmp2['bias'], input_dir_tmp, output_dir_tmp, arm_colour, nights[type], plot).create_masterbias()
                if master_bias_tmp is None:
                    logger.warning(f"No master bias for {nights[type]}; the {type} frames use the master bias of {nights['bias']}")
                    master_bias_tmp = master_bias
                files_out[type] = SubtractBias(master_bias_tmp, files_type, base_dir, arm_colour, nights[type], type).subtract()

                # Remove intermediate temporary bias frames.
                for redundant in files_tmp2['bias']:
                    try:
                        os.remove(redundant)
                    except:
                        pass
                    
        # Replace original files dictionary with bias-subtracted outputs.
        del files
        files = files_out

        if sum_arcs:
            try:
                p_arc, o_arc, gap = one_fibre_pair(files['drift'])
                files['arc'] = [summed_arc(p_arc, o_arc)]
            except Exception as e:
                logger.error(f"No both-fibre arc on {yyyymmdd} and the two one-fibre arcs could not be added "
                             f"({e.__class__.__name__}: {e}): {arm_colour} {m} is not reduced")
                continue
            log = logger.warning if gap > MAX_ARC_PAIR_GAP_MIN else logger.info
            log(f"No both-fibre arc on {yyyymmdd}: the wavelength arc is the sum of {os.path.basename(p_arc)} and "
                f"{os.path.basename(o_arc)}, taken {gap:.1f} min apart ({os.path.basename(files['arc'][0])})")
        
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
        
        super_arc = files['arc'][0]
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
        for arc_file in files['arc']:
            logger.info(f"Processing arc file: {arc_file}")
            cal_type = 'ThAr'

            # Test whether Master_Wave already exists for this arc.
            path = os.path.dirname(arc_file)
            obs_date = (os.path.basename(arc_file)[-17:-5])
            dst = (path + "/" + str(m) + "_Master_Wave_" + str(arm[0]) + str(obs_date) + ".fits")
            master_wave = [w for w in glob.glob(dst) if file_is_current(w, 'wave', gain=frame_gain(arc_file))]   # an older one, or one made with another gain, is made again

            if len(master_wave) == 0:
                VarExts(arc_file, master_bias, master_flat).run()
                _ = OrderRectification(arc_file, master_flat, order_file, arm_colour, m, base_dir, super_arc=super_lfc, tilt_file=tilt_file, kernel=RECT_KERNEL).perform()
                SlitCorrection(arc_file, header_ext, order_file_rect, arm[0], m, base_dir, yyyymmdd, plot=plot, super_arc=super_lfc).correct()
            else:
                logger.info("Arc file already processed")

        # Create the normalised flat for blaze correction / extraction support.
        FlatNormalisation(master_flat, order_file_rect).normalise()
        
        # Calculate the blaze using the extraction module on the master flat.
        VarExts(master_flat, master_bias, master_flat).run()
        SpectralExtraction(master_flat, master_flat, files['arc'][0], order_file_rect, arm_colour, m, base_dir).extraction()
        
        # Process any LFC frames: variance, rectification, slit correction, extraction.
        for lfc_file in files['lfc']:
            logger.info(f"Processing LFC file: {lfc_file}")
            VarExts(lfc_file, master_bias, master_flat).run()
            _ = OrderRectification(lfc_file, master_flat, order_file, arm_colour, m, base_dir, super_arc=super_lfc, tilt_file=tilt_file, kernel=RECT_KERNEL).perform()
            SlitCorrection(lfc_file, header_ext, order_file_rect, arm[0], m, base_dir, yyyymmdd, plot=plot, super_arc=super_lfc).correct()
            SpectralExtraction(lfc_file, master_flat, files['arc'][0], order_file_rect, arm_colour, m, base_dir).extraction()
 
        # Extract arc frames and compute wavelength solution if needed.
        master_waves = []
        for arc_file in files['arc']:
            # Test whether Master_Wave already exists for this arc.
            path = os.path.dirname(arc_file)
            obs_date = (os.path.basename(arc_file)[-17:-5])
            dst = (path + "/" + str(m) + "_Master_Wave_" + str(arm[0]) + str(obs_date) + ".fits")
            master_wave = [w for w in glob.glob(dst) if file_is_current(w, 'wave', gain=frame_gain(arc_file))]   # an older one, or one made with another gain, is made again

            if len(master_wave) == 0:
                SpectralExtraction(arc_file, master_flat, arc_file, order_file_rect, arm_colour, m, base_dir,extraction_method=1).extraction()
                MasterWave = WavelengthCalibration(arc_file, super_arc, arm, m, base_dir, cal_type, plot).execute()
            else:
                MasterWave = master_wave[0]
                logger.info("Arc file already processed")
            master_waves.append(MasterWave)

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
            # Which fibre holds the target (STARFIB): found on the bias-subtracted frame with the flat and its trace,
            # before anything else is done to it. HS: the other fibre is the reference fibre (ThAr, comb or dark);
            # the other modes: the other fibre is the sky fibre (the order merge follows STARFIB).
            roles = FibreIdentification(sci_file, master_flat, order_file, m).execute()
            VarExts(sci_file, master_bias, master_flat).run()
            _ = OrderRectification(sci_file, master_flat, order_file, arm_colour, m, base_dir, super_arc=super_lfc, tilt_file=tilt_file, kernel=RECT_KERNEL).perform()
            SlitCorrection(sci_file, header_ext, order_file_rect, arm[0], m, base_dir, yyyymmdd, plot=plot, super_arc=super_lfc).correct()
            # the arc nearest in time (W19); ARCDT in the product gives the time between them
            MasterWave = nearest_master_wave(sci_file, master_waves) or MasterWave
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
            for type in ['sci', 'arc', 'lfc', 'flat', 'drift']:
                for file in files[type]:
                    try:
                        os.remove(file)
                    except:
                        pass

    return output
