import numpy as np
import glob
from astropy.io import fits
import logging

IODINE_CELL = 'I2 Cell In Beam'      # I2STAGE of frames taken through the iodine cell of the HS bench

def find_files(input_dir):
    """
    Find all FITS files in the specified directory.

    This helper routine searches the input directory for files with the
    `.fits` extension, sorts them alphabetically, and returns the result as a
    NumPy array.

    Parameters
    ----------
    input_dir : str
        Directory to search for FITS files.

    Returns
    -------
    numpy.ndarray
        Sorted array of full file paths to FITS files found in the directory.
    """
    files = sorted(glob.glob(input_dir + "/*.fits"))
    files = np.array(files)
    return files


def SortFiles(input_dir, logger, arm, mode, CAL_RVST=False,propid=None,new_flat=False,with_drift=False):
    """
    Sort HRS FITS files into calibration and science categories.

    This routine scans all FITS files in the input directory, checks their
    detector dimensions and FITS header metadata, and classifies them into
    lists of bias, flat, arc, LFC, and science exposures appropriate for the
    requested arm and observing mode.

    Files are first filtered by detector size so that only frames matching the
    selected spectrograph arm are considered. They are then separated by
    `OBSTYPE`, `PROPID`, `OBSMODE`, and, where relevant, `I2STAGE`.

    The returned file categories are:

        - bias
        - flat
        - arc
        - lfc
        - sci

    In High-Stability (`HS`) mode, the arc output is replaced by the subset of
    arc-like reference-fibre files appropriate to that mode. The HS one-fibre arcs
    ('ThAr->Fibre P', and 'ThAr->Fibre O' for frames with the star in fibre P;
    CAL_STABLE; ThAr in one fibre only) are kept as a list of their
    own: they are the zero point of the drift measured from the simultaneous ThAr.
    That list is returned as a sixth item when `with_drift` is set, and is empty
    in the other modes.

    HS flats and HS science frames taken through the iodine cell (`I2STAGE`
    'I2 Cell In Beam') are left out: the iodine-cell set-up is not supported.

    Parameters
    ----------
    input_dir : str
        Directory containing FITS files to classify.
    logger : logging.Logger
        Logger used for debug messages when files do not match expected
        categories.
    arm : str or list
        Spectrograph arm identifier. Only the first element/value is used.
    mode : str
        Observing mode, e.g. "HS", "HR", "MR", or "LR".
    CAL_RVST : bool, optional
        If True, only science files with `PROPID == "CAL_RVST"` are retained.
    with_drift : bool, optional
        If True, the HS 'ThAr->Fibre P' arcs are returned as a sixth list.

    Returns
    -------
    tuple
        Five lists of file paths:
            - bias files
            - flat files
            - arc files (or HS reference-fibre arcs in HS mode)
            - LFC files
            - science files
        and, with `with_drift`, a sixth:
            - HS 'ThAr->Fibre P' arcs (drift reference arcs)
    """
    
    files = find_files(input_dir)
    bias_files = []
    flat_files = []
    arc_files = []
    lfc_files = []
    sci_files = []
    hs_arc_files = []
    hs_drift_files = []

    if arm[0] == "H":
        ax1 = 2074
        ax2 = 4102
    if arm[0] == "R":
        ax1 = 4122
        ax2 = 4112
    
    if mode == "HS":
        modefull = 'HIGH STABILITY'
    if mode == "HR":
        modefull = 'HIGH RESOLUTION'
    if mode == "MR":
        modefull = 'MEDIUM RESOLUTION'
    if mode == "LR":
        modefull = 'LOW RESOLUTION'
        
    if new_flat == True:
        flat_propid='CAL_FLAT'
        lampid = 'QTH2'
    else:
        flat_propid = 'CAL_FLAT'
        lampid = 'QTH1 - QTH2'
        
    flat_map = {
        ("H", "HS", False): 40.0,
        ("H", "HS", True): 180.0, #This value will need updating when the HS cals are investigated

        ("H", "HR", False): 30.0,
        ("H", "HR", True): 90.0,

        ("H", "MR", False): 20.0,
        ("H", "MR", True): 45.0,
 
        ("H", "LR", False): 10.0,
        ("H", "LR", True): 120.0,

        ("R", "HS", False): 40.0,
        ("R", "HS", True): 90.0,#This value will need updating when the HS cals are investigated

        ("R", "HR", False): 30.0,
        ("R", "HR", True): 40.0,

        ("R", "MR", False): 20.0,
        ("R", "MR", True): 25.0,
 
        ("R", "LR", False): 10.0,
        ("R", "LR", True): 10.0,
    }
    
    flat_exptime = flat_map[(arm[0],mode,new_flat)]
    flat_groups = {}            # EXPTIME -> flats that match in every other respect
    n_iodine = {'flats': 0, 'science frames': 0}      # HS frames taken through the iodine cell (left out)

    for file in files:
        with fits.open(file) as hdul:
            hdr = hdul[0].header
            if hdr["PROPID"].strip().upper() == "JUNK": continue
            if hdr["NAXIS1"] == ax1 and hdr["NAXIS2"] == ax2:
                try:
                    if np.logical_and((hdr["OBSTYPE"] == "Bias" or hdr["CCDTYPE"] == "Bias") ,(hdr["PROPID"] == "CAL_BIAS" or hdr["PROPID"] == "ENG_HRS")):
                        bias_files.append(file)
                        continue
                except KeyError:
                    continue
                    
                if hdr["OBSMODE"] == modefull:
                    if np.logical_and(hdr["OBSTYPE"] == "Flat field",hdr["PROPID"] == flat_propid):
                        if mode == "HS" and str(hdr.get("I2STAGE", "")).strip() == IODINE_CELL:
                            n_iodine['flats'] += 1
                        elif hdr["LAMPID"] == lampid:
                            flat_groups.setdefault(float(hdr["EXPTIME"]), []).append(file)
                    elif np.logical_and(hdr["OBSTYPE"] == "Arc",(hdr["PROPID"] == "CAL_ARC" or hdr["PROPID"] == "CAL_STABLE")):
                        if hdr["LAMPID"] == "Th Ar":
                            arc_files.append(file)
                    elif hdr["OBSTYPE"] == "Science":
                        if mode == "HS" and str(hdr.get("I2STAGE", "")).strip() == IODINE_CELL:
                            n_iodine['science frames'] += 1
                        elif CAL_RVST:
                            if hdr["PROPID"] == "CAL_RVST":
                                sci_files.append(file)
                        elif propid is not None:
                            if hdr["PROPID"] == propid:
                                sci_files.append(file)
                        else:
                            sci_files.append(file)
                    elif hdr["OBSTYPE"] == "Arc" and hdr["I2STAGE"] == "ThAr->Fibre O" :
                        lfc_files.append(file)
                    else:
                        logger.debug("File %s does not match an expected value in %s, %s, %s or %s", file,"Flat field","Arc","Science","Comb")
                if mode == 'HS':
                    if np.logical_and(hdr["OBSTYPE"] == "Arc", (hdr["PROPID"] == "CAL_STABLE" or hdr["PROPID"] == "CAL_STABLE")):
                        if hdr["I2STAGE"] == "Reference Fibre":
                            hs_arc_files.append(file)
                        elif hdr["I2STAGE"] in ("ThAr->Fibre P", "ThAr->Fibre O") and hdr["OBSMODE"] == modefull:
                            hs_drift_files.append(file)     # one-fibre arcs: 'ThAr->Fibre O' when the star is in P

    if any(n_iodine.values()):
        logger.info("Left out in %s: %s taken through the iodine cell (not supported)", input_dir,
                    " and ".join("%d HS %s" % (n, kind) for kind, n in n_iodine.items() if n))

    # Flats: those of the standard exposure time when the night has them (as before). Archive nights often used
    # another one (2015-2016 all modes, HS to 2020): then the exposure time with the most frames, ties going to
    # the one nearest the standard.
    if flat_exptime in flat_groups:
        flat_files = flat_groups[flat_exptime]
    elif flat_groups:
        et = max(flat_groups, key=lambda e: (len(flat_groups[e]), -abs(np.log(e / flat_exptime))))
        flat_files = flat_groups[et]
        logger.warning("No %s flats of the standard %g s in %s; using %d of %g s (also there: %s)", mode, flat_exptime,
                       input_dir, len(flat_files), et,
                       ", ".join("%d x %g s" % (len(v), e) for e, v in sorted(flat_groups.items()) if e != et) or "none")

    if mode == "HS":
        sorted_files = bias_files,flat_files,hs_arc_files,lfc_files,sci_files
    else:
        sorted_files = bias_files,flat_files,arc_files,lfc_files,sci_files
    return sorted_files + (hs_drift_files,) if with_drift else sorted_files
