
import numpy as np
import pandas as pd
from astropy import constants as cst, units as u
from astropy.io import fits
import datetime
import os
import shutil
import glob

import matplotlib.pyplot as plt

import logging

from hrsreduce.wave_cal.alg import WaveCalAlg
from hrsreduce.utils.provenance import stamp, file_is_current, frame_gain

logger = logging.getLogger(__name__)

class WavelengthCalibration():
    """
    Manage wavelength calibration for a single extracted arc frame.

    This class acts as the high-level controller for generating wavelength
    solutions from HRS calibration exposures. It determines which calibration
    strategy to use based on the observing mode and calibration type, loads
    the required reference data, runs the wavelength solution, and saves the
    resulting calibrated wavelength arrays back into the FITS file.

    Parameters
    ----------
    arc_file : str
        Path to the extracted arc FITS file to be calibrated.
    super_arc : str
        Path to the super-arc FITS file used for non-HS calibration modes.
    sarm : str
        Spectrograph arm identifier. Only the first character is used
        internally, typically 'H' or 'R'.
    mode : str
        Instrument mode, e.g. 'HS', 'HR', 'MR', or 'LR'.
    base_dir : str
        Base working directory for the reduction.
    cal_type : str
        Calibration source type, typically 'LFC' or 'ThAr'.
    plot : bool, optional
        If True, generate diagnostic plots during wavelength calibration.

    Attributes
    ----------
    file : str
        Path to the arc file being calibrated.
    super : str
        Path to the super-arc file.
    arm : str
        Single-character arm identifier.
    mode : str
        Instrument mode.
    base_dir : str
        Reduction base directory.
    cal_type : str
        Calibration source type.
    nord : int
        Number of orders in the extracted spectrum, read from the FITS header.
    alg : WaveCalAlg
        Algorithm object used to perform the wavelength calibration.
    linelist_path_U : str
        Path to the line list for Fibre_U.
    linelist_path_L : str
        Path to the line list for Fibre_L.
    rough_wls : ndarray or None
        Placeholder for rough wavelength solutions, if used.
    plot : bool
        Diagnostic plotting toggle.
    save_diagnostics : str
        Directory where diagnostic outputs should be written.
    save_wl_pixel_toggle : bool
        Toggle controlling whether wavelength-pixel products are saved.
    """
    def __init__(self, arc_file,super_arc,sarm,mode,base_dir,cal_type,plot=False):
    
        """
        Initialise the wavelength calibration object.

        This sets up file paths, logging, calibration configuration, and
        mode-dependent reference line lists. It also reads the number of
        spectral orders from the extracted arc FITS file and constructs the
        lower-level wavelength calibration algorithm object.

        Parameters
        ----------
        arc_file : str
            Path to the extracted arc FITS file.
        super_arc : str
            Path to the super-arc FITS file.
        sarm : str
            Spectrograph arm identifier.
        mode : str
            Instrument mode.
        base_dir : str
            Base reduction directory.
        cal_type : str
            Calibration type, e.g. 'LFC' or 'ThAr'.
        plot : bool, optional
            If True, enable diagnostic plotting.
        """
        
        self.file = arc_file
        self.super = super_arc
        self.arm = sarm[0]
        self.mode = mode
        self.base_dir = base_dir
        self.logger = logger
        save_diagnostics = os.path.dirname(self.file)
        self.output_dir = save_diagnostics
        # start a logger
        self.logger.info('Started WavelengthCalibration')
        self.cal_type = cal_type
        
        with fits.open(self.file) as hdul:
            self.nord = hdul['Fibre_U'].header['NORDS']
        
        self.alg = WaveCalAlg(self.cal_type,self.logger,save_diagnostics = save_diagnostics)
        if self.mode == 'HS' and self.arm == 'H':
            self.linelist_path_U = "./hrsreduce/wave_cal/HS_H_linelist_U_2027.npy"
            self.linelist_path_L = "./hrsreduce/wave_cal/HS_H_linelist_L_2027.npy"
        if self.mode == 'HS' and self.arm == 'R':
            self.linelist_path_U = "./hrsreduce/wave_cal/HS_R_linelist_U_2027.npy"
            self.linelist_path_L = "./hrsreduce/wave_cal/HS_R_linelist_L_2027.npy"
        if self.mode == 'HR' and self.arm == 'H':
            self.linelist_path_U = "./hrsreduce/wave_cal/HR_H_linelist_U_2027.npy"
            self.linelist_path_L = "./hrsreduce/wave_cal/HR_H_linelist_L_2027.npy"
        if self.mode == 'HR' and self.arm == 'R':
            self.linelist_path_U = "./hrsreduce/wave_cal/HR_R_linelist_U_2027.npy"
            self.linelist_path_L = "./hrsreduce/wave_cal/HR_R_linelist_L_2027.npy"
        if self.mode == 'MR' and self.arm == 'H':
            self.linelist_path_U = "./hrsreduce/wave_cal/MR_H_linelist_U_2027.npy"
            self.linelist_path_L = "./hrsreduce/wave_cal/MR_H_linelist_L_2027.npy"
        if self.mode == 'MR' and self.arm == 'R':
            self.linelist_path_U = "./hrsreduce/wave_cal/MR_R_linelist_U_2027.npy"
            self.linelist_path_L = "./hrsreduce/wave_cal/MR_R_linelist_L_2027.npy"
        if self.mode == 'LR' and self.arm == 'H':
            self.linelist_path_U = "./hrsreduce/wave_cal/LR_H_linelist_U_2026.npy"
            self.linelist_path_L = "./hrsreduce/wave_cal/LR_H_linelist_L_2026.npy"
        if self.mode == 'LR' and self.arm == 'R':
            self.linelist_path_U = "./hrsreduce/wave_cal/LR_R_linelist_U_2026.npy"
            self.linelist_path_L = "./hrsreduce/wave_cal/LR_R_linelist_L_2026.npy"
            
            
        self.rough_wls = None
        self.plot = plot
        self.save_diagnostics = os.path.dirname(arc_file)
        self.save_wl_pixel_toggle = True
            
    def execute(self, remake=False):
        """
        Run the wavelength calibration workflow.

        This method checks whether a master wavelength file already exists for
        the current night. If not, it performs the calibration using either
        the HS or non-HS pathway, writes the wavelength solution and precision
        arrays into the FITS file, and saves a nightly master copy. With `remake`
        a master wavelength file on disk is replaced.

        Returns
        -------
        str
            Path to the saved master wavelength FITS file.

        Raises
        ------
        ValueError
            If an unsupported calibration type is requested or a required
            ThAr line list is missing.
        """
    
        #Test if the Master_wave file exisits for the night. If so, skip.
        path = os.path.dirname(self.file)
        obs_date=(os.path.basename(self.file)[-17:-5])
        dst = (path +"/"+str(self.mode)+"_Master_Wave_"+str(self.arm)+str(obs_date)+".fits")
        diag_plot = (path +"/"+str(self.mode)+"_Master_Wave_Diagnostics_"+str(self.arm)+str(obs_date))
    
        master_wave = [] if remake else glob.glob(dst)
        if master_wave and not file_is_current(master_wave[0], 'wave', gain=frame_gain(self.file)):
            self.logger.info('Master Wave {} was made by an older recipe or with another gain; it is made again'.format(os.path.basename(dst)))
            master_wave = []
        if len(master_wave) == 0:
            with fits.open(self.file) as hdul:
                if self.arm =='R':
                    ref_arc = "./hrsreduce/wave_cal/"+str(self.mode)+"_Super_Arc_R_Reference.fits"
                if self.arm =='H':
                    ref_arc = "./hrsreduce/wave_cal/"+str(self.mode)+"_Super_Arc_H_Reference.fits"
            
                with fits.open(ref_arc) as hdu_ref:
                    ref_U_fluxes = np.nan_to_num(hdu_ref['Fibre_U'].data)
                    ref_L_fluxes = np.nan_to_num(hdu_ref['Fibre_L'].data)

                if self.cal_type == 'LFC' or 'ThAr':
                    if self.mode == 'NULL':

                        # Create dictionary for storing information about the WLS, fits of each order, fits of each line, etc.
                        self.wls_dict = {
                            'wls_processing_date' : str(datetime.datetime.now()), # data and time that this dictionary was created
                            'cal_type' : self.cal_type, # LFC, ThAr
                            'order' : {} #one order_dict for each order
                        }
                        U_fluxs = hdul['Fibre_U'].data
                        L_fluxs = hdul['Fibre_L'].data

                        U_fluxs = np.nan_to_num(U_fluxs)
                        L_fluxs = np.nan_to_num(L_fluxs)
                        ord_lens = np.zeros(U_fluxs.shape[0])
                        for o in range(len(ord_lens)):
                            ord_lens[o] = len(U_fluxs[o])
                        
                        #### lfc ####
                        if self.cal_type == 'LFC':
                            line_list, wl_soln, orderlet_dict = self.calibrate_lfc(calflux, output_ext=output_ext)
                            # self.drift_correction(prefix, line_list, wl_soln)
                            self.wls_dict['orderlets'][orderlet_name]['norders'] = self.max_order-self.min_order+1
                            self.wls_dict['orderlets'][orderlet_name]['orders'] = orderlet_dict
         
                        #### thar ####
                        elif self.cal_type == 'ThAr':
                            if self.linelist_path_L is not None:

                                peak_wavelengths_ang_U = np.load(self.linelist_path_U,allow_pickle=True).item()
                                peak_wavelengths_ang_L = np.load(self.linelist_path_L,allow_pickle=True).item()
                                
                                wls_U = []
                                wls_L = []
                                for o in range(len(ord_lens)):
                                    fit_U = np.polyfit(peak_wavelengths_ang_U[o]['line_positions'],peak_wavelengths_ang_U[o]['known_wavelengths_air'],6)
                                    fit_L = np.polyfit(peak_wavelengths_ang_L[o]['line_positions'],peak_wavelengths_ang_L[o]['known_wavelengths_air'],6)
                                    
                                    x_len = len(L_fluxs[o])
                                    
                                    wls_U.append(np.polyval(fit_U,np.arange(x_len)))
                                    wls_L.append(np.polyval(fit_L,np.arange(x_len)))
                                    
                                self.rough_wls_U = np.array(wls_U)
                                self.rough_wls_L = np.array(wls_L)

                                
                            else:
                                raise ValueError('ThAr run requires linelist_path')


                            wl_soln_U, wls_and_pixels_U, orderlet_dict_U,absolute_precision_U, order_precisions_U = self.alg.run_wavelength_cal( U_fluxs,peak_wavelengths_ang=peak_wavelengths_ang_U, rough_wls=self.rough_wls_U,fibre='U',plot=self.plot)
                                
                                                
                            wl_soln_L, wls_and_pixels_L, orderlet_dict_L, absolute_precision_L, order_precisions_L = self.alg.run_wavelength_cal( L_fluxs,peak_wavelengths_ang=peak_wavelengths_ang_L, rough_wls=self.rough_wls_L,fibre='L',plot=self.plot)
                                
                    else:
                    
                        #Run a simplier wavelength solution for the non-specialised modes that takes the super arc, calculates the shift between local arc and super arc, applies the offset and uses that for the wavelength solution.
                        
                        U_fluxs = hdul['Fibre_U'].data
                        L_fluxs = hdul['Fibre_L'].data

                        U_fluxs = np.nan_to_num(U_fluxs)
                        L_fluxs = np.nan_to_num(L_fluxs)
                        ord_lens = np.zeros(U_fluxs.shape[0])
                        
                        for o in range(len(ord_lens)):
                            ord_lens[o] = len(U_fluxs[o])
                        
                        with fits.open(self.super) as Shdu:
                            Su_U_fluxes = np.nan_to_num(Shdu['Fibre_U'].data)
                            Su_L_fluxes = np.nan_to_num(Shdu['Fibre_L'].data)
                            
                        
                        wl_soln_U, order_precisions_U,absolute_precision_U  = self.alg.run_wavelength_cal_nonHS(U_fluxs,Su_U_fluxes,ref_U_fluxes,self.linelist_path_U,self.nord, self.arm,self.mode,diag_plot,'_U.png',obs_date)
                        stats_U = dict(getattr(self.alg, 'fit_stats', {}))
                        self.logger.info("Overall rms (all orders U): {:.2f}".format(absolute_precision_U))
                        
                        wl_soln_L, order_precisions_L, absolute_precision_L = self.alg.run_wavelength_cal_nonHS(L_fluxs,Su_L_fluxes,ref_L_fluxes,self.linelist_path_L,self.nord, self.arm,self.mode,diag_plot,'_L.png',obs_date)
                        stats_L = dict(getattr(self.alg, 'fit_stats', {}))
                        self.logger.info("Overall rms (all orders L): {:.2f}".format(absolute_precision_L))
                        
                        
                    # An arc made again while its RECT is still current keeps the solution of the earlier run. Readers
                    # take the first WAVE_U, so the old extensions are removed rather than left in front of the new ones.
                    old_wave = [n for n in ("WAVE_U", "WAVE_U_PRE", "WAVE_L", "WAVE_L_PRE") if n in hdul]
                    for name in old_wave:
                        while name in hdul:
                            del hdul[name]
                    if old_wave:
                        self.logger.info('Wavelength solution of an earlier run replaced: {}'.format(', '.join(old_wave)))

                    #Save the wavelength solution to a new fits extension
                    Ext_wave_U = fits.ImageHDU(data=wl_soln_U, name="WAVE_U")
                    Ext_wave_U.header["WAVE_RMS"] = ((absolute_precision_U),"Overall rms (all orders)")
                    for k, v in (locals().get('stats_U') or {}).items():
                        Ext_wave_U.header[k] = v
                    hdul.append(Ext_wave_U)
                    Ext_wave_U2 = fits.ImageHDU(name='WAVE_U_PRE', data=order_precisions_U)
                    hdul.append(Ext_wave_U2)

                    #Save the wavelength solution to a new fits extension
                    Ext_wave_L = fits.ImageHDU(data=wl_soln_L, name="WAVE_L")
                    Ext_wave_L.header["WAVE_RMS"] = ((absolute_precision_L),"Overall rms (all orders)")
                    for k, v in (locals().get('stats_L') or {}).items():
                        Ext_wave_L.header[k] = v
                    hdul.append(Ext_wave_L)
                    Ext_wave_L2 = fits.ImageHDU(name='WAVE_L_PRE', data=order_precisions_L)
                    hdul.append(Ext_wave_L2)
                    stamp(hdul[0].header, 'wave')
                    hdul[0].header['LINELIST'] = (os.path.basename(str(self.linelist_path_U)), 'seed line list (U; L likewise)')

                    hdul.writeto(self.file,overwrite='True')
                    #Copy the file and name it for mode and arm so it is kept.
                    path = os.path.dirname(self.file)
                    obs_date=(os.path.basename(self.file)[-17:-5])
                    dst = (path +"/"+str(self.mode)+"_Master_Wave_"+str(self.arm)+str(obs_date)+".fits")
                    shutil.copyfile(self.file, dst)

                else:
                    raise ValueError('cal_type {} not recognized. Available options are LFC or ThAr'.format(self.cal_type))
    
                return dst
        else:
            self.logger.info('Wavelength Calibration already done')
            return dst
