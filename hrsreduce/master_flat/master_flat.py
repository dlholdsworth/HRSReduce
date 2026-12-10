import logging
import glob
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from hrsreduce.utils.header_comments import clean_comments
from datetime import datetime
from astropy.time import Time
import pytz
import os

from hrsreduce.utils.frame_stacker import FrameStacker, read_noise_from_headers
from hrsreduce.utils.flat_check import MIN_FLAT_SPREAD
from hrsreduce.utils.gain_check import check_gain
from hrsreduce.utils.provenance import stamp, file_is_current, frame_gain

logger = logging.getLogger(__name__)

class MasterFlat():

    """
    Create a master flat frame from reduced HRS flat-field exposures.

    This class identifies suitable flat-field frames, rejects obviously bad
    inputs, normalises each accepted frame by exposure time, and combines the
    stack into a master flat image. The final product is written to disk with
    associated count and uncertainty extensions for later use in spectral
    extraction and blaze correction workflows.

    The class supports both standard nightly master flats and optional
    "super-flat" products. The output location and filename convention depend
    on whether a normal master flat or a super-flat is being generated.

    During processing, the class:
        - selects files with the expected flat-field calibration metadata
        - rejects frames with too little structure or dynamic range
        - records environmental and detector metadata from the input files
        - normalises each frame by exposure time
        - combines the frames using the frame-stacking routine
        - writes the stacked master flat and associated metadata to FITS

    Parameters
    ----------
    files : list
        List of candidate flat-field FITS files.
    nights : dict
        Dictionary giving the observing night associated with each file group.
    in_dir : str
        Input directory for the current data set.
    out_dir : str
        Output directory for reduced products.
    base_dir : str
        Base reduction directory.
    arm : str
        Arm label used in the directory structure, typically "Blu" or "Red".
    night : str
        Target observing night in YYYYMMDD format.
    mode : str
        Instrument or observing mode used in output filenames.
    plot : bool
        If True, save a diagnostic image of the master flat frame.
    super : bool, optional
        If True, create a super-flat product instead of a standard nightly
        master flat.

    Attributes
    ----------
    files : list
        Candidate input files to inspect.
    nights : dict
        Observing-night mapping for each file group.
    tn : str
        Target observing night.
    base_dir : str
        Base reduction directory.
    plot : bool
        Flag controlling diagnostic plot creation.
    arm : str
        Full arm label used in the directory tree.
    mode : str
        Instrument or observing mode.
    sarm : str
        Short arm label used in filenames ("H" or "R").
    super : bool
        Flag indicating whether to build a super-flat.
    low_light_limit : float
        Threshold intended for identifying low-illumination regions.
    """

    def __init__(self,files,nights,in_dir,out_dir,base_dir,arm,night,mode,plot,super=False):
    
        self.files = files
        self.nights = nights
        self.tn = night
        self.base_dir = base_dir
        self.plot = plot
        self.arm = arm
        self.mode = mode
        if self.arm == "Blu":
            self.sarm = "H"
        else:
            self.sarm = "R"
        self.super=super
        self.low_light_limit = 0.1
        self.logger = logger
        self.logger.info('Started {}'.format(self.__class__.__name__))
        
    def create_masterflat(self):
    
        """
        Create or load the master flat frame for the selected night and mode.

        This method first determines the correct output directory from the flat
        night recorded in `self.nights`. It then checks whether the requested
        master flat already exists on disk. If so, the existing file is returned.

        If no master flat is present, the method:
            1. selects flat-field exposures with the expected calibration metadata
            2. rejects poor-quality files with insufficient image variation
            3. normalises each accepted frame by its exposure time
            4. combines the stack into a master flat using the frame-stacking
               routine
            5. writes the result to a FITS file with count and uncertainty
               extensions

        The output primary header is populated with representative instrument,
        telescope, and environmental metadata, along with summary information such
        as the mean Julian date and the number of files used.

        If `self.super` is True, the combined product is written as a super-flat
        in the dedicated super-flat directory. Otherwise, a standard nightly
        master flat is written to the reduced-data directory.

        If diagnostic plotting is enabled, a PNG image of the final master flat is
        also saved.

        Returns
        -------
        str or None
            Path to the existing or newly created master flat FITS file, or None (with an error logged) when
            there are no flats or none of them has enough light.
        """
        
        #Set the night for the master flat data
        yyyymmdd = str(self.nights['flat'][0:4])+str(self.nights['flat'][4:8])
        self.out_dir = self.base_dir+self.arm+"/"+yyyymmdd[0:4]+"/"+yyyymmdd[4:]+"/reduced/"
    
        #Test if Master Flat exists
        if not self.super:
            master_file = glob.glob(self.out_dir+self.mode+"_Master_Flat_"+self.sarm+str(yyyymmdd)+".fits")
        else:
            master_file = glob.glob(self.out_dir+self.mode+"_"+self.sarm+str(yyyymmdd)+".fits")
        gain_now = frame_gain(self.files[0]) if self.files else None      # the gain L0Corrections applied in this run
        if master_file and not file_is_current(master_file[0], 'flat', gain=gain_now):
            logger.info("Master Flat {} was made by an older recipe or with another gain; it is rebuilt".format(master_file[0]))
            master_file = []

        if len(master_file) == 0:
            #If there is no MASTER FLAT file we need to create one.
            
            #Open files to check if they are the PROPID (CAL_FLAT)
            Flat_files = []
            Flat_files_short = []
            for file in self.files:
                with fits.open(file) as hdu:
                    Flat_files.append(file)
                    gain = hdu[0].header["AVG_GAIN"]

            n=len(Flat_files)
            if n <1:
                logger.error("\n   !!! No Flat files found in {}. Check arm ({}) and night ({}). No Master Flat made.\n".format(self.out_dir,self.arm,yyyymmdd))
                return None
                
            Flat_concat = []
            Flat_files_short = []
            Flat_used = []             # the files of Flat_concat, in the same order
            exptime = []
            
            jd_mean = []
            PRE_DEW =[]
            PRE_VAC =[]
            TEM_AIR =[]
            TEM_BCAM=[]
            TEM_COLL=[]
            TEM_ECH =[]
            TEM_IOD =[]
            TEM_OB  =[]
            TEM_RCAM=[]
            TEM_RMIR=[]
            TEM_VAC =[]
            
            for file in Flat_files:
                Flat_files_short.append(os.path.basename(file))
                with fits.open(file) as hdu:
                    #Perform a test to reject bad files
                    if np.nanstd(hdu[0].data) > MIN_FLAT_SPREAD:
                        #Subtract master bias
                        flat_data = (hdu[0].data).astype(np.float32)
                        Flat_concat.append(flat_data)#/flat_mean)
                        Flat_used.append(file)
                        try:
                            jd_mean.append(float(hdu[0].header['JD']))
                        except:
                            date_obs = hdu[0].header['DATE-OBS']
                            time_obs = hdu[0].header['TIME-OBS']
                            # Combine into ISO format
                            datetime_obs = f"{date_obs}T{time_obs}"
                            # Convert to JD
                            t = Time(datetime_obs, format='isot', scale='utc')
                            jd_mean.append(t.jd)
                        PRE_DEW.append(float(hdu[0].header['PRE-DEW']))
                        PRE_VAC.append(float(hdu[0].header['PRE-VAC']))
                        TEM_AIR.append(float(hdu[0].header['TEM-AIR']))
                        TEM_BCAM.append(float(hdu[0].header['TEM-BCAM']))
                        TEM_COLL.append(float(hdu[0].header['TEM-COLL']))
                        TEM_ECH.append(float(hdu[0].header['TEM-ECH']))
                        TEM_IOD.append(float(hdu[0].header['TEM-IOD']))
                        TEM_OB.append(float(hdu[0].header['TEM-OB']))
                        TEM_RCAM.append(float(hdu[0].header['TEM-RCAM']))
                        TEM_RMIR.append(float(hdu[0].header['TEM-RMIR']))
                        TEM_VAC.append(float(hdu[0].header['TEM-VAC']))
                        exptime.append(float(hdu[0].header['EXPTIME']))
                    else:
                        logger.warning("Flat file {} found not to have enough range. Rejecting it.".format(file))
                        #Change the file name to show it is bad
                        ngt = os.path.basename(file)
                        yr = ngt[-17:-13]
                        ngt = ngt[-13:-9]
                        bad_dir = (self.base_dir+self.arm+"/"+yr+"/"+ngt+"/reduced/")
                        os.rename(file, str(bad_dir+"Bad_Flat_"+os.path.basename(file)))
 
            if not Flat_concat:
                logger.error("All {} Flat files for {} {} {} were rejected for too little light. No Master Flat made.".format(
                    n, self.arm, self.mode, yyyymmdd))
                return None

            jd_mean = np.array(jd_mean)
            jd_mean = np.mean(jd_mean)
        
            PRE_DEW =np.array(PRE_DEW)
            PRE_VAC =np.array(PRE_VAC)
            TEM_AIR =np.array(TEM_AIR)
            TEM_BCAM=np.array(TEM_BCAM)
            TEM_COLL=np.array(TEM_COLL)
            TEM_ECH =np.array(TEM_ECH)
            TEM_IOD =np.array(TEM_IOD)
            TEM_OB  =np.array(TEM_OB)
            TEM_RCAM=np.array(TEM_RCAM)
            TEM_RMIR=np.array(TEM_RMIR)
            TEM_VAC =np.array(TEM_VAC)
            
            normalised_frames_data=[]

            np_flat_frames = np.array(Flat_concat)
            np_exptimes = np.array(exptime)

            # The frames are stacked at a common lamp level. The flats of one night can come from two calibration
            # blocks with different lamp levels (HS 2025-11-09: 9 + 9 frames, the second set at 0.67 of the first);
            # stacked as they are, every bright pixel is an outlier of the median frame in all frames and the orders
            # of the master flat come out empty. The lamp level of a frame is the median of its brightest 10 % of
            # pixels, per second (as in the gain check); a frame at s times the mean level is treated as one of s times
            # the exposure, in the normalisation and in the noise model of the stacker.
            level = np.array([np.median(f[f > np.percentile(f, 90)]) for f in np_flat_frames], dtype=float) / np_exptimes
            if np.all(np.isfinite(level)) and np.all(level > 0):
                lamp = level / level.mean()
            else:
                lamp = np.ones(len(level))
            lamp_range = float(lamp.max() / lamp.min())
            if lamp_range > 1.05:
                logger.info("The lamp level of the {} flats differs by a factor of {:.2f} between frames; they are stacked "
                            "at a common level".format(len(lamp), lamp_range))
            eff_exptimes = np_exptimes * lamp

            for i in range(0,len(np_flat_frames)):
                frame_data = np_flat_frames[i]

                logger.debug('Normalizing flat image: i,fitsfile,exp_time,lamp = {},{},{},{}'.format(i,Flat_files_short[i],np_exptimes[i],lamp[i]))

                normalised_frames_data.append(frame_data / eff_exptimes[i])       # Separately normalise by EXPTIME and lamp level.

            normalised_frames_data = np.array(normalised_frames_data)

            #Stack, rejecting outliers against the expected noise (photon + read noise)
            read_noise = read_noise_from_headers(Flat_files, logger=logger)

            # Measure the gain from the flats, as a check of the gain L0Corrections applied (header cards only)
            gain_cards = check_gain(np_flat_frames, Flat_used, np_exptimes, read_noise, self.arm, logger)
            fs = FrameStacker(normalised_frames_data,2.1,logger)
            flat_avg,flat_var,cnt,flat_unc = fs.compute_noise_model(read_noise, eff_exptimes)
            
            '''
            plt.imshow(flat_avg,origin='lower',vmin=0,vmax=5)
            plt.show()
            
            smooth_lamp_pattern = gaussian_filter(flat_avg, sigma=2.)
            unnormalised_flat = flat_avg / smooth_lamp_pattern
            unnormalised_flat_unc = flat_unc / smooth_lamp_pattern
            
            plt.imshow(unnormalised_flat,origin='lower',vmin=0,vmax=5)
            plt.show()
            
            # Use the low-light pixels as a mask.
            
            np_om_ffi_bool = np.where(flat_avg > self.low_light_limit, True, False)
            np_om_ffi_shape = np.shape(np_om_ffi_bool)
            logger.debug('np_om_ffi_shape = {}'.format(np_om_ffi_shape))

            # Compute mean of unmasked pixels in unnormalised flat.
            unmx = ma.masked_array(unnormalised_flat, mask = ~ np_om_ffi_bool)    # Invert the mask for mask_array operation.
            unnormalised_flat_mean = ma.getdata(unmx.mean()).item()
            logger.debug('unnormalised_flat_mean = {}'.format(unnormalised_flat_mean))

            # Normalize flat.
            flat = unnormalised_flat / unnormalised_flat_mean                     # Normalize the master flat by the mean.
            flat_unc = unnormalised_flat_unc / unnormalised_flat_mean             # Normalize the uncertainties.
            
            plt.imshow(flat,origin='lower',vmin=0,vmax=50)
            plt.show()

            # Less than low-light pixels cannot be reliably adjusted.  Reset below-threshold pixels to have unity flat values.
            flat = np.where(flat_avg < self.low_light_limit, 0.0, flat_avg)
            
            plt.imshow(flat,origin='lower',vmin=0,vmax=5)
            plt.show()
            '''
 
            #Create the master flat and write to new FITS file.
            master_flat = flat_avg.astype(np.float32)
            new_hdu = fits.PrimaryHDU(data=master_flat)
            
            new_hdu.header.insert(6,('COMMENT',"  FITS (Flexible Image Transport System) format is defined in 'Astronomy"))
            new_hdu.header.insert(7,('COMMENT',"  and Astrophysics', volume 376, page 359; bibcode: 2001A&A...376..359H"))
            new_hdu.header['ADCROT'] = (str(hdu[0].header['ADCROT']), "ADC rotation")
            new_hdu.header['ADCSEP'] = (str(hdu[0].header['ADCSEP']), "ADC prism separation")
            new_hdu.header['AIRMASS'] = (str(hdu[0].header['AIRMASS']+' '), "Airmass")
            new_hdu.header['BLOCKID'] = (str(hdu[0].header['BLOCKID']), "Block ID")
            new_hdu.header['BVISITID'] = (str(hdu[0].header['BVISITID']+' '), "Block Visit ID")
            new_hdu.header['CALFILT'] = (str(hdu[0].header['CALFILT']), "Calibration Lamp Filter")
            new_hdu.header['CALND'] = (str(hdu[0].header['CALND']), "Calibration ND setting")
            new_hdu.header['CALSCR'] = (str(hdu[0].header['CALSCR']), "Calibration screen position")
            new_hdu.header['COLPHI'] = (str(hdu[0].header['COLPHI']), "Autocollimator Phi")
            new_hdu.header['COLTHETA'] = (str(hdu[0].header['COLTHETA']), "Autocollimator Theta")
            new_hdu.header['DEC'] = (str(hdu[0].header['DEC']+' '), "Dec of object")
            new_hdu.header['DECPANGL'] = (str(hdu[0].header['DECPANGL']+' '), "RA - focal plane X-axis angle")
            new_hdu.header['ENVDIR'] = (str(hdu[0].header['ENVDIR']),"Wind direction E of N")
            new_hdu.header['ENVHUM'] = (str(hdu[0].header['ENVHUM']), "Relative humidity")
            new_hdu.header['ENVMJD'] = (str(hdu[0].header['ENVMJD']), "Environmental Measurement Time")
            new_hdu.header['ENVWIN'] = (str(hdu[0].header['ENVWIN']),"Wind speed")
            new_hdu.header['EPOCH'] = ((str(hdu[0].header['EPOCH'])+' '), "Epoch of object RA, Dec")
            new_hdu.header['EQUINOX'] = ((str(hdu[0].header['EQUINOX'])+' '), "Equinox of object RA, Dec")
            new_hdu.header['FIFCEN'] = (str(hdu[0].header['FIFCEN']),  "FIF centering location")
            new_hdu.header['FIFCOFF'] = (str(hdu[0].header['FIFCOFF']), "FIF centering offset")
            new_hdu.header['FIFPOFF'] = (str(hdu[0].header['FIFPOFF']), "FIF port offset")
            new_hdu.header['FIFPORT'] = (str(hdu[0].header['FIFPORT']), "FIF port selection")
            new_hdu.header['FIFSEP'] = (str(hdu[0].header['FIFSEP']), "FIF fibre separation")
            new_hdu.header['GUIDEC'] = (str(hdu[0].header['GUIDEC']+' '), "Guider Dec")
            new_hdu.header['GUIDER'] = (str(hdu[0].header['GUIDER']+' '), "Name of guider")
            new_hdu.header['GUIEPOCH'] = (str(hdu[0].header['GUIEPOCH']+' '), "Guider epoch")
            new_hdu.header['GUIEQUIN'] = (str(hdu[0].header['GUIEQUIN']+' '), "Guider equinox")
            new_hdu.header['GUIRA'] = (str(hdu[0].header['GUIRA']+' '), "Guider RA")
            new_hdu.header['INSTPORT'] = (str(hdu[0].header['INSTPORT']), "Secondary instrument")
            new_hdu.header['LAMPID'] = (str(hdu[0].header['LAMPID']), "Calibration Lamp")
            new_hdu.header['MBX'] = (str(hdu[0].header['MBX']), "Moving Baffle X position")
            new_hdu.header['MBY'] = (str(hdu[0].header['MBY']), "Moving Baffle Y position")
            new_hdu.header['MOONANG'] = (str(hdu[0].header['MOONANG']+' '), "Angle between Moon and pointing")
            new_hdu.header['NAMPS'] = (str(hdu[0].header['NAMPS']), "Number of amplifiers used")
            new_hdu.header['OBJECT'] = (str('Master_Flat'), "Object name")
            new_hdu.header['OBSERVAT'] = (str('SALT'), "Southern African Large Telescope")
            new_hdu.header['OBSERVER']=  (str(hdu[0].header['OBSERVER']+' '), "SALT Astronomer")
            new_hdu.header['PA']= (str(hdu[0].header['PA']+' '), "Proposed position angle from N")
            new_hdu.header['PAYLTEM']= (str(hdu[0].header['PAYLTEM']), "Payload temperature")
            new_hdu.header['PELLICLE']= (str(hdu[0].header['PELLICLE']), "Pellicle position")
            new_hdu.header['PHOTOMET']= (str(hdu[0].header['PHOTOMET']+' '), "Photometric conditions")
            new_hdu.header['PM-DEC']= (str(hdu[0].header['PM-DEC']+' '), "Proper motion of the source")
            new_hdu.header['PM-RA']= (str(hdu[0].header['PM-RA']+' '), "Proper motion of the source")
            new_hdu.header['PMASKY']= (str(hdu[0].header['PMASKY']), "Pupil Mask Y position")
            new_hdu.header['PROPID']= (str(hdu[0].header['PROPID']), "SALT project ID")
            new_hdu.header['PROPOSER']= (str(hdu[0].header['PROPOSER']), "Name of PI of project")
            new_hdu.header['PUPSTA']= (str(hdu[0].header['PUPSTA']), "Pupil size at start of observation")
            new_hdu.header['RA']= (str(hdu[0].header['RA']+' '), "RA of object")
            new_hdu.header['SEEING']= (str(hdu[0].header['SEEING']+' '), "Seeing")
            new_hdu.header['SITEELEV'] = (str(1798.), "Site elevation")
            new_hdu.header['SITELAT'] = (str(-32.3795), "Geographic latitude of the observation")
            new_hdu.header['SITELONG'] = (str(20.812), "Geographic longitude of the observation")
            new_hdu.header['TELALT']= (str(hdu[0].header['TELALT']), "Telescope altitude")
            new_hdu.header['TELAZ']= (str(hdu[0].header['TELAZ']), "Telescope azimuth")
            new_hdu.header['TELDEC']= (str(hdu[0].header['TELDEC']), "Dec of telescope")
            new_hdu.header['TELDEDOT']= (str(hdu[0].header['TELDEDOT']+' '), "Rate of change of telescope Dec")
            new_hdu.header['TELEPOCH']= (str(hdu[0].header['TELEPOCH']), "Epoch of telescope pointing")
            new_hdu.header['TELEQUIN']= (str(hdu[0].header['TELEQUIN']), "Telescope Equinox")
            new_hdu.header['TELFITS']= (str(hdu[0].header['TELFITS']), "Telescope FITS header version")
            new_hdu.header['TELFOCUS']= (str(hdu[0].header['TELFOCUS']), "Interferometer reading")
            new_hdu.header['TELHA']= (str(hdu[0].header['TELHA']), "HA of telescope")
            new_hdu.header['TELPA']= (str(hdu[0].header['TELPA']+' '), "Position angle of telescope")
            new_hdu.header['TELRA']= (str(hdu[0].header['TELRA']), "RA of telescope")
            new_hdu.header['TELRADOT']= (str(hdu[0].header['TELRADOT']+' '), "Rate of change of telescope RA")
            new_hdu.header['TELTEM']= (str(hdu[0].header['TELTEM']), "Mirror air temperature")
            new_hdu.header['TRANSPAR']= (str(hdu[0].header['TRANSPAR']+' '), "Sky transparency")
            new_hdu.header['TRKPHI']= (str(hdu[0].header['TRKPHI']), "Tracker Phi")
            new_hdu.header['TRKRHO']= (str(hdu[0].header['TRKRHO']), "Tracker Rho")
            new_hdu.header['TRKTHETA']= (str(hdu[0].header['TRKTHETA']), "Tracker Theta")
            new_hdu.header['TRKX']= (str(hdu[0].header['TRKX']), "Tracker X")
            new_hdu.header['TRKY']= (str(hdu[0].header['TRKY']), "Tracker Y")
            new_hdu.header['TRKZ']= (str(hdu[0].header['TRKZ']), "Tracker Z")
            new_hdu.header['CCDNAMPS'] = (str(hdu[0].header['CCDNAMPS']), "No. of amplifiers used")
            new_hdu.header['CCDSEC'] = (str(hdu[0].header['CCDSEC']), "CCD Section")
            new_hdu.header['CCDSUM'] = (str(hdu[0].header['CCDSUM']), "On-chip binning")
            new_hdu.header['CCDTYPE'] = (str('Flat'),"Observation type")
            
            new_hdu.header['DATASEC'] = (str(hdu[0].header['DATASEC']),"Data Section")
            
            new_hdu.header['DATE-OBS'] = (str(hdu[0].header['DATE-OBS']),"Date of observation")
            new_hdu.header['MEAN_JD'] = (str(jd_mean), "Mean of input file JDs")
            new_hdu.header['DETMODE'] = (str(hdu[0].header['DETMODE']),"Detector Mode")
            new_hdu.header['DETNAM'] = (str(hdu[0].header['DETNAM']),"Detector Name")
            new_hdu.header['DETSER'] = (str(hdu[0].header['DETSER']), "Detector serial number")
            new_hdu.header['DETSWV'] = (str(hdu[0].header['DETSWV']),"Detector software version")
            new_hdu.header['EXPTIME'] = (str(hdu[0].header['EXPTIME']),"Exposure time (s)")
            new_hdu.header['GAIN'] = (str(hdu[0].header['AVG_GAIN']),"AVG CCD gain over AMPS (photons per ADU)")
            new_hdu.header['GAINSET'] = (str(hdu[0].header['GAINSET']),"Gain Setting")
            new_hdu.header['GAINSRC'] = (str(hdu[0].header.get('GAINSRC', 'header')), "Source of the applied gain")
            for key, (value, comment) in gain_cards.items():
                new_hdu.header[key] = (value, comment)
            new_hdu.header['LAMPRNG'] = (round(lamp_range, 3), "Lamp level of the flats, brightest / faintest")
            new_hdu.header['INSTRUME'] = (str('HRS'),"Instrument name: High Resolution Spectrograph")
            new_hdu.header['NCCDS'] = (str(hdu[0].header['NCCDS']),"Number of CCDs")
            new_hdu.header['NODCOUNT'] = (str(hdu[0].header['NODCOUNT']), "No. of Nod and Shuffles")
            new_hdu.header['NODPER'] = (str(hdu[0].header['NODPER']), "Nod & Shuffle Period (s)")
            new_hdu.header['NODSHUFF'] = (str(hdu[0].header['NODSHUFF']), "Nod & Shuffle enabled?")
            new_hdu.header['OBSMODE'] = (str(hdu[0].header['OBSMODE']),"Observation mode")
            new_hdu.header['OBSTYPE'] = (str('Flat'), "Observation type")
            new_hdu.header['ROSPEED'] = (str(hdu[0].header['ROSPEED']),"CCD readout speed (Hz)")
            new_hdu.header['RONOISE'] = (str(hdu[0].header['RONOISE']), "Read out noise calculated from the Bias (e-)")

            new_hdu.header['TEM-AIR'] = (str(np.mean(TEM_AIR)),"HRS environment air temperature (K)")
            new_hdu.header['TEM-BCAM'] = (str(np.mean(TEM_BCAM)),"Blue camera temperature (K)")
            new_hdu.header['TEM-COLL'] = (str(np.mean(TEM_COLL)),"Collimator mount temperature (K)")
            new_hdu.header['TEM-ECH'] = (str(np.mean(TEM_ECH)),"Echelle mount temperature (K)")
            new_hdu.header['TEM-IOD'] = (str(np.mean(TEM_IOD)),"Iodine cell heater temperature (K)")
            new_hdu.header['TEM-OB'] = (str(np.mean(TEM_OB)),"Optical bench temperature (K)")
            new_hdu.header['TEM-RCAM'] = (str(np.mean(TEM_RCAM)),"Red camera temperature (K)")
            new_hdu.header['TEM-RMIR'] = (str(np.mean(TEM_RMIR)),"Red pupil mirror cell temperature (K)")
            new_hdu.header['TEM-VAC'] = (str(np.mean(TEM_VAC)),"Vacuum chamber wall temperature (K)")
            new_hdu.header['PRE-DEW'] = (str(np.mean(PRE_DEW)), "Dewar pressure (mbar)")
            new_hdu.header['PRE-VAC'] = (str(np.mean(PRE_VAC)) ,"Vacuum chamber pressure (mbar)")

            DATE_EXT=str(datetime.now(tz=pytz.UTC).strftime("%Y-%m-%d"))
            UTC_EXT = str(datetime.now(tz=pytz.UTC).strftime("%H:%M:%S.%f"))
            new_hdu.header['DATE-EXT'] = (DATE_EXT,'Date file created')
            new_hdu.header['UTC-EXT'] = (UTC_EXT,'Time file created')
            new_hdu.header['N_FILE'] = (str(n),"Number of files combined")
            new_hdu.header['HISTORY'] = ("Files used for Master: "+str(Flat_files_short))
            
            cnt_hdu = fits.ImageHDU(data=cnt.astype(np.int32),name="CNT")
            cnt_hdu.header.insert(8,('COMMENT',"Count of Flat frames used per pixel to calculate MasterFlat"))
            unc_hdu = fits.ImageHDU(data=flat_unc.astype(np.float32),name="UNC")
            unc_hdu.header.insert(8,('COMMENT',"Uncertainty of MasterFlat"))
            
            hdul = fits.HDUList([new_hdu, cnt_hdu, unc_hdu])
            stamp(hdul[0].header, 'flat')

            if self.super:
                try:
                    super_dir = self.base_dir+self.arm+"/"+str(yyyymmdd[0:4]+"/Super_Flats/")
                    os.mkdir(super_dir)
                except Exception:
                    pass
                master_file = str(super_dir)+self.mode+"_Super_Flat_"+str(self.sarm)+str(yyyymmdd)+".fits"
            else:
                master_file = str(self.out_dir)+self.mode+"_Master_Flat_"+str(self.sarm)+str(yyyymmdd)+".fits"
            clean_comments(hdul)      # no slash in header comments (some FITS viewers cut the card there)
            hdul.writeto(master_file,overwrite=True)
        
        else:
            logger.info("Reading Master Flat frame "+master_file[0]+"\n")
            master_file = master_file[0]
            
        if self.plot:  # pragma: no cover
            with fits.open(master_file) as hdu:
                master_flat = hdu[0].data
            title = "Master Flat Frame"
            plt.title(title)
            plt.xlabel("x [pixel]")
            plt.ylabel("y [pixel]")
            bot, top = np.percentile(master_flat, (1, 99))
            plt.imshow(master_flat, vmin=bot, vmax=top, origin="lower")
            plt.savefig(self.out_dir+self.mode+"_Master_Flat_Frame.png",bbox_inches='tight',dpi=600)
            plt.close()

        return master_file


class FlatBackground():

    """
    Remove the scattered light from a master flat with the trace-masked model.

    The light between the fibres is sampled in the gaps that the order trace leaves clear, and a smooth surface
    through those samples is subtracted from the flat (hrsreduce.utils.scattered_light, flat variant).  Without
    this the blaze of the bluest blue orders carries 5 to 25 per cent of scattered light in HR, MR and HS and more
    than half in LR.

    The step runs once per master flat, after the order trace (it needs the trace) and before the flat is
    rectified:

        - the primary image becomes flat minus scattered light
        - the surface that was removed is kept in a ``BKG`` extension (VarExts adds it back for the photon noise)
        - what was done is recorded in the primary header (BKGTYPE, BKGMETH, BKGNODE, BKGRMS, BKGSHIFT, BKGFLAG,
          BKGPRE, BKGTRACE, BKGSHMAX, BKGSH50)
        - extensions derived from the flat before the subtraction (RECT, STRAIGHT, NORMALISED, BLAZE ...) are
          removed, so that the pipeline rebuilds them from the corrected flat

    Both arms are stacked without any background step, so this model removes all the scattered light (the red
    minima-polynomial step at stacking was removed in version 1.3.6, with the reference order tracer).

    Parameters
    ----------
    master_flat : str
        Path to the master flat FITS file (changed in place).
    order_file : str
        Path to the order-trace CSV of this flat.
    arm : str
        "Blu" or "Red".
    mode : str
        Observing mode (for the log only).
    """

    KEEP = ('PRIMARY', 'CNT', 'UNC', 'BKG')     # everything else in the file is derived from the primary image
    SHARE_LIMIT = 0.5                           # orders with more scattered light than this are named in the log

    def __init__(self, master_flat, order_file, arm, mode):

        self.master_flat = master_flat
        self.order_file = order_file
        self.arm = arm
        self.mode = mode
        self.logger = logger
        self.logger.info('Started {}'.format(self.__class__.__name__))

    def run(self):
        """
        Subtract the scattered light from the master flat, unless that was already done.

        Returns
        -------
        str
            Path to the master flat.
        """

        try:
            from hrsreduce.utils.scattered_light import fit_background, header_cards, order_shares

            with fits.open(self.master_flat) as hdul:
                if 'BKGTYPE' in hdul[0].header:
                    self.logger.info("FlatBackground: scattered light already removed from {}".format(os.path.basename(self.master_flat)))
                    return self.master_flat
                header = hdul[0].header.copy()
                data = np.array(hdul[0].data)
                kept = [h.copy() for h in hdul[1:] if h.name.upper() in self.KEEP and h.name.upper() != 'BKG']
                stale = [h.name for h in hdul[1:] if h.name.upper() not in self.KEEP]

            bkg, info = fit_background(data.astype(float), self.order_file)
            pre = 'none'            # both arms are stacked without a background step (the red one was removed in 1.3.6)

            shares = order_shares(data, bkg, self.order_file)
            sh_max = float(np.nanmax(shares)) if shares is not None and np.isfinite(shares).any() else np.nan
            high = np.flatnonzero(shares > self.SHARE_LIMIT) if shares is not None else np.array([], int)

            for key, value, comment in header_cards(info):
                header[key] = (value if not (isinstance(value, float) and not np.isfinite(value)) else 'nan', comment)
            header['BKGPRE'] = (pre, 'background removed when the flat was stacked')
            header['BKGTRACE'] = (os.path.basename(str(self.order_file)), 'order trace used for the scattered light')
            header['BKGSHMAX'] = (round(100 * sh_max, 1) if np.isfinite(sh_max) else 'nan', 'largest scattered-light share of an order (%)')
            header['BKGSH50'] = (int(len(high)), 'orderlets with more than 50 % scattered light')

            new_hdu = fits.PrimaryHDU(data=(data - bkg).astype(data.dtype), header=header)
            bkg_hdu = fits.ImageHDU(data=bkg.astype(np.float32), name="BKG")
            bkg_hdu.header['COMMENT'] = "Scattered light removed from the Master Flat"
            hdul_out = fits.HDUList([new_hdu] + kept + [bkg_hdu])
            clean_comments(hdul_out)
            hdul_out.writeto(self.master_flat, overwrite=True)

#            self.logger.info("FlatBackground: {} {} scattered light removed ({} model, {} nodes, node scatter {:.2f} % of the order peak, "
#                             "largest share {:.0f} %)".format(self.mode, self.arm, info['method'], info['n_used'],
#                                                             info.get('node_scatter_pct', np.nan), 100 * sh_max))
            if stale:
                self.logger.info("FlatBackground: extensions made before the subtraction removed, to be rebuilt: {}".format(', '.join(stale)))
            if info['flags']:
                self.logger.warning("FlatBackground: scattered-light model flags for {}: {}".format(os.path.basename(self.master_flat), ','.join(info['flags'])))
            if len(high):
                self.logger.warning("FlatBackground: more than {:.0f} % of the flat is scattered light in order rows {} (counted from the first "
                                    "traced order); the blaze of these orders is uncertain".format(100 * self.SHARE_LIMIT, sorted(set((high // 2).tolist()))))

        except Exception as e:
            self.logger.warning("FlatBackground: could not remove the scattered light from {} ({}); the flat is used as stacked".format(self.master_flat, repr(e)))
            # Flag the flat (no BKGTYPE, so the next run tries again)
            try:
                with fits.open(self.master_flat, mode='update') as hdul:
                    hdul[0].header['BKGMETH'] = ('none', 'scattered light not removed')
                    hdul[0].header['BKGFLAG'] = ('FAILED', 'scattered-light subtraction of the flat failed')
                    hdul[0].header['BKGERR'] = (f"{type(e).__name__}: {e}"[:60], 'why the subtraction failed')
            except Exception as e2:
                self.logger.warning("FlatBackground: could not flag {} ({})".format(self.master_flat, repr(e2)))

        return self.master_flat
