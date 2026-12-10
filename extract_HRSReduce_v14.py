"""
Extract a one-dimensional spectrum from an HRSReduce data product and write it as a tab-separated text file.

Reads the merged spectra of the v1.3 and v1.4 products (the MERGED_LIN / MERGED_LOG tables with Flux and Var columns
for both fibres and the sky-subtracted spectrum) and writes WAVE, FLUX, ERR, with the wavelengths optionally corrected
to the barycentre.  Products of v1.1 are not read by this version; extract_HRSReduce_both.py handles both layouts.

High Stability (HS) products: the wavelengths corrected for the drift measured from the simultaneous ThAr are read by
default (the Wave_Drift column, written when the pipeline applied the drift: DRIFTAPP = T); --no-drift reads the
uncorrected wavelengths of the arc.  A product without the corrected wavelengths (no ThAr in the reference fibre, comb
light, no reference arc; see DRIFTFLG) is written with the uncorrected ones and a note.  The second fibre of HS is the
reference fibre, not a sky fibre: '-t sky' gives its spectrum (tagged _ref), and nothing is subtracted, so '-t sub'
repeats the target.

    python extract_HRSReduce_v14.py R202608260033_product.fits                 # target, linear grid, BC applied, plot
    python extract_HRSReduce_v14.py -t sub -g log --no-plot *_product.fits     # sky-subtracted, log grid, no plot
    python extract_HRSReduce_v14.py --no-drift R202307040026_product.fits      # HS, wavelengths without the drift correction

Output file: <object>_<BJD>_HRS_<mode>_<arm>[_sky|_ref|_sub][_log][_drift][_BC].dat
             (the target on the linear grid keeps the old name; _drift marks HS wavelengths with the drift taken off)
"""
import argparse
import sys

import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.io import ascii

c_ms = 299792458.0

ARM_NAMES = {'HRDET': 'R', 'HBDET': 'B'}
MODE_NAMES = {'LOW RESOLUTION': 'LR', 'MEDIUM RESOLUTION': 'MR', 'HIGH RESOLUTION': 'HR', 'HIGH STABILITY': 'HS'}


def read_merged(hdu, spec_type, grid, drift=True):
    """
    Read one merged spectrum from a v1.3 or v1.4 product.

    Parameters
    ----------
    hdu : astropy.io.fits.HDUList
        The open product.
    spec_type : str
        'target', 'sky' or 'sub'. In HS the second fibre is the reference fibre (simultaneous ThAr, comb or dark):
        'sky' reads it, and 'sub' repeats the target (nothing is subtracted).
    grid : str
        'lin' for the MERGED_LIN table (constant Angstrom step), 'log' for MERGED_LOG (constant km/s step).
    drift : bool
        HS: read the drift-corrected wavelengths (Wave_Drift) when the product has them. False reads Wave.

    Returns
    -------
    wave, flux, err : ndarray
        Wavelength (Angstrom, air, observed frame), flux (counts / blaze) and its error (sqrt of the Var column).
    err_source : str
        Where the error column came from.
    drift_applied : bool
        True when the wavelengths are the drift-corrected ones.
    """
    header = hdu[0].header
    # the fibre holding the target is written by the pipeline (upper fibre in LR, lower otherwise)
    star = str(header.get('STARFIB', 'U' if header['OBSMODE'] == 'LOW RESOLUTION' else 'L')).strip()
    sky = 'U' if star == 'L' else 'L'
    column = {'target': star, 'sky': sky, 'sub': 'Sub'}[spec_type]

    table = hdu['MERGED_LIN' if grid == 'lin' else 'MERGED_LOG'].data
    # HS: Wave_Drift = Wave x (1 - DRIFT / c), written by the pipeline when the drift from the simultaneous ThAr was
    # applied (DRIFTAPP = T); other modes and HS frames without a usable drift have the Wave column only
    drift_applied = bool(drift) and 'Wave_Drift' in table.names
    wave = np.asarray(table['Wave_Drift' if drift_applied else 'Wave'], dtype=float)
    flux = np.asarray(table['Flux_' + column], dtype=float)
    var = np.asarray(table['Var_' + column], dtype=float)

    if np.isfinite(var).any():
        err = np.sqrt(np.where(var > 0, var, np.nan))
        err_source = 'sqrt(Var column), variance propagated by the pipeline'
    else:
        # product written without variances (extraction before the variance was carried)
        err = np.sqrt(np.abs(flux))
        err_source = 'sqrt(|FLUX|), no variance in the product'
    return wave, flux, err, err_source, drift_applied


def main():
    parser = argparse.ArgumentParser(prog='extract_HRSReduce_v14.py',
                                     description='----------------- Extract HRSReduce data products -----------------')
    parser.add_argument('file', nargs='+', type=str,
                        help='File name to read. Can be many strings, or use wildcards.')
    parser.add_argument('-t', '--type', default='target', choices=['target', 'sky', 'sub'],
                        help="Type of data to extract: 'target', 'sky' or 'sub' (target minus sky). Default is target. "
                             "HS: 'sky' is the reference fibre and 'sub' repeats the target.")
    parser.add_argument('-g', '--grid', default='lin', choices=['lin', 'log'],
                        help="Wavelength grid of the merged spectrum: 'lin' (constant Angstrom step, default) or "
                             "'log' (constant km/s step).")
    parser.add_argument('-b', '--bc', default=True, action=argparse.BooleanOptionalAction,
                        help='Apply the barycentric correction to the wavelengths (--no-bc to switch off). Default is on.')
    parser.add_argument('-d', '--drift', default=True, action=argparse.BooleanOptionalAction,
                        help='HS only: read the wavelengths corrected for the drift from the simultaneous ThAr '
                             '(--no-drift for the uncorrected wavelengths). Default is on.')
    parser.add_argument('-p', '--plot', default=True, action=argparse.BooleanOptionalAction,
                        help='Plot the chosen data product (--no-plot to switch off). Default is on.')
    parser.add_argument('--keep-gaps', default=False, action='store_true',
                        help='Keep the bins without data (written as nan) instead of dropping them. Default drops them.')
    parser.add_argument('--header', default=False, action='store_true',
                        help='Prepend a block of # comment lines describing the spectrum to the output file.')
    args = parser.parse_args()

    for fname in args.file:
        with fits.open(fname) as hdu:
            header = hdu[0].header
            obj = str(header['OBJECT']).replace(' ', '_')
            BCV = float(header['BARYRV']) * 1000.0           # km/s -> m/s
            BJD = float(header['BJD'])
            out_arm = ARM_NAMES[header['DETNAM']]
            obs_mode = header['OBSMODE']
            mode = MODE_NAMES[obs_mode]
            version = str(header.get('PIPEVERS', 'unknown'))

            if 'MERGED_LIN' not in hdu or 'MERGED_LOG' not in hdu:
                print(f'{fname}: not a v1.3 / v1.4 product (no MERGED_LIN / MERGED_LOG tables); use extract_HRSReduce_both.py '
                      'for v1.1 products. Skipping.')
                continue
            wave, flux, err, err_source, drift_applied = read_merged(hdu, args.type, args.grid, args.drift)
            grid = args.grid

        hs = mode == 'HS'
        if hs:
            drift_flag = str(header.get('DRIFTFLG', 'not measured')).strip()
            if drift_applied:
                drift_text = f"applied, DRIFT = {header.get('DRIFT')} m/s ({drift_flag})"
            elif args.drift:
                # asked for, but the pipeline did not apply a drift to this frame: the wavelengths of the arc are written
                drift_text = f'not applied, none in the product (DRIFTFLG = {drift_flag})'
                print(f'{fname}: no drift-corrected wavelengths in the product (DRIFTFLG = {drift_flag}); '
                      'the uncorrected wavelengths are written.')
            else:
                drift_text = 'not applied (--no-drift)'
            if args.type == 'sky':
                print(f'{fname}: HS has no sky fibre; the reference fibre is written (_ref).')
            elif args.type == 'sub':
                print(f'{fname}: HS has no sky fibre; nothing is subtracted, the spectrum is that of the target.')
        spec_name = 'reference fibre' if hs and args.type == 'sky' else args.type

        if not args.keep_gaps:
            keep = np.isfinite(flux)
            wave, flux, err = wave[keep], flux[keep], err[keep]

        if args.bc:
            wave_out = wave * (1.0 + BCV / c_ms)
        else:
            wave_out = wave
        # the target file keeps the name the v1.1 extractor gave it; sky and sub outputs are tagged so that they do not
        # overwrite it, and the log grid is tagged so that both grids can sit side by side. HS: _drift when the
        # wavelengths are the drift-corrected ones, so that a file without the tag is on the wavelengths of the arc
        type_tag = {'target': '', 'sky': '_ref' if hs else '_sky', 'sub': '_sub'}[args.type]
        out_fname = (f'{obj}_{BJD}_HRS_{mode}_{out_arm}' + type_tag + ('_log' if grid == 'log' else '')
                     + ('_drift' if drift_applied else '') + ('_BC' if args.bc else '') + '.dat')

        ascii.write([wave_out, flux, err], out_fname, overwrite=True, names=['WAVE', 'FLUX', 'ERR'], format='tab')

        if args.header:
            header_lines = [
                '# Object: ' + obj,
                '# Instrument: HRS',
                '# Mode: ' + str(obs_mode),
                '# Arm: ' + str(header['DETNAM']),
                '# Pipeline: HRSReduce ' + version,
                '# Spectrum: ' + spec_name + ', ' + ('linear' if grid == 'lin' else 'logarithmic') + ' wavelength grid',
                '# Units: WAVE=Angstrom (air), FLUX=counts/blaze, ERR=counts/blaze',
                '# ERR: ' + err_source,
                '# Barycentric correction (km/s): ' + str(header['BARYRV']),
                '# Barycentric correction applied: ' + str(args.bc),
                '# BJD: ' + str(BJD),
                '# -------------------------------------',
            ]
            if hs:
                header_lines.insert(-2, '# Drift correction (simultaneous ThAr): ' + drift_text)
            with open(out_fname, 'r') as f:
                content = f.read()
            with open(out_fname, 'w') as f:
                f.write('\n'.join(header_lines) + '\n')
                f.write(content)

        print(f'{fname} -> {out_fname}  ({flux.size} points, {spec_name}, {grid} grid, error from {err_source}'
              + (f', drift {drift_text}' if hs else '') + ')')

        if args.plot:
            plt.figure(figsize=(10, 5))
            plt.plot(wave_out, flux, linewidth=1)
            plt.xlabel(r'Wavelength (Å)')
            plt.ylabel('Flux (arbitrary units)')
            plt.title('Spectrum of ' + obj)
            plt.show()


if __name__ == '__main__':
    main()
