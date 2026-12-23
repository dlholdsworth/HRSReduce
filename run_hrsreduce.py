# -*- coding: utf-8 -*-
"""
Simple usage example for HRSReduce
Loads a HRS dataset, and runs the full extraction
"""

import os.path
import hrsreduce
from hrsreduce import reduce
from hrsreduce.utils.arc_check import ARC_NIGHTS
import argparse
import re

def true_false(text):
    """Read a True/False command-line value (any case; also yes/no, 1/0)."""
    value = text.strip().lower()
    if value in ('true', 't', 'yes', 'y', '1'):
        return True
    if value in ('false', 'f', 'no', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError(f"expected True or False, got '{text}'")

def arc_name(text):
    """Read the name of a raw arc frame, e.g. H201409100012 (with or without .fits)."""
    if not re.fullmatch(r'[HR]\d{12}(\.fits)?', text):
        raise argparse.ArgumentTypeError(f"expected a raw frame such as H201409100012, got '{text}'")
    return text.removesuffix('.fits')


if __name__ == '__main__':

    parser = argparse.ArgumentParser(prog="run_hrsreduce.py",
                                     description="----------------- HRSReduce Pipeline -----------------",
                                     epilog="run_hrsreduce.py is the call script to invoke the full HRSReduce pipeline\n"
                                            "(D.L.Holdsworth). \n")
    parser.add_argument('-d', '--date', nargs='+',
                        help="Date for which to reduce data, can be many strings of CCYYMMDD, e.g., 20240101 20240102 [no comma or quotes]")
    parser.add_argument('-m','--modes', nargs='+',default ='ALL',
                        help="A list of strings with the instrument modes to reduce. Default = 'ALL', options HR MR LR HS or combinations thereof [no comma or quotes].")
    parser.add_argument('-l','--location', type=str, default='work',
                        help="Location of the data to reduce. Default = 'work', can be 'archive'")
    parser.add_argument('-c','--clean', type=true_false, default=True,
                        help="Toggle True/False to clean the intermediate files. Default True")
    parser.add_argument('-rv','--rvst', type=true_false, default=False,
                        help="Toggle True/False to run the reductions on just RV standard stars. Default False")
    parser.add_argument('-pid','--propid', type=str, default=None,
                        help="Provide a PROPID to reduce just those data. Default None")
    parser.add_argument('-t','--tilt', type=str, default='arc', choices=['arc','lfc'],
                        help="Frame the slit tilt is measured on. Default 'arc' (the night's first ThAr arc); 'lfc' uses a comb frame of the night where one is usable, otherwise the arc")
    parser.add_argument('--arc-nights', type=int, default=ARC_NIGHTS,
                        help=f"Nights searched for an arc either side of the date when the date itself has no usable one. Default {ARC_NIGHTS}. The search never crosses an intervention on the spectrograph")
    parser.add_argument('--arc', type=arc_name, nargs='+', default=[], metavar='FRAME',
                        help="Use this arc whatever its date and quality: one frame per arm, e.g. H201409100012 R201409100010. An arm without a frame is searched as usual. Needs a single mode (-m)")

    args = parser.parse_args()
    if args.arc_nights < 0:
        parser.error("--arc-nights cannot be negative")
    if args.arc and (args.modes == 'ALL' or len(args.modes) != 1 or args.modes == ['ALL']):
        parser.error("--arc needs a single mode, e.g. -m HR: an arc belongs to one mode")
    named = {name[0]: name for name in args.arc}
    if len(named) != len(args.arc):
        parser.error("--arc takes one frame per arm (H... for blue, R... for red)")
    
    nights = args.date
    modes = args.modes
    loc = args.location
    cln = args.clean
    rv = args.rvst
    propid = args.propid
    tilt = args.tilt
    arms = ['Blue','Red']
    
    if modes == 'ALL':
        modes = ["HR","MR","LR","HS"]
        
    for night in nights:
        for mode in modes:
            #Run the code for BLUE data
            exit_code = hrsreduce.reduce.main(
                night,
                mode,
                "H",
                loc,
                clean=cln,
                cal_rvst=rv,
                plot=False,
                propid=propid,
                tilt_source=tilt,
                arc_nights=args.arc_nights,
                named_arc=named.get("H")
            )
            #Run the code for RED data
            exit_code = hrsreduce.reduce.main(
                night,
                mode,
                "R",
                loc,
                clean=cln,
                cal_rvst=rv,
                plot=False,
                propid=propid,
                tilt_source=tilt,
                arc_nights=args.arc_nights,
                named_arc=named.get("R")
            )
