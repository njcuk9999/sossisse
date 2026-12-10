#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Constant definitions

Created on 2024-08-13

@author: cook
"""
from aperocore.constants import constant_functions
from aperocore.constants import custom_const_classes

from sossisse.core import base
from sossisse.core import exceptions

# =============================================================================
# Define variables
# =============================================================================
__NAME__ = 'sossisse.core.constants'
__version__ = base.__version__
__date__ = base.__date__
__authors__ = base.__authors__
# Constants definition
Const = constant_functions.Const
ConstDict = constant_functions.ConstantsDict
# custom constant classes (shared via aperocore)
MathMemoryConst = custom_const_classes.MathMemoryConst
FileObjectConst = custom_const_classes.FileObjectConst
# SOSSISSE custom constants raise SOSSISSE constant exceptions
CONST_EXCEPTION = exceptions.SossisseConstantException
CDict = ConstDict(__NAME__)


# Define the title for the yaml
CDict.title = CDict.yaml_title('SOSSISSE', setup_program='sossisse_setup.py',
                               version=__version__, date=__date__)

# =============================================================================
# Notes from adding constant
# =============================================================================
# For custom validation, use CDict.addc with const_class set to a Const subclass
# from aperocore.constants.custom_const_classes (pass
# exception=CONST_EXCEPTION); the remaining arguments match CDict.add.
# Input files use FileObjectConst (local, MAST or POGOS server sources).
#
# CDICT['KEY'] = Const('KEY', value=None, 
#                      dtype=DTYPE, dtypeio=DTYPEO,
#                      minimum=MINIMUM, maximum=MAXIMUM, length=LENGTH,
#                      options=OPTIONS, 
#                      not_none=NOT_NONE,
#                      comment=COMMENT, active=ACTIVE,
#                      modes=MODES)
#
# where:
#   KEY = the key to use in the yaml file
#   DTYPE = the type of the value (str, int, float, bool, list)
#   DTYPEI = the type of value in the list (if DTYPE = list)
#   MINIMUM = the minimum value (if DTYPE = int or float) [Default = None]
#   MAXIMUM = the maximum value (if DTYPE = int or float) [Default = None]
#   LENGTH = the length of the list (if DTYPE = list) [Default = None]
#   OPTIONS = a list of options to choose from (if not None) [Default = None]
#   NOT_NONE = whether the key is required in the yaml file [Default = False]
#   COMMENT = a comment to add to the yaml file [Default = None] if None not 
#              added to yaml file
#   ACTIVE = whether the key is active (i.e. used in the code) [Default = False]
#   MODES = a list of modes that this key is active for [Default = None]

# =============================================================================
# Define switches
# =============================================================================
cgroup = 'RUN'
CDict.add_group(cgroup,
                description='Switches to turn large parts of the code on/off',
                active=True, user=True, source=__NAME__)
# -----------------------------------------------------------------------------
# Switch for turning on/off the white light curve step
CDict.add('LINEAR_RECON', value=True, dtype=bool,
          source=__NAME__, user=True, active=True,
          group=cgroup,
          description='Switch for turning on/off the linear '
                      'reconstruction step')
# -----------------------------------------------------------------------------
# Switch for turning on/off the spectral extraction step
CDict.add('SPECTRAL_EXTRACTION', value=True, dtype=bool,
          source=__NAME__, user=True, active=True,
          group=cgroup,
          description='Switch for turning on/off the spectral '
                      'extraction')

# =============================================================================
# Definition of inputs related to the data
# =============================================================================
cgroup = 'INPUTS'
CDict.add_group(cgroup, description='Definition of inputs related to the data',
                source=__NAME__, user=True, active=True)
# -----------------------------------------------------------------------------
# Define the data directory
CDict.add('SOSSIOPATH', value=None, dtype=str, not_none=True,
          source=__NAME__, user=True, active=True,
          cmd_arg='sossiopath', group=cgroup,
          description='The data root (POGOS GLOBAL.DATA_PATH), containing projects/')
CDict.add('PROJECT_NAME', value=None, dtype=str, not_none=True, source=__NAME__,
          cmd_arg='project_name',
          user=True, active=True, group=cgroup,
          description='Project name (forwarded from POGOS GLOBAL.PROJECT_NAME). '
                      'Run data defaults to '
                      '{SOSSIOPATH}/projects/{PROJECT_NAME}/sossisse/. '
                      'Repeated runs reuse this directory.')

# define what we are running through SOSSISSE
CDict.add('DESCRIPTION', value='', dtype=str, source=__NAME__,
          user=True, active=True, group=cgroup,
          description='Description of the SOSSISSE run e.g. object name, '
                      'date of observation, is it a transit or '
                      'an eclipse etc.')
# -----------------------------------------------------------------------------
# Define the name of the object (must match the object directory name)
CDict.add('OBJECTNAME', value=None, dtype=str, not_none=True,
          source=__NAME__, user=True, active=True,
          cmd_arg='objname',
          group=cgroup,
          description='Name of the astrophysical object')
# -----------------------------------------------------------------------------
# Instrument mode i.e. JWST.NIRISS.SOSS or JWST.NIRISS.PRISM
CDict.add('INSTRUMENTMODE', value=None, dtype=str, not_none=True,
          source=__NAME__, user=True, active=True,
          options=base.INSTRUMENTS,
          cmd_arg='instmode', group=cgroup,
          description='Instrument mode e.g. one of the following: {0}'
                      ''.format('\n\t'.join(base.INSTRUMENTS)))
# -----------------------------------------------------------------------------
# A suffix to identify this setup (e.g. a specific visit)
CDict.add('SUFFIX', value='', dtype=str,
          source=__NAME__, user=True, active=True,
          group=cgroup,
          description='A suffix to identify this setup (e.g. a '
                      'specific visit)')
# -----------------------------------------------------------------------------
# Define the parameter file that seeded this run 
#     (not in yaml file: comment=None))
CDict.add('PARAM_FILE', value=None, dtype=str,
          source=__NAME__, user=False, active=False,
          cmd_arg='param_file',
          cmd_kwargs=dict(nargs='?', type=str, default=None,
                          action='store'),
          group=cgroup,
          description='The parameter yaml file to use.')
# -----------------------------------------------------------------------------
# Define the yaml name (for creating new param files only)
CDict.add('YAML_NAME', value=None, dtype=str,
          source=__NAME__, user=False, active=False,
          cmd_arg='yaml_name', group=cgroup,
          description='The name of the yaml file to create '
                      '(if not using a previous yaml file)')
# -----------------------------------------------------------------------------
# Special splash
CDict.add('SSPLASH', value=False, dtype=bool,
          source=__NAME__, user=False, active=False, group=cgroup,
          description='Special splash screen for this run')

# =============================================================================
# Definition of general inputs
# =============================================================================
cgroup = 'GENERAL'
CDict.add_group(cgroup, description='Definition of general inputs',
                source=__NAME__, user=True, active=True)
# -----------------------------------------------------------------------------
# Raw files (rateints) - format / sources described by FileObjectConst
fdesc = ('The science files (normally rateints) to extract. PATHS.RAWPATH '
         'defaults to {SOSSIOPATH}/projects/{PROJECT_NAME}/sossisse/inputs/. '
         'When POGOS runs a pre-extraction step (e.g. TSOVORE) first, these '
         'are replaced by that step\'s outputs and are not downloaded.')
CDict.addc('FILES', value=None, dtype=list, dtypei=str, not_none=False,
           source=__NAME__, user=True, active=True, group=cgroup,
           description=fdesc, const_class=FileObjectConst,
           exception=CONST_EXCEPTION, path_key='PATHS.RAWPATH',
           product='rateints')
# -----------------------------------------------------------------------------
# The common prefix based on the raw files
CDict.add('PREFIX', value=None, dtype=str, not_none=False,
          source=__NAME__, user=False, active=False, group=cgroup,
          description='The common prefix based on the raw files (set in code)')
# -----------------------------------------------------------------------------
# background file --> leave as None if there is no background available for
#                     the mode - if empty DO_BACKGROUND is set to False
#                     regardless of its value
CDict.addc('BKGFILE', value=None, dtype=str,
           source=__NAME__, user=True, active=True, group=cgroup,
           description='Background model file. Leave empty if there is no '
                       'background for this mode (DO_BACKGROUND is then set '
                       'to False regardless of its value).',
           const_class=FileObjectConst, exception=CONST_EXCEPTION,
           path_key='PATHS.CALIBPATH',
           example='model_background256.fits')
# -----------------------------------------------------------------------------
# background correction remains independently switchable when a file exists
CDict.add('DO_BACKGROUND', value=False, dtype=bool, tex_arg=True,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='Enable the configured BKGFILE correction. Disable to '
                      'retain uncorrected input products even when BKGFILE '
                      'is set.')
# -----------------------------------------------------------------------------
# flat field file --> leave as None if there is no flat field available
#                     for the mode
CDict.addc('FLATFILE', value=None, dtype=str,
           source=__NAME__, user=True, active=True, group=cgroup,
           description='Flat field file. Leave empty if there is no flat '
                       'field for this mode.',
           const_class=FileObjectConst, exception=CONST_EXCEPTION,
           path_key='PATHS.CALIBPATH',
           example='jwst_niriss_flat_0275.fits')
# -----------------------------------------------------------------------------
CDict.add('APPLY_FLAT_FIELD', value=True, dtype=bool, tex_arg=True,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='Apply flat-field correction when FLATFILE is set.',
          long_description=('When true, each integration is divided by the '
                            'configured FLATFILE and its uncertainties are '
                            'updated. Disable to keep the uncorrected input '
                            'products even when a flat file is available.'))
# -----------------------------------------------------------------------------
# trace position file
CDict.addc('POS_FILE', value=None, dtype=str,
           source=__NAME__, user=True, active=True, group=cgroup,
           description='Trace position file. Leave empty to create a '
                       'pos_file.fits from the data.',
           const_class=FileObjectConst, exception=CONST_EXCEPTION,
           path_key='PATHS.CALIBPATH',
           example='SOSS_ref_trace_table_SUBSTRIP256.fits')
# -----------------------------------------------------------------------------
# wavelength calibration: the product says which reader is used
#   x1dints / x1d -> ext1d reader, fits -> fits reader, hdf5 -> hdf5 reader
WAVE_PRODUCT_READERS = dict(x1dints='ext1d', x1d='ext1d', fits='fits',
                            hdf5='hdf5')
CDict.addc('WAVE_FILE', value=None, dtype=str, source=__NAME__, user=True,
           active=True, group=cgroup, const_class=FileObjectConst,
           exception=CONST_EXCEPTION, path_key='PATHS.CALIBPATH',
           allow_list=True, product='x1dints',
           product_options=list(WAVE_PRODUCT_READERS),
           description='Wavelength calibration file(s), with product-specific '
                       'reader selection.',
           long_description=('The product selects the reader: x1dints or x1d '
                             'for JWST extracted products, or fits/hdf5 for '
                             'custom wavelength tables. Single-detector modes '
                             'use one file. NIRSpec requires one file per '
                             'selected detector; detect NRS1/NRS2 from the '
                             'DETECTOR header or filename. For MAST inputs '
                             'with an empty filelist, use match filters such '
                             'as [seg001] or [seg001, nrs1].'))


def wave_file_reader(params) -> str:
    """
    The reader for GENERAL.WAVE_FILE (from its product)

    :param params: ParamDict containing GENERAL.WAVE_FILE
    :return: str, one of ext1d, fits, hdf5
    """
    product = custom_const_classes.get_file_product(
        params, 'GENERAL.WAVE_FILE', default='x1dints')
    if product not in WAVE_PRODUCT_READERS:
        emsg = ('GENERAL.WAVE_FILE product must be one of {0} (got {1})')
        eargs = [list(WAVE_PRODUCT_READERS), product]
        raise CONST_EXCEPTION(emsg.format(*eargs))
    return WAVE_PRODUCT_READERS[product]


# -----------------------------------------------------------------------------
# Use temporary files (False we overwrite the files for a fresh start even
#   if they exist on disk)
CDict.add('USE_TEMPORARY', value=False, dtype=bool,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='Use temporary files (False we overwrite the files '
                      '\nfor a fresh start even if they exist on disk)')
CDict.add('MAX_INTEGRATIONS', value=1000, dtype=int, minimum=1,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='Maximum integrations per normalized FITS product '
                      'and DataCube read. Working products are always '
                      'written; USE_TEMPORARY controls reuse. '
                      'Must be a positive integer.')
# Keep the original YAML type until validation (bool is not a float budget).
CDict.addc('MAX_MATH_MEMORY_GB', value=8.0, dtype=float, source=__NAME__,
           user=True, active=True, group=cgroup, const_class=MathMemoryConst,
           exception=CONST_EXCEPTION,
           description='DataCube math memory budget in GiB; not a hard '
                       'process RSS limit.',
           long_description=('Positive finite memory budget in GiB (1024**3 '
                             'bytes), not gigabits. It includes final output, '
                             'input tiles, and conservative reduction/FITS '
                             'workspace. Exact reductions raise MemoryError '
                             'when one complete reduced domain cannot fit.'))
# -----------------------------------------------------------------------------
# Save results at the end
CDict.add('SAVE_RESULTS', value=True, dtype=bool,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='Write SOSSISSE products to disk after extraction.')
# -----------------------------------------------------------------------------
# Define which orders to use e.g.
# - 1
# - 2
CDict.add('TRACES', value=None, dtype=list, dtypei=int,
          source=__NAME__, user=True, active=True, group=cgroup,
          tex_arg=True,
          description='Trace identifiers to extract, such as [1] or [1, 2].',
          long_description=('For NIRISS SOSS these are diffraction orders; '
                            'for NIRSpec they are detectors, where 1=NRS1 and '
                            '2=NRS2. NIRSpec None selects the supplied '
                            'detectors. Other instruments use None for the '
                            'single unnumbered trace. Missing requested '
                            'detectors are errors.'))

# -----------------------------------------------------------------------------
# wavelength domain for the white light curve
#   For SOSS if this is defined we only get order 1
CDict.add('WLC_DOMAIN', value=None, dtype=list, dtypei=float, length=2,
          source=__NAME__, user=True, active=True, group=cgroup, tex_arg = True,
          description='wavelength domain for the white light curve '
                      'e.g. \n - 1.2 \n - 1.6')

# =============================================================================
# Definition of paths (normally created at run time but can be overridden)
# =============================================================================
cgroup = 'PATHS'
CDict.add_group(cgroup, description='Definition of paths (normally created '
                                    'at run time but can be overridden)',
                source=__NAME__, user=True, active=True)
# -----------------------------------------------------------------------------
# the calibration path is where we store all calibration files
CDict.add('CALIBPATH', value=None, dtype=str,
          source=__NAME__, active=False, user=False, group=cgroup,
          description='The calibration path is where we store all '
                      'calibration files')
# -----------------------------------------------------------------------------
# the path to the yaml file backups
CDict.add('YAMLPATH', value=None, dtype=str,
          source=__NAME__, active=False, user=False, group=cgroup,
          description='The path to the yaml file backups')
# -----------------------------------------------------------------------------
# the raw path is where we store all the raw data
CDict.add('RAWPATH', value=None, dtype=str,
          source=__NAME__, active=False, user=False, group=cgroup,
          description='The raw path is where we store all the raw data')
# -----------------------------------------------------------------------------
# the object path is where we store all the object data
CDict.add('RUN_PATH', value=None, dtype=str,
          source=__NAME__, active=False, user=False, group=cgroup,
          description='The SOSSISSE module root, defaulting to '
                      '{SOSSIOPATH}/projects/{PROJECT_NAME}/sossisse/')
# -----------------------------------------------------------------------------
# the temp path is where we store temporary versions of the raw data
CDict.add('TEMP_PATH', value=None, dtype=str,
          source=__NAME__, active=False, user=False, group=cgroup,
          description='The temp path is where we store temporary '
                      'versions of the raw data')
# -----------------------------------------------------------------------------
# the plot path
CDict.add('PLOT_PATH', value=None, dtype=str,
          source=__NAME__, active=False, user=False, group=cgroup,
          description='Directory where SOSSISSE writes diagnostic plots.')
# -----------------------------------------------------------------------------
# other data is stored in this path
CDict.add('OTHER_PATH', value=None, dtype=str,
          source=__NAME__, active=False, user=False, group=cgroup,
          description='Other data is stored in this path')
# -----------------------------------------------------------------------------
# the out path
CDict.add('OUT_PATH', value=None, dtype=str,
          source=__NAME__, active=False, user=False, group=cgroup,
          description='The SOSSISSE final products path')

# =============================================================================
# Definition of inputs related to plots
# =============================================================================
cgroup = 'PLOTS'
CDict.add_group(cgroup, description='Definition of inputs related to plots',
                source=__NAME__, user=True, active=True)
# -----------------------------------------------------------------------------
# user show plots
CDict.add('USER_SHOW', value=[], dtype=list, dtypei=str,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='if you want to see the plots at the end of the '
                      'code, add your login here. \nThis should be the '
                      'string as returned by "os.getlogin()" or use '
                      'PLOTS.SHOW to always show plots')
# -----------------------------------------------------------------------------
# Or you can use the following to always show plots regardless of the username
CDict.add('SHOW', value=False, dtype=bool,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='Or you can use the following to always show '
                      'plots regardless of the username')
# -----------------------------------------------------------------------------
# output(s) type of figure
CDict.add('FIGURE_TYPES', value=['png', 'pdf'], dtype=list, dtypei=str,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='File formats written for SOSSISSE figures, such as png and pdf.')

# =============================================================================
# Definition for white light curve
# =============================================================================
cgroup = 'WLC'
CDict.add_group(cgroup, description='Definition for white light curve',
                source=__NAME__, user=True, active=True)

# =============================================================================
# Definition of inputs related to the position within data cube timeseries
# =============================================================================
cgroup = 'WLC.INPUTS'
CDict.add_group(cgroup,
                description='Definition of inputs related to the position '
                            'within data cube timeseries',
                source=__NAME__, user=True, active=True)

# -----------------------------------------------------------------------------
CDict.add('APPLY_DQ_FLAGS', value=True, dtype=bool, source=__NAME__,
          user=True, active=True, group=cgroup, tex_arg=True,
          description='Apply the configured data-quality masking rules.')
# -----------------------------------------------------------------------------
CDict.add('DQ_METHOD', value='both', dtype=str,
          options=['per integration', 'across timeseries', 'both'],
          source=__NAME__, user=True, active=True, tex_arg=True, group=cgroup,
          description='DQ masking mode: per integration, across timeseries, '
                      'or both.',
          long_description=('"per integration" masks individual samples not '
                            'in VALID_DQ. "across timeseries" masks a pixel '
                            'in every integration when its bad fraction '
                            'exceeds DQ_THRESHOLD. "both" applies both '
                            'rules to the active DataCube or jump chunk.'))
# -----------------------------------------------------------------------------
# Accepted exact DQ values, not bit flags; limits apply to the active jump.
CDict.add('VALID_DQ', value=[0, 2], dtype=list, dtypei=int, minimum=0,
           source=__NAME__, user=True, active=True, tex_arg=True, group=cgroup,
           description='List of accepted exact DQ values, not bit flags; '
                       'default [0, 2]. Each integration is accepted when '
                       'its DQ equals ANY listed value. Unlisted values '
                       '(including NaN/inf) are bad; DQ_METHOD determines '
                       'how bad samples are masked.')
CDict.add('DQ_THRESHOLD', value=0.1, dtype=float, minimum=0, maximum=1,
           source=__NAME__, user=True, active=True, tex_arg=True, group=cgroup,
           description='Maximum bad-integration fraction allowed before a '
                       'pixel is masked across the timeseries.',
           long_description=('DQ_THRESHOLD is the fraction of integrations '
                             'with values outside VALID_DQ. Pixels exceeding '
                             'it are masked in every integration; equality '
                             'passes. The value applies to "across timeseries" '
                             'and "both"; 0 rejects any bad integration and '
                             '1 permits the entire timeseries.'))
# -----------------------------------------------------------------------------
# Integrations used to construct a model PSF.
#     This should be a list of [start, end] lists
#     These should be out-of-transit (if any) and without flares.
#     If you observed constantly a variable object (brown dwarf, phase curve),
#     you should enter the first to last as frame IDs, except significant
#     flares.
#     Note that on a first pass of data reduction, you may not know the
#     optimal parameters. You can enter a guess and fine-tune in a second step.
#     As a starting point, BASELINE_INTS can be [0, NINTS-1] where NINTS can
#     be found in your fits header.
#     Note the 1st frame is zero (pythonic numbering)
#     Note that leaving this blank sets the baseline from 0 to NINTS-1
#     E.g.
#         BASELINE_INTS:
#               - [0, 89]
#               - [111, 230]
CDict.add('BASELINE_INTS', value=None, dtype=list, dtypei=list,
          source=__NAME__, user=True, active=True, not_none=False,
          group=cgroup, tex_arg = True,
          description='Zero-based integration ranges used to construct the '
                      'model PSF, as [[start, end], ...].',
          long_description=('Choose quiet, preferably out-of-transit ranges '
                            'without flares. For continuously variable '
                            'objects, use the full range except significant '
                            'flares. A first pass may use [0, NINTS-1], then '
                            'be refined. None uses the full timeseries. '
                            'Example: [[0, 89], [111, 230]].'))
# -----------------------------------------------------------------------------
# Integrations flagged as a jump in the data.
CDict.add('JUMP_INTS', value=None, dtype=list, dtypei=int,
          source=__NAME__, user=True, active=True, not_none=False,
          group=cgroup, tex_arg = True,
          description='Integrations flagged as a jump in the data. '
                      'Each zero-based index is the last binned integration '
                      'of a chunk. Chunks are analysed separately for each '
                      'selected detector and merged along the time axis.')
# -----------------------------------------------------------------------------
# used to reject bits of domain from the analysis
# you can reject frames 0-600 with the values
#
# reject domain:
# - [0, 600]
CDict.add('REJECT_DOMAIN', value=None, dtype=list, dtypei=list,
          source=__NAME__, user=True, active=True, group=cgroup, tex_arg = True,
          description='Used to reject bits of domain from the '
                      'analysis e.g. \n - [0, 600] '
                      '\n\n if you want to reject two bits of '
                      'domain, 0-600 and 3000-3200 just use '
                      '\n - [0, 600] \n - [3000, 3200]')

# -----------------------------------------------------------------------------
# If PRISM data or saturated, you can perform a CDS between these two readouts
# cds_id:
CDict.add('CDS_IDS', value=None, dtype=list, dtypei=int,
          source=__NAME__, user=True, active=True, group=cgroup, tex_arg = True,
          description='If PRISM data or saturated, you can perform '
                      'a CDS between these two readouts e.g. '
                      '\n - 0 # first \n - 2 # last')
# -----------------------------------------------------------------------------
# If input is a CDS file you must define the read out noise
CDict.add('CDS_RON', value=None, dtype=float, minimum=0.0, tex_arg = True,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='If input is a CDS file you must define the '
                      'read out noise')
# -----------------------------------------------------------------------------
# define the area around which we will optimize the background
#   this should be a length 4 list (x start, x end, y start, y end)
CDict.add('BACKGROUND_GLITCH_BOX', value=None,
          dtype=list, dtypei=int, length=4, tex_arg = True,
          source=__NAME__, user=True, active=True, group=cgroup,
          modes='JWST.NIRISS.SOSS',
          description='define the area around which we will '
                      'optimize the background '
                      '\nThis should be a length 4 list '
                      '(x start, x end, y start, y end)')
# -----------------------------------------------------------------------------
# define the area around which the background will be optimized
#    should be a list (start, end, step)
CDict.add('BACKGROUND_SHIFTS', value=None, dtype=list, tex_arg = True,
          dtypei=float, length=3,
          source=__NAME__, user=True, active=True, group=cgroup,
          modes='JWST.NIRISS.SOSS',
          description='define the area around which the background '
                      'will be optimized'
                      '\n   should be a list (start, end, step)')
# =============================================================================
# Definition of inputs to the linear model
# =============================================================================
cgroup = 'WLC.LMODEL'
CDict.add_group(cgroup, description='Definition of inputs to the linear model',
                source=__NAME__, user=True, active=True)
# -----------------------------------------------------------------------------
# fit the dx -- along the dispersion
CDict.add('FIT_DX', value=True, dtype=bool, tex_arg = True,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='fit the dx -- along the dispersion')

# -----------------------------------------------------------------------------
# fit the dy -- along the cross-dispersion
CDict.add('FIT_DY', value=True, dtype=bool, tex_arg = True,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='fit the dy -- along the cross-dispersion')
# -----------------------------------------------------------------------------
# fit the rotation in the linear reconstruction of the trace
CDict.add('FIT_ROTATION', value=True, dtype=bool, tex_arg = True,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='fit the rotation in the linear '
                      'reconstruction of the trace')
# -----------------------------------------------------------------------------
# fit the zero point offset in the linear model for the trace
#  Formally zero_point_offset
CDict.add('FIT_ZERO_POINT_OFFSET', value=True, dtype=bool, tex_arg = True,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='fit the zero point offset in the linear '
                      'model for the trace')
# -----------------------------------------------------------------------------
# fit the 2nd derivative in y, good to find glitches!
#  Formally ddy
CDict.add('FIT_DDY', value=True, dtype=bool, tex_arg = True,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='fit the 2nd derivative in y, good to find '
                      'glitches!')
# -----------------------------------------------------------------------------
# fit with a PCA
CDict.add('FIT_PCA', value=False, dtype=bool, tex_arg = True,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='Include principal-component terms in the linear model.')
# -----------------------------------------------------------------------------
# Number of PCA components to use
#  Formally n_pca
CDict.add('FIT_N_PCA', value=0, dtype=int, minimum=0, tex_arg = True,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='Number of PCA components to use')
# -----------------------------------------------------------------------------
# Bin the input data cube in time
# formally time_bin
CDict.add('DATA_BIN_TIME', value=False, dtype=bool,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='Bin the input data cube in time')

# =============================================================================
# Definition of inputs related to handling of the data within each frame
# =============================================================================
cgroup = 'WLC.GENERAL'
CDict.add_group(cgroup, source=__NAME__, user=True, active=True,
                description='Definition of inputs related to handling of '
                            'the data within each frame')
# -----------------------------------------------------------------------------
CDict.add('LOW_PASS_FILTER', value=True, dtype=bool, tex_arg=True,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='Apply the column low-pass filter correction.')
# -----------------------------------------------------------------------------
# whether to patch isolated bad pixels
CDict.add('PATCH_ISOLATED_BADS', value=True, dtype=bool, tex_arg = True,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='whether to patch isolated bad pixels')
# -----------------------------------------------------------------------------
# size of the patch isolated bad pixel stamps (should be odd)
CDict.add('PATCH_IBADS_SSIZE', value=5, dtype=int, tex_arg = True,
          source=__NAME__, user=False, active=True, group=cgroup,
          description='size of the patch isolated bad pixel stamps '
          '(should be odd)')
# -----------------------------------------------------------------------------
# whether to remove cosmic rays
CDict.add('REMOVE_COSMIC_RAYS', value=True, dtype=bool, tex_arg = True,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='whether to remove cosmic rays')
# -----------------------------------------------------------------------------
# sigma to flag cosmic rays at (away from the mean)
CDict.add('COSMIC_RAY_SIGMA', value=5, dtype=float, minimum=0, tex_arg = True,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='sigma to flag cosmic rays at (away from the '
                      'mean)')
# -----------------------------------------------------------------------------
CDict.add('APPLY_1F_CORR', value=True, dtype=bool, tex_arg=True,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='Apply the configured residual 1/f correction.',
          long_description=('When true, clean_residual_1f subtracts the '
                            'configured column correction after median-stack '
                            'construction. Disable to retain the uncorrected '
                            'working products.'))
# -----------------------------------------------------------------------------
# median of baseline values for reference trace construction.
# If set to false, then we have the median of the entire timeseries
# Formally ootmed
CDict.add('MEDIAN_BASELINE', value=True, dtype=bool, tex_arg = True,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='median baseline values for reference '
                      'trace construction. If set to false, then we '
                      'have the median of the entire timeseries')
# -----------------------------------------------------------------------------
# The number of pixels in the x direction to offset the trace by
CDict.add('X_TRACE_OFFSET', value=0, dtype=int, tex_arg = True,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='The number of pixels in the x direction to '
                      'offset the trace by')
# -----------------------------------------------------------------------------
# The number of pixels in the y direction to offset the trace by
CDict.add('Y_TRACE_OFFSET', value=0, dtype=int, tex_arg = True,
          source=__NAME__, user=True, active=True, group=cgroup,
          description='The number of pixels in the y direction to '
                      'offset the trace by')
# -----------------------------------------------------------------------------
# Set the range of dys to scan over number of -nbypix/trace_y_scale to
#     +nbyix/trace_y_scale
CDict.add('TRACE_Y_SCALE', value=None, dtype=int, tex_arg = True,
          source=__NAME__, user=True, active=True, group=cgroup,
          modes='JWST.NIRISS.SOSS',
          description='Set the range of dys to scan over number of '
                      '-nbypix/trace_y_scale to +nbypix/tace_y_scale')
# -----------------------------------------------------------------------------
# Set the range of dys to scan over number of -nbxpix/trace_x_scale to
#     +nbxpix/trace_x_scale
CDict.add('TRACE_X_SCALE', value=None, dtype=int, tex_arg = True,
          source=__NAME__, user=True, active=True, group=cgroup,
          modes='JWST.NIRISS.SOSS',
          description='Set the range of dys to scan over number of '
                      '-nbxpix/trace_x_scale to +nbxpix/trace_x_scale')
# -----------------------------------------------------------------------------
# Whether to recenter the trace position
CDict.add('RECENTER_TRACE_POSITION', value=True, dtype=bool, tex_arg = True,
          source=__NAME__, user=True, active=True, group=cgroup,
          modes='JWST.NIRISS.SOSS, JWST.NIRISS.FGS',
          description='Whether to recenter the trace position')
# -----------------------------------------------------------------------------
# Whether to fit a per pixel baseline correction
# CDict.add('PER_PIXEL_BASELINE_CORRECTION', value=True, dtype=bool,
#           tex_arg = True,
#           source=__NAME__, user=True, active=True, group=cgroup,
#           description='Whether to fit a per pixel baseline correction')
# -----------------------------------------------------------------------------
# out of transit polynomial level correction
CDict.add('TRANSIT_BASELINE_POLYORD', value=2, dtype=int, minimum=0,
          tex_arg=True, source=__NAME__, user=True, active=True, group=cgroup,
          description='out of transit polynomial level correction')
# -----------------------------------------------------------------------------
# out-of-trace baseline polynomial order
CDict.add('TRACE_BASELINE_POLYORD', value=2, dtype=int, minimum=0,
          tex_arg=True, source=__NAME__, user=True, active=True, group=cgroup,
          description='out-of-trace baseline polynomial order')
# -----------------------------------------------------------------------------
# degree of the polynomial for the 1/f correction
# degree_1f_corr = 0 -> just a constant through the 256 pix spatial
# degree_1f_corr = 1 -> slope ... and so on
CDict.add('DEGREE_1F_CORR', value=0, dtype=int, minimum=0,
          tex_arg=True, source=__NAME__, user=True, active=True, group=cgroup,
          description='degree of the polynomial for the 1/f correction'
                      '\n0 = just a constant through the pix spatial '
                      '\n1 = slope ... and so on')
# -----------------------------------------------------------------------------
# Trace extraction width. Set to 0 to use the full image
CDict.add('LINRECON_TRACE_WIDTH', value=40, dtype=int, minimum=0,
          tex_arg=True, source=__NAME__, user=True, active=True, group=cgroup,
          description='Trace extraction width. Set to 0 to use the '
                      'full image. Should be equal or smaller than '
                      'TRACE_WIDTH_MASKING.')
# -----------------------------------------------------------------------------
# define the width for masking the white light curve trace
CDict.add('TRACE_WIDTH_MASKING', value=40, dtype=int, minimum=0,
          tex_arg=True, source=__NAME__, user=True, active=True, group=cgroup,
          description='define the width for masking the white light '
                      'curve trace')
# =============================================================================
# Definition of inputs to the linear model plots
# =============================================================================
cgroup = 'WLC.PLOT'
# -----------------------------------------------------------------------------
# define the vmin and vmax values for the background plot 
#    (depends on BACKGROUND_VLIM_TYPE)
CDict.add('BACKGROUND_VLIM', value=[1, 70], dtype=list, dtypei=float,
          length=2, source=__NAME__, user=False, active=True, group=cgroup,
          description='define the vmin and vmax values for the '
                      'background plot (depends on BACKGROUND_VLIM_TYPE)')
# define the type of the vmin and vmax values for the background plot
CDict.add('BACKGROUND_VLIM_TYPE', value='percentile', dtype=str,
          options=['percentile', 'absolute'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the type of the vmin and vmax values for the '
                      'background plot')
# define the ds9 style stretch for the background plot
CDict.add('BACKGROUND_STRETCH', value='linear', dtype=str,
          options=['base', 'linear', 'sqrt', 'log', 'hist', 'power'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the ds9 style stretch for the background plot')
# define the ds9 style interval for the background plot
CDict.add('BACKGROUND_INTERVAL', value='zscale', dtype=str,
          options=['base', 'zscale', 'minmax'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the ds9 style interval for the background plot')

# -----------------------------------------------------------------------------
# define the vmin and vmax values for the lowpass plot
#    (depends on LOWPASS_VLIM_TYPE)
CDict.add('LOWPASS_VLIM', value=[1, 70], dtype=list, dtypei=float,
          length=2, source=__NAME__, user=False, active=True, group=cgroup,
          description='define the vmin and vmax values for the '
                      'lowpass plot (depends on LOWPASS_VLIM_TYPE)')
# define the type of the vmin and vmax values for the lowpass plot
CDict.add('LOWPASS_VLIM_TYPE', value='percentile', dtype=str,
          options=['percentile', 'absolute'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the type of the vmin and vmax values for the '
                      'lowpass plot')
# define the ds9 style stretch for the low pass plot
CDict.add('LOWPASS_STRETCH', value='linear', dtype=str,
          options=['base', 'linear', 'sqrt', 'log', 'hist', 'power'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the ds9 style stretch for the low pass plot')
# define the ds9 style interval for the low pass plot
CDict.add('LOWPASS_INTERVAL', value='zscale', dtype=str,
          options=['base', 'zscale', 'minmax'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the ds9 style interval for the low pass plot')    
# -----------------------------------------------------------------------------
# define the vmin and vmax values for the flat plot
CDict.add('FLAT_VLIM', value=[1, 99], dtype=list, dtypei=float,
          length=2, source=__NAME__, user=False, active=True, group=cgroup,
          description='define the vmin and vmax values for the flat plot')
# define the type of the vmin and vmax values for the flat plot
CDict.add('FLAT_VLIM_TYPE', value='percentile', dtype=str,
          options=['percentile', 'absolute'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the type of the vmin and vmax values for the '
                      'flat plot')
# define the ds9 style stretch for the flat plot
CDict.add('FLAT_STRETCH', value='log', dtype=str,
          options=['base', 'linear', 'sqrt', 'log', 'hist', 'power'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the ds9 style stretch for the flat plot')
# define the ds9 style interval for the flat plot
CDict.add('FLAT_INTERVAL', value='zscale', dtype=str,
          options=['base', 'zscale', 'minmax'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the ds9 style interval for the flat plot')
# -----------------------------------------------------------------------------
# Define the vmin and vmax for displaying a normal frame
CDict.add('FRAME_VLIM', value=[0, 100], dtype=list,
          dtypei=float, length=2, source=__NAME__, user=False,
          active=True, group=cgroup,
          description='define the vmin and vmax for displaying a normal frame')
# Define the type of the vmin and vmax values for the frame plot
CDict.add('FRAME_VLIM_TYPE', value='percentile', dtype=str,
          options=['percentile', 'absolute'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the type of the vmin and vmax values for the '
                      'frame plot')
# Define the ds9 style stretch for the frame plot
CDict.add('FRAME_STRETCH', value='log', dtype=str,
          options=['base', 'linear', 'sqrt', 'log', 'hist', 'power'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the ds9 style stretch for the frame plot')
# Define the ds9 style interval for the frame plot
CDict.add('FRAME_INTERVAL', value='zscale', dtype=str,  
          options=['base', 'zscale', 'minmax'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the ds9 style interval for the frame plot')
# -----------------------------------------------------------------------------
# Define the vmin and vmax for the gradient plot
CDict.add('GRADIENT_VLIM', value=[5, 95],
            dtype=list, dtypei=float, length=2,
            source=__NAME__, user=False, active=True, group=cgroup,
            description='define the vmin and vmax for the gradient plot')
# Define the type of the vmin and vmax values for the gradient plot
CDict.add('GRADIENT_VLIM_TYPE', value='percentile', dtype=str,
          options=['percentile', 'absolute'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the type of the vmin and vmax values for the '
                      'gradient plot')
# Define the ds9 style stretch for the gradient plot
CDict.add('GRADIENT_STRETCH', value='linear', dtype=str,
          options=['base', 'linear', 'sqrt', 'log', 'hist', 'power'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the ds9 style stretch for the gradient plot')
# Define the ds9 style interval for the gradient plot
CDict.add('GRADIENT_INTERVAL', value='zscale', dtype=str,
          options=['base', 'zscale', 'minmax'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the ds9 style interval for the gradient plot')
# -----------------------------------------------------------------------------
# Define the vmin and vmax for the subtract 1/f comparison plot
CDict.add('SUB1F_COMP_VLIM', value=[1, 70],
          dtype=list, dtypei=float, length=2,
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the vmin and vmax for the subtract 1/f '
                      'comparison plot')
# Define the type of the vmin and vmax values for the subtract 1/f
# comparison plot
CDict.add('SUB1F_COMP_VLIM_TYPE', value='percentile', dtype=str,
          options=['percentile', 'absolute'],
            source=__NAME__, user=False, active=True, group=cgroup,
            description='define the type of the vmin and vmax values for the '
                        'subtract 1/f comparison plot')
# Define the ds9 style stretch for the subtract 1/f comparison plot
CDict.add('SUB1F_COMP_STRETCH', value='linear', dtype=str,
          options=['base', 'linear', 'sqrt', 'log', 'hist', 'power'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the ds9 style stretch for the subtract 1/f '
                      'comparison plot')
# Define the ds9 style interval for the subtract 1/f comparison plot
CDict.add('SUB1F_COMP_INTERVAL', value='zscale', dtype=str,
          options=['base', 'zscale', 'minmax'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the ds9 style interval for the subtract 1/f '
                      'comparison plot')

# =============================================================================
# Definition for spectral extraction
# =============================================================================
cgroup = 'SPEC_EXT'
CDict.add_group(cgroup, description='Definition for white light curve',
                source=__NAME__, user=True, active=True)
# -----------------------------------------------------------------------------
# do remove trend from out-of-transit
# CDict.add('REMOVE_TREND', value=True, dtype=bool,tex_arg=True,
#           source=__NAME__, user=True, active=True, group=cgroup,
#           description='remove trend from out-of-transit')


# =============================================================================
# Definition for spectral extraction
# =============================================================================
cgroup = 'SPEC_PLOT'
CDict.add_group(cgroup, description='Definition for white light curve',
                source=__NAME__, user=True, active=True)
# Define the vmin and vmax for displaying a normal frame
CDict.add('FRAME_VLIM', value=[0.98, 1.005], dtype=list,
          dtypei=float, length=2, source=__NAME__, user=False,
          active=True, group=cgroup,
          description='define the vmin and vmax for displaying a normal frame')
# Define the type of the vmin and vmax values for the frame plot
CDict.add('FRAME_VLIM_TYPE', value='absolute', dtype=str,
          options=['percentile', 'absolute'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the type of the vmin and vmax values for the '
                      'frame plot')
# Define the ds9 style stretch for the frame plot
CDict.add('FRAME_STRETCH', value='linear', dtype=str,
          options=['base', 'linear', 'sqrt', 'log', 'hist', 'power'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the ds9 style stretch for the frame plot')
# Define the ds9 style interval for the frame plot
CDict.add('FRAME_INTERVAL', value='minmax', dtype=str,
          options=['base', 'zscale', 'minmax'],
          source=__NAME__, user=False, active=True, group=cgroup,
          description='define the ds9 style interval for the frame plot')

# =============================================================================
# Start of code
# =============================================================================
if __name__ == "__main__":
    # print hello world
    print('Hello World')

# =============================================================================
# End of code
# =============================================================================
