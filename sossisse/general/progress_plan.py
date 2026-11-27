#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
The SOSSISSE steps recorded for gui status pages (aperocore.progress)

The plan lists every step SOSSISSE marks, in order, so a gui can show
them as pending before they run. The step names are defined once here
and used by the markers in sossisse.general.general - a plan name and a
marker name must match for the gui to tick the step off. Each step XXXX
also has XXXX_FUNC (the function doing the work: the gui shows its code)
and XXXX_DESC (its description: None = the docstring of XXXX_FUNC).

Loops (detectors, jump chunks, traces) are templates: their items are
announced by the code when it knows them.

This module must stay light (no SOSSISSE imports) so a program can read
the plan without loading SOSSISSE.

Created on 2026-11-26

@author: cook
"""
from typing import Any, Callable, Dict, List, Optional

from aperocore import progress

# =============================================================================
# Define variables
# =============================================================================
__NAME__ = 'sossisse.general.progress_plan.py'
# Every step has three constants (see aperocore.progress.named_node):
#   XXXX       the step name (used by progress.mark / step in the code)
#   XXXX_FUNC  the dotted path of the function doing the work (the gui
#              shows its current source)
#   XXXX_DESC  a (long) description of the step - None: the gui shows the
#              docstring of XXXX_FUNC
# ---------------------------------------------------------------------------
# top level steps
LINEAR_RECON = 'Linear reconstruction'
LINEAR_RECON_FUNC = 'sossisse.general.general.linear_recon'
LINEAR_RECON_DESC = None
SPECTRAL_EXTRACTION = 'Spectral extraction'
SPECTRAL_EXTRACTION_FUNC = 'sossisse.general.general.spectral_extraction'
SPECTRAL_EXTRACTION_DESC = None
# ---------------------------------------------------------------------------
# loops (templates: one child step per item)
DETECTOR = 'Detector'
DETECTOR_FUNC = 'sossisse.general.general.run_detector_chunks'
DETECTOR_DESC = None
JUMP_CHUNK = 'Jump chunk'
JUMP_CHUNK_FUNC = 'sossisse.general.general.get_jump_chunks'
JUMP_CHUNK_DESC = None
TRACE = 'Trace'
TRACE_FUNC = 'sossisse.general.general.spectral_extraction_chunk'
TRACE_DESC = None
# ---------------------------------------------------------------------------
# merging the detectors / jump chunks
LR_MERGE = 'Merge'
LR_MERGE_FUNC = 'sossisse.general.general.merge_linear_recon'
LR_MERGE_DESC = None
SE_MERGE = 'Merge'
SE_MERGE_FUNC = 'sossisse.general.general.merge_spectral_extraction'
SE_MERGE_DESC = None
# ---------------------------------------------------------------------------
# the sections of one linear reconstruction chunk
LR_LOAD = 'Load data'
LR_LOAD_FUNC = 'sossisse.instruments.default.Instrument.load_data_with_dq'
LR_LOAD_DESC = None
LR_FLAT = 'Flat field'
LR_FLAT_FUNC = 'sossisse.instruments.default.Instrument.apply_flat_field'
LR_FLAT_DESC = None
LR_DQ = 'Data quality flags'
LR_DQ_FUNC = 'sossisse.instruments.default.Instrument.apply_dq'
LR_DQ_DESC = None
LR_BACKGROUND = 'Background'
LR_BACKGROUND_FUNC = ('sossisse.instruments.default.Instrument.'
                      'remove_background')
LR_BACKGROUND_DESC = None
LR_LOWPASS = 'Low-pass filter'
LR_LOWPASS_FUNC = 'sossisse.instruments.default.Instrument.low_pass_filter'
LR_LOWPASS_DESC = None
LR_BADPIX = 'Isolated bad pixels'
LR_BADPIX_FUNC = 'sossisse.instruments.default.Instrument.patch_isolated_bads'
LR_BADPIX_DESC = None
LR_COSMICS = 'Cosmic rays'
LR_COSMICS_FUNC = 'sossisse.instruments.default.Instrument.remove_cosmic_rays'
LR_COSMICS_DESC = None
LR_TRACE = 'Trace mask'
LR_TRACE_FUNC = 'sossisse.instruments.default.Instrument.get_trace_mask'
LR_TRACE_DESC = None
LR_MEDIAN = 'Median stack'
LR_MEDIAN_FUNC = 'sossisse.instruments.default.Instrument.create_median_stack'
LR_MEDIAN_DESC = None
LR_ONEF = '1/f correction'
LR_ONEF_FUNC = 'sossisse.instruments.default.Instrument.clean_residual_1f'
LR_ONEF_DESC = None
LR_RECENTER = 'Recentre trace'
LR_RECENTER_FUNC = ('sossisse.instruments.default.Instrument.'
                    'recenter_trace_position')
LR_RECENTER_DESC = None
LR_PCA = 'PCA'
LR_PCA_FUNC = 'sossisse.instruments.default.Instrument.fit_pca'
LR_PCA_DESC = None
LR_FIT = 'Linear model fit'
LR_FIT_FUNC = 'sossisse.instruments.default.Instrument.get_linear_coeffs'
LR_FIT_DESC = None
LR_ANALYSIS = 'Light curve analysis'
LR_ANALYSIS_FUNC = ('sossisse.instruments.default.Instrument.'
                    'add_integration_times')
LR_ANALYSIS_DESC = None
LR_WRITE = 'Write files'
LR_WRITE_FUNC = 'sossisse.instruments.default.Instrument.save_wlc_results'
LR_WRITE_DESC = None
LR_PLOTS = 'Plots and summary'
LR_PLOTS_FUNC = 'sossisse.general.plots.plot_stability'
LR_PLOTS_DESC = None
# ---------------------------------------------------------------------------
# the sections of one spectral extraction chunk
SE_SETUP = 'Load white light curve'
SE_SETUP_FUNC = 'sossisse.instruments.default.Instrument.load_wlc_results'
SE_SETUP_DESC = None
# ---------------------------------------------------------------------------
# the sections of one trace (order / detector) of a spectral extraction
SE_LOAD = 'Load trace data'
SE_LOAD_FUNC = 'sossisse.instruments.default.Instrument.load_input_spec_data'
SE_LOAD_DESC = None
SE_SED = 'SED'
SE_SED_FUNC = 'sossisse.instruments.default.Instrument.create_sed'
SE_SED_DESC = None
SE_SPECTRA = 'Spectra'
SE_SPECTRA_FUNC = ('sossisse.instruments.default.Instrument.'
                   'ratio_residual_to_trace')
SE_SPECTRA_DESC = None
SE_PLOTS = 'Plots'
SE_PLOTS_FUNC = 'sossisse.general.plots.plot_spectral_timeseries'
SE_PLOTS_DESC = None
SE_WRITE = 'Write files'
SE_WRITE_FUNC = 'sossisse.instruments.default.Instrument.save_spe_results'
SE_WRITE_DESC = None
# the section keys of one linear reconstruction chunk (in order)
LR_SECTION_KEYS = ['LR_LOAD', 'LR_FLAT', 'LR_DQ', 'LR_BACKGROUND', 'LR_LOWPASS',
                   'LR_BADPIX', 'LR_COSMICS', 'LR_TRACE', 'LR_MEDIAN',
                   'LR_ONEF', 'LR_RECENTER', 'LR_PCA', 'LR_FIT',
                   'LR_ANALYSIS', 'LR_WRITE', 'LR_PLOTS']
# the section keys of one trace of a spectral extraction (in order)
SE_TRACE_KEYS = ['SE_LOAD', 'SE_SED', 'SE_SPECTRA', 'SE_PLOTS', 'SE_WRITE']
# the section names (in order)
LR_SECTIONS = [globals()[key] for key in LR_SECTION_KEYS]
SE_TRACE_SECTIONS = [globals()[key] for key in SE_TRACE_KEYS]
# the loop item names used when there is only one detector / chunk
ONE_DETECTOR = 'single detector'
ONE_CHUNK = 'all integrations'


# =============================================================================
# Define functions
# =============================================================================
def chunk_label(suffix: str) -> str:
    """
    Get the item name of a jump chunk (from its file suffix)

    :param suffix: str, the chunk suffix (e.g. _jump001, '' = no jumps)

    :return: str, the item name
    """
    return suffix.strip('_') or ONE_CHUNK


def detector_label(detector: Any) -> str:
    """
    Get the item name of a detector

    :param detector: the detector key (None = the single detector)

    :return: str, the item name
    """
    return ONE_DETECTOR if detector is None else str(detector)


def get_plan(get: Optional[Callable[[str, Any], Any]] = None
             ) -> List[Dict[str, Any]]:
    """
    Get the SOSSISSE plan (steps in order)

    :param get: callable(key, default) or None - reads a SOSSISSE parameter
                (e.g. RUN.LINEAR_RECON) to leave out steps that will not run
                (None: every step)

    :return: list of dict, aperocore.progress plan nodes
    """
    # a plan node from the XXXX / XXXX_FUNC / XXXX_DESC constants
    def _node(key: str, *children: Dict[str, Any], loop: bool = False
              ) -> Dict[str, Any]:
        return progress.named_node(globals(), key, *children, loop=loop)

    def _enabled(key: str) -> bool:
        """
        Whether a SOSSISSE step is switched on

        :param key: str, the parameter key

        :return: bool, True if it will run
        """
        if get is None:
            return True
        return bool(get(key, True))

    plan = []
    if _enabled('RUN.LINEAR_RECON'):
        sections = [_node(key) for key in LR_SECTION_KEYS]
        chunk = _node('JUMP_CHUNK', *sections, loop=True)
        plan.append(_node('LINEAR_RECON', _node('DETECTOR', chunk,
                                                loop=True),
                          _node('LR_MERGE')))
    if _enabled('RUN.SPECTRAL_EXTRACTION'):
        trace = _node('TRACE', *[_node(key) for key in SE_TRACE_KEYS],
                      loop=True)
        chunk = _node('JUMP_CHUNK', _node('SE_SETUP'), trace, loop=True)
        plan.append(_node('SPECTRAL_EXTRACTION',
                          _node('DETECTOR', chunk, loop=True),
                          _node('SE_MERGE')))
    return plan


# =============================================================================
# End of code
# =============================================================================
