#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
# CODE NAME HERE

# CODE DESCRIPTION HERE

Created on 2024-08-13 at 11:29

@author: cook
"""
import os
import warnings
from typing import List, Optional, Tuple, Union

import numpy as np
from astropy.io import fits
from scipy.interpolate import InterpolatedUnivariateSpline as ius
from astropy.table import Table

from aperocore.core import drs_log
from sossisse.core import base
from sossisse.core import io
from sossisse.core import exceptions
from sossisse.instruments import default
from sossisse.general.datacube import DataCube

# Just to suppress the deprecation warnings from pastasoss
# TODO: Test this later (once we update pastasoss)
with warnings.catch_warnings(record=True) as _:
    import pastasoss

# =============================================================================
# Define variables
# =============================================================================
__NAME__ = 'sossisse.instruments.jwst_niriss'
__version__ = base.__version__
__date__ = base.__date__
__authors__ = base.__authors__
WLOG = drs_log.wlog


# =============================================================================
# Define functions
# =============================================================================
class JWST_NIRISS(default.Instrument):
    def __init__(self, params):
        """
        Construct the instrument class

        :param params: dict, the parameters for the instrument
        """
        # get the default parameters
        super(JWST_NIRISS, self).__init__(params)
        # set up the instrument
        self.param_override()


class JWST_NIRISS_SOSS(JWST_NIRISS):
    def __init__(self, params):
        """
        Construct the instrument class

        :param params: dict, the parameters for the instrument
        """
        # get the default parameters
        super(JWST_NIRISS_SOSS, self).__init__(params)
        # set name
        self.name = 'JWST.NIRISS.SOSS'
        # set up the instrument
        self.param_override()

    def param_override(self):
        """
        Override the parameters for this instrument
        :return:
        """
        # run the super version first, then override after
        super().param_override()

    def get_flat(self, image_shape: Tuple[int, int, int]
                 ) -> Tuple[np.ndarray, bool]:
        """
        Get the flat field
        
        :param image_shape: tuple, the shape of the image
        
        :return: tuple, 1. the flat field, 2. a boolean indicating if the flat
                 field is all ones
        """
        if self.params['GENERAL.FLATFILE'] is None:
            # flat field is a single frame
            return np.ones(image_shape), True
        else:
            # load the flat field
            flat = self.load_data(self.params['GENERAL.FLATFILE'])

            # for SOSS we cut down the flat field to the correct size
            # if it is a full frame flat
            # Question: Is this only for substrip256?
            if flat.shape == (2048, 2048):
                # cut down the flat field
                flat = flat[-256:]
            # check the shape of the flat field
            if tuple(flat.shape) != tuple(image_shape):
                emsg = 'Flat field shape does not match data frame shape'
                raise exceptions.SossisseInstException(emsg, self.name)
            # some sanity checks in flat
            flat[flat == 0] = np.nan
            flat[flat <= 0.5 * np.nanmedian(flat)] = np.nan
            flat[flat >= 1.5 * np.nanmedian(flat)] = np.nan
            # return the flat field
            return flat, False

    def get_trace_positions(self, med: Optional[np.ndarray] = None,
                            cube: Optional[DataCube] = None,
                            log: bool = True) -> np.ndarray:
        """
        Get the trace positions in a combined map
        (True where the trace is, False otherwise)

        SOSS positions come from POS_FILE orders, so the median image and
        DataCube are accepted for interface compatibility but never read.

        :param med: optional median image, unused
        :param cube: optional active DataCube, unused (no data access)
        :param log: bool, unused here
        :return: np.ndarray, the trace position map
        :raises SossisseConstantException: if the position file is missing
        """
        # med and cube are not used here
        _ = med, cube
        # get pos file name even if not set
        pos_file = self.params.get('GENERAL.POS_FILE')
        # deal with no trace pos file for prism
        if pos_file is None or not os.path.exists(pos_file):
            self.make_trace_map(med=med, cube=cube, log=log)
        # ---------------------------------------------------------------------
        # get the trace positions from the white light curve
        trace_mask1, _ = self.get_trace_pos(map2d=True, order_num=1)
        trace_mask2, _ = self.get_trace_pos(map2d=True, order_num=2)
        # combine the two trace maps
        trace_mask = trace_mask1 | trace_mask2
        # ---------------------------------------------------------------------
        # return the trace positions
        return trace_mask

    def make_trace_map(self, med: Optional[np.ndarray] = None,
                       cube: Optional[DataCube] = None, log: bool = True):
        """
        Make a trace map from the median image or cube and write to POS_FILE

        Placeholder - for now if trace map doesn't exist or is None we
        have an error

        Loic will provide a function to generate the trace map from the
        median image or cube

        :param med:
        :param cube:
        :param log:
        :return:
        """
        # currently not used
        _ = med, cube, log
        # set fucntion name
        func_name = f'{__NAME__}.{self.name}.make_trace_map()'
        # get required parameters from params
        gen_params = self.params.get('GENERAL')
        # TODO: Placeholder replace with Loic's functionality
        if not os.path.exists(gen_params['POS_FILE']):
            emsg = ('The trace position file {0} does not exist. '
                    'Please check the config file and set POS_FILE.'
                    'Function = {1}')
            eargs = [gen_params['POS_FILE'], func_name]
            raise exceptions.SossisseConstantException(emsg.format(*eargs))

        # This is what needs to be written
        tracetable = Table()
        tracetable['X'] = []
        tracetable['Y'] = []
        tracetable['WAVELENGTH'] = []
        tracetable['THROUGHPUT'] = []
        # write trace file
        tracetable.write(gen_params['POS_FILE'], overwrite=True)

    def apply_wavelength_domain(self, trace_mask: np.ndarray,
                                log: bool = True) -> np.ndarray:
        """
        Apply the wavelength domain cut down to the trace mask
        :param trace_mask:
        :return:
        """
        # don't do this if the domain is None
        if self.params['GENERAL.WLC_DOMAIN'] is None:
            return trace_mask
        # get the low and high values
        wavelow, wavehigh = self.params['GENERAL.WLC_DOMAIN']
        # print that we are cutting
        if log:
            msg = 'We cut the domain of the WLC to {0:.2f} - {1:.2f} um'
            margs = [wavelow, wavehigh]
            WLOG(self.params, 'info', msg.format(*margs))
        # get the wavegrid
        for order_num in [1, 2]:
            _wavegrid = self.get_wavegrid(order_num=order_num)
            # mask the trace map
            trace_mask[:, _wavegrid < wavelow] = False
            trace_mask[:, _wavegrid > wavehigh] = False
            # mask any nan values in the wavegrid
            trace_mask[:, ~np.isfinite(_wavegrid)] = False
        # return the trace mask
        return trace_mask

    def get_wavegrid(self, order_num: Union[int, None] = None,
                     return_xpix: bool = False, source: Optional[str] = None,
                     ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Get the wave grid for the instrument

        :param order_num: int, the order number to use (if source is pos)
        :param return_xpix: bool, if True return xpix as well as wave

        :return: np.ndarray, the wave grid
        """
        # set function name
        func_name = f'{__NAME__}.{self.name}.get_wavegrid()'
        # get x size from cube
        xsize = self.get_variable('DATA_X_SIZE', func_name)
        # deal with case where we need POS_FILE and it is not given
        if self.params['GENERAL.POS_FILE'] is None:
            emsg = (f'POS_FILE must be defined for {self.name}'
                    f'\n\tfunction = {func_name}')
            raise exceptions.SossisseInstException(emsg, self.name)
        # deal with order num not being set
        elif order_num is None:
            emsg = ('order_num must be defined when using source="pos"'
                    '\n\tfunction = {0}')
            raise exceptions.SossisseInstException(emsg.format(func_name),
                                                   self.name)
        # otherwise we use POS_FILE
        else:
            # get the trace position file
            tbl_ref = self.load_table(self.params['GENERAL.POS_FILE'],
                                      ext=order_num)
            # get the valid pixels
            valid = tbl_ref['X'] > 0
            valid &= tbl_ref['X'] < xsize - 1
            valid &= np.isfinite(np.array(tbl_ref['WAVELENGTH']))
            # mask the table by these valid positions
            tbl_ref = tbl_ref[valid]
            # sort by the x positions
            tbl_ref = tbl_ref[np.argsort(tbl_ref['X'])]
            # spline the wave grid
            spl_wave = ius(tbl_ref['X'], tbl_ref['WAVELENGTH'], ext=1, k=1)
            # push onto our wave grid
            wavevector = spl_wave(np.arange(xsize))
            # deal with zeros
            wavevector[wavevector == 0] = np.nan
            # get xpix
            xpix = np.arange(xsize)
            # deal with the overlap between order 1 and 2
            # assume all flux belongs to order 1
            # Question: Is this a good idea?
            if order_num == 2:
                # get the trace positions for order 1
                trace_mask1, _ = self.get_trace_pos(map2d=True, order_num=1)
                # get the trace positions for order 2
                trace_mask2, _ = self.get_trace_pos(map2d=True, order_num=2)
                # find the overlap between the two trace maps
                overlap = np.nansum(trace_mask1 * trace_mask2, axis=0) != 0
                # set these wave values to nan
                wavevector[overlap] = np.nan
        # return the wave grid
        if return_xpix:
            return xpix, wavevector
        else:
            return wavevector


class JWST_NIRISS_FGS(JWST_NIRISS_SOSS):
    def __init__(self, params):
        """
        Construct the instrument class

        :param params: dict, the parameters for the instrument
        """
        # get the default parameters
        super(JWST_NIRISS_FGS, self).__init__(params)
        # set name
        self.name = 'JWST.NIRISS.FGS'
        # set up the instrument
        self.param_override()

    def param_override(self):
        """
        Override the parameters for this instrument
        :return:
        """
        # run the super version first, then override after
        super().param_override()

    def get_datacube_options(self) -> dict:
        """Generate FGS uncertainty and quality arrays from science data."""
        datacube_kwargs = super().get_datacube_options()
        datacube_kwargs['synthetic_errors'] = True
        return datacube_kwargs

    def load_cube(self, n_slices: int, image_shape: List[int],
                  flag_cds: bool, force_pixel_grid: bool = False
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        # TODO(DataCube): Legacy full-array loader; DataCube now generates FGS
        # errors/DQ through get_datacube_options. Retire after caller migration.
        # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        _ = force_pixel_grid
        input_files = self.params.rget('GENERAL.FILES', required=True)
        # create the containers for the cube of science data,
        # the error cube, and the DQ cube
        cube = np.zeros([n_slices, image_shape[0], image_shape[1]])
        err = np.zeros([n_slices, image_shape[0], image_shape[1]])
        dq = np.zeros([n_slices, image_shape[0], image_shape[1]])
        # counter for the slice we are on
        n_slice = 0
        # ---------------------------------------------------------------------
        # loop around files and push them into the cube/err/dq
        # ---------------------------------------------------------------------
        for ifile, filename in enumerate(input_files):
            # load the data
            with fits.open(filename) as hdul:
                # get data from CDS format
                if flag_cds:
                    # bin the data
                    tmp_data = self.bin_cube(hdul[1].data, bin_type='Flux')
                    # convert from cds format
                    tmp_data, tmp_err, tmp_dq = self.from_cds(tmp_data)
                # otherwise get data
                else:
                    tmp_data = self.bin_cube(hdul[1].data, bin_type='Flux')
                    tmp_err = np.sqrt(np.abs(tmp_data))
                    tmp_dq = np.zeros_like(tmp_data)
                    io.log_fits_load(filename, ext=1)
            # get start and end points of cube
            start = n_slice
            end = n_slice + tmp_data.shape[0]
            # push into the cube
            cube[start:end, :, :] = tmp_data
            err[start:end, :, :] = tmp_err
            dq[start:end, :, :] = tmp_dq
            # propagate nslice
            n_slice += tmp_data.shape[0]
        # return the cube, error and DQ
        return cube, err, dq


# =============================================================================
# Start of code
# =============================================================================
# Main code here
if __name__ == "__main__":
    # ----------------------------------------------------------------------
    # print 'Hello World!'
    print("Hello World!")

# =============================================================================
# End of code
# =============================================================================
