#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Maximum bad-DQ fractions, sample masks and staged persistence."""

from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy.io import fits
from astropy.io.fits.hdu.image import Section
import yaml

from aperocore.constants import load_functions
from sossisse.core import base
from sossisse.core import constants
from sossisse.core import const_funcs
from sossisse.core import exceptions
from sossisse.general import plots
from sossisse.instruments import default as default_instrument
from test_datacube_fits import collect
from test_datacube_loader import make_loader


# =============================================================================
# Define variables
# =============================================================================
__NAME__ = 'tests.test_datacube_dq'
__version__ = base.__version__
__date__ = base.__date__
__authors__ = base.__authors__


# =============================================================================
# Define classes
# =============================================================================


# =============================================================================
# Define functions
# =============================================================================
def make_dq_case(tmp_path, monkeypatch, limit=2, selection=None):
    """Write unequal segments exposing selection-wide DQ decisions."""
    instrument, _ = make_loader(tmp_path, monkeypatch, limit=limit)
    science = np.arange(48.).reshape(6, 2, 4)
    error = np.full(science.shape, 8.)
    quality = np.zeros_like(science)
    quality[:, 0, 0] = 4
    quality[:3, 0, 0] = [0, 2, 0]
    quality[:, 0, 1] = 4
    quality[:2, 0, 1] = [0, 2]
    quality[-1, 0, 2] = 4
    quality[0, 0, 3] = np.nan
    quality[-1, 1, 0] = np.inf
    quality[:, 1, 1] = 2
    quality[0, 1, 3] = 3
    files = []
    for start, stop in [(0, 1), (1, 6)]:
        header = fits.Header(dict(INTSTART=start + 1, INTEND=stop))
        hdus: list[fits.PrimaryHDU | fits.ImageHDU]
        hdus = [fits.PrimaryHDU(header=header)]
        for name, array in [('SCI', science), ('ERR', error), ('DQ', quality)]:
            hdus.append(fits.ImageHDU(array[start:stop], name=name))
        filename = tmp_path / f'raw-{start}.fits'
        fits.HDUList(hdus).writeto(filename)
        files.append(str(filename))
    instrument.params.set('GENERAL.FILES', files[::-1], source='test')
    instrument.params.set('WLC.INPUTS.APPLY_DQ_FLAGS', True, source='test')
    instrument.params.set('WLC.INPUTS.VALID_DQ', [0, 2],
                          source='test')
    instrument.params.set('WLC.INPUTS.DQ_METHOD', 'both', source='test')
    instrument.params.set('WLC.INPUTS.DQ_THRESHOLD', 1.0, source='test')
    plot_path = tmp_path / 'plots'
    plot_path.mkdir(exist_ok=True)
    instrument.params.set('PATHS.PLOT_PATH', str(plot_path), source='test')
    instrument.params.set('PLOTS.FIGURE_TYPES', [], source='test')
    instrument.params.set('PLOTS.SHOW', False, source='test')
    instrument._jump_slice = selection
    instrument._trace_suffix = ''
    instrument._jump_suffix = ''
    manager = instrument.load_data_with_dq()
    active = slice(None) if selection is None else slice(*selection)
    original = tuple(array[active] for array in (science, error, quality))
    return instrument, manager, original


@pytest.mark.parametrize('limit', [1, 2, 100])
def test_shared_dq_mask_across_segments(tmp_path, monkeypatch, limit):
    """Global fractions and unknown values ignore block boundaries."""
    instrument, manager, original = make_dq_case(tmp_path, monkeypatch, limit)
    before = manager.current_infiles.copy()
    block_lengths = []
    original_blocks = manager.iter_integrations

    def bounded_blocks():
        for integration_range, arrays in original_blocks():
            block_lengths.append(arrays['DQ'].shape[0])
            assert all(arrays[name].shape[0] <= limit
                       for name in ('FLUX', 'ERR', 'DQ'))
            yield integration_range, arrays

    monkeypatch.setattr(manager, 'iter_integrations', bounded_blocks)
    assert instrument.apply_dq(manager) is manager
    assert manager.current_infiles != before
    assert all('_dq_' in name for name in manager.current_infiles)
    expected_lengths = {1: [1] * 6, 2: [1, 2, 2, 1], 100: [1, 5]}
    assert block_lengths == expected_lengths[limit] * 2
    science, error, quality = collect(manager)
    accepted = np.isin(original[2], [0, 2])
    pixel_mask = (~accepted).mean(axis=0) <= 1.0
    mask = accepted & pixel_mask[None, :, :]
    expected_science = original[0].copy()
    expected_error = original[1].copy()
    expected_science[~mask] = np.nan
    expected_error[~mask] = np.inf
    np.testing.assert_equal(science, expected_science)
    np.testing.assert_equal(error, expected_error)
    np.testing.assert_equal(quality, original[2])


@pytest.mark.parametrize('method', ['per integration', 'across timeseries',
                                    'both'])
@pytest.mark.parametrize('limit', [1, 2, 100])
@pytest.mark.parametrize('selection', [None, (1, 5)])
def test_dq_methods(tmp_path, monkeypatch, method, limit, selection):
    case_kwargs = dict(limit=limit, selection=selection)
    instrument, manager, original = make_dq_case(tmp_path, monkeypatch,
                                                  **case_kwargs)
    instrument.params.set('WLC.INPUTS.DQ_METHOD', method, source='test')
    instrument.params.set('WLC.INPUTS.DQ_THRESHOLD', 0.5, source='test')
    accepted = np.isin(original[2], [0, 2])
    mask = np.ones_like(accepted)
    if method in ('per integration', 'both'):
        mask &= accepted
    if method in ('across timeseries', 'both'):
        mask &= ((~accepted).mean(axis=0) <= 0.5)[None, :, :]
    instrument.apply_dq(manager)
    science, error, quality = collect(manager)
    expected_science, expected_error = original[0].copy(), original[1].copy()
    expected_science[~mask] = np.nan
    expected_error[~mask] = np.inf
    np.testing.assert_equal(science, expected_science)
    np.testing.assert_equal(error, expected_error)
    np.testing.assert_equal(quality, original[2])


def test_per_integration_ignores_threshold(tmp_path, monkeypatch):
    instrument, manager, _ = make_dq_case(tmp_path, monkeypatch)
    instrument.params.set('WLC.INPUTS.DQ_METHOD', 'per integration', source='test')
    instrument.params.set('WLC.INPUTS.DQ_THRESHOLD', None, source='test')
    instrument.apply_dq(manager)


@pytest.mark.parametrize('method', ['per integration', 'across timeseries',
                                    'both'])
def test_dq_diagnostic_extensions(tmp_path, monkeypatch, method):
    instrument, manager, original = make_dq_case(tmp_path, monkeypatch)
    instrument.params.set('WLC.INPUTS.DQ_METHOD', method, source='test')
    instrument.params.set('WLC.INPUTS.DQ_THRESHOLD', 0.5, source='test')
    instrument.apply_dq(manager)

    accepted_dq = np.isin(original[2], [0, 2])
    per_int_mask = (accepted_dq if method in ('per integration', 'both')
                    else np.ones_like(accepted_dq))
    across_time_frac = (~accepted_dq).mean(axis=0)
    across_time_mask = (across_time_frac <= 0.5
                        if method in ('across timeseries', 'both')
                        else np.ones(accepted_dq.shape[1:], dtype=bool))
    final_mask = per_int_mask & across_time_mask[None, :, :]
    per_int_count = np.count_nonzero(~per_int_mask, axis=0)

    per_int_blocks = []
    final_blocks = []
    for filename in manager.current_infiles:
        assert '_dq_masks_' in filename
        with fits.open(filename) as hdul:
            hdul_names = {hdu.name for hdu in hdul}
            assert {'DQ', 'PER_INT_MASK', 'PER_INT_COUNT',
                    'ACROSS_TIME_FRAC', 'ACROSS_TIME_MASK',
                    'FINAL_MASK'}.issubset(hdul_names)
            per_int_blocks.append(hdul['PER_INT_MASK'].data.copy())
            final_blocks.append(hdul['FINAL_MASK'].data.copy())
            np.testing.assert_array_equal(hdul['PER_INT_COUNT'].data,
                                          per_int_count)
            np.testing.assert_array_equal(hdul['ACROSS_TIME_FRAC'].data,
                                          across_time_frac)
            np.testing.assert_array_equal(hdul['ACROSS_TIME_MASK'].data,
                                          across_time_mask)
            assert hdul['PER_INT_MASK'].data.dtype == np.dtype('uint8')
            assert hdul['ACROSS_TIME_MASK'].data.dtype == np.dtype('uint8')
            assert hdul['FINAL_MASK'].data.dtype == np.dtype('uint8')
    np.testing.assert_array_equal(np.concatenate(per_int_blocks, axis=0),
                                  per_int_mask)
    np.testing.assert_array_equal(np.concatenate(final_blocks, axis=0),
                                  final_mask)


def test_dq_plot_layout(monkeypatch):
    saved = {}

    def capture(inst, outname, title, description, func_name):
        saved['axes'] = plt.gcf().axes
        saved['outname'] = outname
        saved['title'] = title
        saved['description'] = description
        saved['suptitle'] = plt.gcf()._suptitle.get_text()

    monkeypatch.setattr(plots, 'save_show_plot', capture)
    per_int_count = np.array([[0, 1], [2, 0]])
    across_time_mask = np.array([[1, 0], [1, 1]])
    across_time_frac = np.array([[0., 0.25], [0.5, 1.]])
    final_count = np.array([[0, 6], [2, 6]])
    plots.plot_dq_masks(None, per_int_count, across_time_mask,
                        across_time_frac, final_count, 'both', 0.25, [0, 2])

    assert saved['outname'] == 'dq_masks'
    assert 'DQ_METHOD=both' in saved['title']
    assert 'DQ_THRESHOLD=0.25' in saved['title']
    assert 'VALID_DQ=[0, 2]' in saved['title']
    assert saved['suptitle'] == saved['title']
    assert 'PER_INT_COUNT' in saved['description']
    titles = [axis.get_title() for axis in saved['axes'][:4]]
    assert titles == [
        'PER_INT_MASK rejection count (PER_INT_COUNT)',
        'ACROSS_TIME_MASK (1 accepted, 0 rejected)',
        'ACROSS_TIME_FRAC (bad DQ fraction)',
        'FINAL_MASK rejection count']
    plt.close('all')


@pytest.mark.parametrize('method', ['unknown', [], np.array(['both'])])
def test_invalid_dq_method_before_io(tmp_path, monkeypatch, method):
    instrument, manager, _ = make_dq_case(tmp_path, monkeypatch)
    instrument.params.set('WLC.INPUTS.DQ_METHOD', method, source='test')
    monkeypatch.setattr(manager, 'plan_stage',
                        lambda *unused: pytest.fail('Invalid setting read'))
    with pytest.raises(exceptions.SossisseConstantException, match='DQ_METHOD'):
        instrument.apply_dq(manager)


def test_dq_mode_cache_identity(tmp_path, monkeypatch):
    instrument, manager, _ = make_dq_case(tmp_path, monkeypatch)
    instrument.params.set('GENERAL.USE_TEMPORARY', True, source='test')
    paths_by_method = {}
    for method in ('both', 'across timeseries', 'per integration'):
        instrument.params.set('WLC.INPUTS.DQ_METHOD', method, source='test')
        manager = instrument.load_data_with_dq()
        instrument.apply_dq(manager)
        paths_by_method[method] = manager.current_infiles.copy()
    assert len({tuple(paths) for paths in paths_by_method.values()}) == 3

    instrument.params.set('WLC.INPUTS.DQ_THRESHOLD', 0.3, source='test')
    manager = instrument.load_data_with_dq()
    monkeypatch.setattr(manager, 'iter_integrations',
                        lambda: pytest.fail('Unused threshold changed cache'))
    instrument.apply_dq(manager)
    assert manager.current_infiles == paths_by_method['per integration']


def test_disabled_dq_reads_only_switch(tmp_path, monkeypatch):
    """Disabling needs no whitelist, reuse setting or image/file access."""
    instrument, manager, _ = make_dq_case(tmp_path, monkeypatch)
    before = manager.current_infiles.copy()
    instrument.params.set('WLC.INPUTS.APPLY_DQ_FLAGS', False,
                          source='test')
    original_read = instrument.params.rget
    reads = []

    def switch_only(key, *read_args, **read_kwargs):
        reads.append(key)
        assert key == 'WLC.INPUTS.APPLY_DQ_FLAGS'
        return original_read(key, *read_args, **read_kwargs)

    def forbidden(*unused_args, **unused_kwargs):
        pytest.fail('Disabled DQ must not access products')

    monkeypatch.setattr(instrument.params, 'rget', switch_only)
    for method in ('plan_stage', 'iter_integrations', 'commit_products'):
        monkeypatch.setattr(manager, method, forbidden)
    assert instrument.apply_dq(manager) is manager
    assert reads == ['WLC.INPUTS.APPLY_DQ_FLAGS']
    assert manager.current_infiles == before


@pytest.mark.parametrize('threshold', [0., 1 / 3, 0.5,
                                      np.nextafter(0.5, 1.), 1.])
@pytest.mark.parametrize('limit', [1, 2, 100])
def test_maximum_bad_union_fraction(tmp_path, monkeypatch, threshold, limit):
    """Count unlisted values together, with an inclusive maximum fraction."""
    instrument, manager, original = make_dq_case(tmp_path, monkeypatch, limit)
    instrument.params.set('WLC.INPUTS.DQ_THRESHOLD', threshold, source='test')
    accepted = np.isin(original[2], [0, 2])
    bad = ~accepted
    pixel_mask = bad.mean(axis=0) <= threshold
    mask = accepted & pixel_mask[None, :, :]
    log_messages = []
    monkeypatch.setattr(default_instrument, 'WLOG',
                        lambda params, level, message:
                        log_messages.append(message))
    instrument.apply_dq(manager)
    rejected_pixels = np.count_nonzero(~pixel_mask)
    max_bad_integrations = int(np.floor(threshold * len(original[2])))
    bad_samples = int(bad.sum())
    total_samples = accepted.size
    rejected_message = (f'{rejected_pixels}/{pixel_mask.size} spatial pixels '
                        'rejected')
    integrations_message = (f'bad integrations > '
                            f'{max_bad_integrations}/{len(original[2])}')
    samples_message = (f'bad samples={bad_samples}/{total_samples} '
                       f'({bad_samples / total_samples:.1%})')
    assert rejected_message in log_messages[0]
    assert integrations_message in log_messages[0]
    assert samples_message in log_messages[0]
    science, error, quality = collect(manager)
    expected, expected_error = original[0].copy(), original[1].copy()
    expected[~mask] = np.nan
    expected_error[~mask] = np.inf
    np.testing.assert_array_equal(science, expected)
    np.testing.assert_array_equal(error, expected_error)
    np.testing.assert_array_equal(quality, original[2])
    if threshold == 0.5:
        assert np.isfinite(science[:3, 0, 0]).all()
        assert np.isnan(science[:, 0, 1]).all()


def test_zero_threshold_matches_original_developer_mask(tmp_path, monkeypatch):
    """Zero allows no bad samples in any pixel that remains unmasked."""
    instrument, manager, original = make_dq_case(tmp_path, monkeypatch)
    instrument.params.set('WLC.INPUTS.DQ_THRESHOLD', 0., source='test')
    quality = original[2]
    accepted = np.isin(quality, [0, 2])
    pixel_mask = np.all(accepted, axis=0)
    mask = accepted & pixel_mask[None, :, :]
    expected, expected_error = original[0].copy(), original[1].copy()
    expected[~mask] = np.nan
    expected_error[~mask] = np.inf
    instrument.apply_dq(manager)
    science, error, _ = collect(manager)
    np.testing.assert_array_equal(science, expected)
    np.testing.assert_array_equal(error, expected_error)


@pytest.mark.parametrize('selection', [(0, 2), (2, 6), (1, 5)])
@pytest.mark.parametrize('limit', [1, 2, 100])
def test_dq_counts_only_active_jump(tmp_path, monkeypatch, selection, limit):
    """Jump fractions exclude unselected samples and cross segment borders."""
    case_kwargs = dict(limit=limit, selection=selection)
    outputs = make_dq_case(tmp_path, monkeypatch, **case_kwargs)
    instrument, manager, original = outputs
    instrument.params.set('WLC.INPUTS.DQ_THRESHOLD', 0.5, source='test')
    quality = original[2]
    accepted = np.isin(quality, [0, 2])
    pixel_mask = (~accepted).mean(axis=0) <= 0.5
    mask = accepted & pixel_mask[None, :, :]
    instrument.apply_dq(manager)
    science, error, actual_dq = collect(manager)
    np.testing.assert_equal(np.isfinite(science),
                            mask)
    np.testing.assert_equal(np.isfinite(error), np.isfinite(science))
    np.testing.assert_equal(actual_dq, quality)


@pytest.mark.parametrize('reuse', [False, True])
def test_dq_reuse_skips_all_image_reads(tmp_path, monkeypatch, reuse):
    """Complete reuse hits skip both passes; reuse off always rewrites."""
    instrument, manager, _ = make_dq_case(tmp_path, monkeypatch)
    instrument.apply_dq(manager)
    paths = manager.current_infiles.copy()
    instrument.params.set('GENERAL.USE_TEMPORARY', reuse, source='test')
    manager = instrument.load_data_with_dq()
    writes = []
    original_write = manager.write_product

    def tracked_write(product, arrays):
        writes.append(product.filename)
        return original_write(product, arrays)

    def forbidden(*unused_args, **unused_kwargs):
        pytest.fail('A complete DQ cache hit must not read image blocks')

    monkeypatch.setattr(manager, 'write_product', tracked_write)
    if reuse:
        monkeypatch.setattr(manager, 'iter_integrations', forbidden)
        monkeypatch.setattr(manager, 'read_integrations', forbidden)
        monkeypatch.setattr(Section, '__getitem__', forbidden)
    assert instrument.apply_dq(manager) is manager
    assert manager.current_infiles == paths
    assert writes == ([] if reuse else paths)


@pytest.mark.parametrize('damage', ['missing', 'header', 'shape',
                                   'diagnostic'])
def test_dq_partial_cache_is_rewritten(tmp_path, monkeypatch, damage):
    """A cache hit requires every planned product to be valid."""
    instrument, manager, _ = make_dq_case(tmp_path, monkeypatch)
    instrument.apply_dq(manager)
    paths = manager.current_infiles.copy()
    if damage == 'missing':
        Path(paths[-1]).unlink()
    else:
        with fits.open(paths[-1], mode='update') as hdul:
            if damage == 'header':
                primary = cast(fits.PrimaryHDU, hdul[0])
                primary.header['PRODUCT'] = 'wrong-stage-identity'
            elif damage == 'shape':
                hdul['DQ'] = fits.ImageHDU(np.zeros((1, 1, 1)), name='DQ')
            else:
                del hdul['FINAL_MASK']
    instrument.params.set('GENERAL.USE_TEMPORARY', True, source='test')
    manager = instrument.load_data_with_dq()
    writes = []
    original_write = manager.write_product

    def tracked_write(product, arrays):
        writes.append(product.filename)
        return original_write(product, arrays)

    monkeypatch.setattr(manager, 'write_product', tracked_write)
    instrument.apply_dq(manager)
    assert writes == paths
    assert manager.current_infiles == paths


def test_failed_dq_stage_does_not_commit(tmp_path, monkeypatch):
    """Partial writes leave original products active and cannot be reused."""
    instrument, manager, original = make_dq_case(tmp_path, monkeypatch)
    before = manager.current_infiles.copy()
    original_write = manager.write_product
    writes = []

    def fail_second(product, arrays):
        writes.append(product.filename)
        if len(writes) == 2:
            raise OSError('simulated disk failure')
        return original_write(product, arrays)

    monkeypatch.setattr(manager, 'write_product', fail_second)
    with pytest.raises(OSError, match='disk failure'):
        instrument.apply_dq(manager)
    assert manager.current_infiles == before
    for actual, expected in zip(collect(manager), original):
        np.testing.assert_equal(actual, expected)
    instrument.params.set('GENERAL.USE_TEMPORARY', True, source='test')
    writes.clear()

    def tracked_write(product, arrays):
        writes.append(product.filename)
        return original_write(product, arrays)

    monkeypatch.setattr(manager, 'write_product', tracked_write)
    instrument.apply_dq(manager)
    assert writes == manager.current_infiles
    assert manager.current_infiles != before


def test_dq_canonical_signature_and_changed_limits(tmp_path, monkeypatch):
    """Reordering preserves reuse, while a changed fraction invalidates it."""
    instrument, manager, _ = make_dq_case(tmp_path, monkeypatch)
    instrument.apply_dq(manager)
    paths = manager.current_infiles.copy()
    instrument.params.set('GENERAL.USE_TEMPORARY', True, source='test')
    instrument.params.set('WLC.INPUTS.VALID_DQ', [2, 0],
                          source='test')
    manager = instrument.load_data_with_dq()
    instrument.apply_dq(manager)
    assert manager.current_infiles == paths
    instrument.params.set('WLC.INPUTS.DQ_THRESHOLD', 0.5, source='test')
    manager = instrument.load_data_with_dq()
    instrument.apply_dq(manager)
    assert not set(paths).intersection(manager.current_infiles)
    assert np.isfinite(collect(manager)[0][:3, 0, 0]).all()
    assert np.isnan(collect(manager)[0][:, 0, 1]).all()


@pytest.mark.parametrize('value', [[], {}, [0, 0], [1.0], {0: np.nan}])
def test_runtime_invalid_config_before_io(tmp_path, monkeypatch, value):
    """Direct ParamDict mutation cannot bypass strict runtime validation."""
    instrument, manager, _ = make_dq_case(tmp_path, monkeypatch)
    before = manager.current_infiles.copy()
    instrument.params.set('WLC.INPUTS.VALID_DQ', value, source='test')

    def forbidden(*unused_args, **unused_kwargs):
        pytest.fail('Invalid configuration must not access products')

    monkeypatch.setattr(manager, 'plan_stage', forbidden)
    with pytest.raises(exceptions.SossisseConstantException):
        instrument.apply_dq(manager)
    assert manager.current_infiles == before


@pytest.mark.parametrize('value', [
    [0, 2], [0], [2, 0, 4],
])
def test_dq_configuration_yaml_round_trip(tmp_path, value):
    """Standard ConstDict dump/read and nested copies retain integer lists."""
    copied = constants.CDict.copy(source='test')
    copied.title = 'DQ configuration round trip'
    constant = copied.get('WLC.INPUTS.VALID_DQ')
    constant.value = value
    assert constant.validate() is True
    params = load_functions.load_parameters([copied])
    assert params['WLC.INPUTS.VALID_DQ'] == value
    filename = str(tmp_path / 'dq.yaml')
    copied.save_yaml(params=params, outpath=filename, log=False)
    saved = yaml.safe_load(Path(filename).read_text())
    assert saved['WLC']['INPUTS']['VALID_DQ'] == value
    reloaded = const_funcs._load_yaml_parameters(filename, params)
    assert reloaded['WLC.INPUTS.VALID_DQ'] == value
    assert isinstance(reloaded['WLC.INPUTS.VALID_DQ'], type(value))
    nested = constants.ConstDict('test')
    nested.add_sub_cdict('SOSSISSE', copied, source='test')
    nested_constant = nested.get('SOSSISSE.WLC.INPUTS.VALID_DQ')
    assert nested_constant.validate(test_value=value) == value


def test_generic_yaml_loader_preserves_valid_dq_list(tmp_path):
    """Generic YAML loading supports the ordinary list and scalar constants."""
    params = load_functions.load_parameters([constants.CDict])
    document = dict(WLC=dict(INPUTS=dict(VALID_DQ=[0, 2], DQ_THRESHOLD=0.5)))
    filename = tmp_path / 'valid-dq.yaml'
    filename.write_text(yaml.safe_dump(document))

    reloaded = load_functions.load_from_yaml([str(filename)], params)

    assert reloaded['WLC.INPUTS.VALID_DQ'] == [0, 2]
    assert reloaded['WLC.INPUTS.DQ_THRESHOLD'] == 0.5


def test_default_dq_configuration():
    """DQ settings are ordinary typed constants, including after nesting."""
    constant = constants.CDict.get('WLC.INPUTS.VALID_DQ')
    expected = [0, 2]
    assert type(constant) is constants.Const
    assert constant.dtype is list
    assert constant.dtypei is int
    assert constant.value == expected
    assert constant.validate() is True
    assert constant.true_value == expected
    for source in ('test',):
        copied = constant.copy(source=source)
        assert type(copied) is constants.Const
        assert copied.value == expected
        assert copied.validate(test_value=[0, 2]) == [0, 2]
    threshold = constants.CDict.get('WLC.INPUTS.DQ_THRESHOLD')
    assert type(threshold) is constants.Const
    assert threshold.dtype is float
    assert threshold.minimum == 0 and threshold.maximum == 1
    assert threshold.value == 0.1
    assert threshold.validate() is True
    method = constants.CDict.get('WLC.INPUTS.DQ_METHOD')
    assert method.value == 'both'
    assert method.options == ['per integration', 'across timeseries', 'both']
    assert method.validate() is True


@pytest.mark.parametrize('value', [
    True, '0', None, -1, 2, np.nan, np.inf, 10 ** 400,
])
def test_invalid_dq_threshold(tmp_path, monkeypatch, value):
    """Direct ParamDict changes must be validated before any product I/O."""
    instrument, manager, _ = make_dq_case(tmp_path, monkeypatch)
    instrument.params.set('WLC.INPUTS.DQ_THRESHOLD', value, source='test')
    monkeypatch.setattr(manager, 'plan_stage',
                        lambda *unused: pytest.fail('Invalid setting read'))
    with pytest.raises(exceptions.SossisseConstantException):
        instrument.apply_dq(manager)


# =============================================================================
# Start of code
# =============================================================================
if __name__ == '__main__':
    print('Hello World!')

# =============================================================================
# End of code
# =============================================================================