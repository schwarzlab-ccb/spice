"""Sparse cohorts retain eight finite tracks without inventing empty-track fitness."""
import numpy as np
import pandas as pd
import pytest

from spice import config
from spice.cohort_model import prepare_data
from spice.tsg_og import detection as d
from spice.tsg_og.simulation import SelectionPoints, convolution_simulation_per_ls


@pytest.fixture
def sparse_model(tmp_path, monkeypatch, prepared_segmentations):
    monkeypatch.setitem(config['input_files'], 'segmentations', str(prepared_segmentations))
    events = pd.DataFrame([dict(chrom='chr21', start=20_000_000, end=20_200_000,
                               width=200_000, type='loss', pos='internal',
                               plateau='neither_left_nor_right', sample='sample1')])
    data = prepare_data(events, 'chr21', tmp_path, 3, 10)
    return events, data


def test_sparse_tracks_are_dense_zero_and_finite(sparse_model):
    _, data = sparse_model
    assert len(data) == 8
    simulated = convolution_simulation_per_ls('chr21', data, None)
    assert np.isfinite(d.calc_mse_loss(data, simulated))
    for i, ((scale, direction), track) in enumerate(data.items()):
        assert track['signal_upsampling'] > 0
        assert simulated[i].shape == track['signals'].shape
        if (scale, direction) == ('small', 'loss'):
            assert track['signals'].sum() > 0
            continue
        assert track['cur_loss_norm'] == 1
        assert len(track['cur_widths']) == 0
        assert not track['signals'].any()
        assert not simulated[i].any()
        assert not np.asarray(track['signal_bounds']).any()


def test_optimizer_cannot_assign_fitness_to_empty_tracks(sparse_model):
    _, data = sparse_model
    clusters = [[SelectionPoints(loci=[[25_000_000, 5.]]) for _ in range(8)]]
    mask = np.ones((8, 1), dtype=bool)
    fitted, loss, _ = d._optimize_selection_points(20, clusters, data, 'chr21',
        allowed_fitness_change=mask, allow_pos_change=False, block_centromere_pos=False)
    assert np.isfinite(loss)
    for i, track in enumerate(data.values()):
        if not len(track['cur_widths']):
            assert fitted[0][i][0].fitness == 0
    assert mask.all()  # Caller-owned constraints are not modified.
    assert clusters[0][0][0].fitness == 5


def test_strict_empty_assertion_remains_available(sparse_model, tmp_path):
    events, data = sparse_model
    # Use the already generated bounds; only strict validation is under test.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(d, 'get_signal_bootstrap_bounds', lambda *a, **kw: [v['signal_bounds'] for v in data.values()])
        with pytest.raises(ValueError, match='No events found for chr21, small, gain'):
            d.collect_data_per_length_scale(events, 'chr21', assert_non_empty=True)


def test_flipping_handles_zero_width_neighborhoods(sparse_model):
    _, data = sparse_model
    points = [[SelectionPoints(loci=[[25_000_000, 2. if i == 1 else 0.]])]
              for i in range(8)]
    fitted = d.flip_up_down_assignment('chr21', points, data_per_length_scale=data,
                                      N_iterations=0)
    assert all(track[0][0].fitness == 0 for i, track in enumerate(fitted) if i != 1)


@pytest.mark.parametrize('n_loci', [0, 2])
def test_empty_event_attributions_keep_locus_and_baseline_shape(sparse_model, n_loci):
    from spice.tsg_og.event_rate_per_loci import calc_event_rate_per_loci, calc_total_events_per_loci
    events, _ = sparse_model
    points = [[SelectionPoints(loci=[[20_100_000 + i*1000, 1.]]) for i in range(n_loci)]
              for _ in range(8)]
    empty = calc_event_rate_per_loci(events, points, 'chr21', 'small', 'gain')
    assert empty.shape == (n_loci + 1, 0)
    totals = calc_total_events_per_loci('chr21', final_events_df=events, cur_selection_points=points)
    assert len(totals) == 8
    for key, values in totals.items():
        assert values.shape == (n_loci + 1,)
        assert np.isfinite(values).all()
        assert values.sum() == pytest.approx(1 if key == ('small', 'loss') else 0)


def test_chromosome_with_all_tracks_empty_returns_no_loci(tmp_path, monkeypatch, prepared_segmentations):
    monkeypatch.setitem(config['input_files'], 'segmentations', str(prepared_segmentations))
    events = pd.DataFrame(columns=['chrom', 'start', 'end', 'width', 'type', 'pos', 'plateau', 'sample'])
    data = prepare_data(events, 'chr21', tmp_path, 2, 10)
    points, _, _ = d.detect_tsgs_ogs_for_all_length_scales('chr21', data_per_length_scale=data,
        N_loci=2, N_iterations_base=0, max_N_iterations=0, final_N_iterations=0)
    assert points == [[] for _ in range(8)]
    assert d.flip_up_down_assignment('chr21', points, data_per_length_scale=data) == points
    ranked = d.rank_loci('chr21', points, data_per_length_scale=data)
    assert ranked[-1][0] == points
    assert d.calc_mse_loss(data, convolution_simulation_per_ls('chr21', data, points)) == 0
