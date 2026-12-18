"""Single-frequency .npy files of store_training_xy."""

from pathlib import Path

from ucmf_data import Parameters
from ucmf_data import store_training_xy as store

import h5py
import numpy as np
import pytest
import ray

SIZE, M, N_GRID = 12, 4, 5


def scene(i):
    """All features of scene i of one frequency (float64, masks bool); it has i % 3 + 1 sources."""
    j = i % 3 + 1
    keep = np.arange(N_GRID)[None] < i % N_GRID  # (1, N_GRID): the first i % N_GRID points
    return {
        'cg2_mask': keep,
        'drae_mask': ~keep,
        'drpe_mask': keep,
        'idx': i,
        'y': np.full((1, M), 10.0 * i),
        'x': np.full((1, N_GRID), -10.0 * i),
        'cleansc': np.full((1, N_GRID), 2.0 * i),
        'source_strength': np.full((1, j), 3.0 * i),
        'source_locations': np.full((3, j), 4.0 * i),
    }


class FakeDataset:
    """Stands in for acoupipe's Dataset: the requested features of unordered scenes."""

    def get_ray_dataset(self, features, size, split):
        rows = np.random.default_rng(0).permutation(size)
        return ray.data.from_items([{name: scene(i)[name] for name in ['idx', *features]} for i in rows])


@pytest.fixture(scope='module')
def ray_session():
    ray.init(num_cpus=2, include_dashboard=False, ignore_reinit_error=True)
    yield
    ray.shutdown()


def load(directory):
    (file,) = Path(directory).glob('*.npy')
    return np.load(file)


def test_write_split_writes_corresponding_float32_rows(tmp_path, ray_session):
    store.write_split(FakeDataset(), 'training', SIZE, tmp_path)
    y, x = load(tmp_path / 'training_y'), load(tmp_path / 'training_x')
    assert y.dtype == x.dtype == np.float32
    assert y.shape == (SIZE, M) and x.shape == (SIZE, N_GRID)
    # Any row order, but every scene once and y, x of one scene in the same row.
    np.testing.assert_array_equal(np.sort(y[:, 0]), 10.0 * np.arange(SIZE))
    np.testing.assert_array_equal(x, -y[:, :1].repeat(N_GRID, axis=1))


def test_store_split_moves_outputs_in_place_and_marks_split_complete(tmp_path, ray_session, monkeypatch):
    monkeypatch.setitem(store.SIZES, 'training', SIZE)
    (tmp_path / 'training_y').mkdir()  # left over from an interrupted run
    assert not store.is_complete(tmp_path, 'training')
    store.store_split(FakeDataset(), 'training', tmp_path)
    assert store.is_complete(tmp_path, 'training') and not store.is_complete(tmp_path, 'validation')
    assert sorted(p.name for p in tmp_path.iterdir()) == ['training_x', 'training_y']
    assert load(tmp_path / 'training_y').shape == (SIZE, M)


def test_store_split_writes_the_test_split_column_wise_in_idx_order(tmp_path, ray_session, monkeypatch):
    monkeypatch.setitem(store.SIZES, 'test', SIZE)
    store.store_split(FakeDataset(), 'test', tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['test.h5'] and store.is_complete(tmp_path, 'test')
    with h5py.File(tmp_path / 'test.h5') as file:
        assert sorted(file) == sorted(['idx', *store.TEST_FEATURES])
        data = {name: file[name][()] for name in file}
    idx = np.arange(SIZE)
    np.testing.assert_array_equal(data['idx'], idx)
    masks = ('cg2_mask', 'drae_mask', 'drpe_mask')
    assert all(data[name].dtype == (bool if name in masks else np.float64) for name in store.TEST_FEATURES)
    np.testing.assert_array_equal(data['drae_mask'].sum(1), N_GRID - idx % N_GRID)
    np.testing.assert_array_equal(data['y'], 10.0 * idx[:, None].repeat(M, axis=1))
    np.testing.assert_array_equal(data['x'][:, 0], -10.0 * idx)
    np.testing.assert_array_equal(data['cleansc'], 2.0 * idx[:, None].repeat(N_GRID, axis=1))
    present = np.arange(3) < (idx % 3 + 1)[:, None]  # (N, J_max)
    assert data['source_strength'].shape == (SIZE, 3) and data['source_locations'].shape == (SIZE, 3, 3)
    np.testing.assert_array_equal(np.isnan(data['source_strength']), ~present)
    np.testing.assert_array_equal(data['source_strength'][present], (3.0 * idx[:, None].repeat(3, 1))[present])
    np.testing.assert_array_equal(np.isnan(data['source_locations']), ~present[:, None].repeat(3, axis=1))
    np.testing.assert_array_equal(data['source_locations'][:, 2][present], (4.0 * idx[:, None].repeat(3, 1))[present])


@pytest.mark.parametrize(
    ('argv', 'splits'),
    [([], ['training', 'validation', 'test']), (['test'], ['test']), (['test', 'training'], ['training', 'test'])],
)
def test_parse_splits_keeps_order_of_sizes(argv, splits, monkeypatch):
    monkeypatch.setattr('sys.argv', ['store_training_xy', *argv])
    assert store.parse_splits() == splits


def test_he_axis_runs_from_he_2_to_last_bin_below_nyquist():
    parameters = Parameters()
    he = store.he_axis(parameters)
    step = parameters.fs / parameters.block_size * parameters.aperture / parameters.c
    assert he[0] >= 2.0 > he[0] - step
    assert np.isclose(he[-1], (parameters.block_size // 2 - 1) * step)
    np.testing.assert_allclose(np.diff(he), step)


def test_test_split_covers_all_bins():
    assert store.in_split(store.he_axis(Parameters()), 'test').all()


@pytest.mark.parametrize('split', ['training', 'validation'])
def test_training_splits_are_band_plus_lowest_and_highest_bin(split):
    parameters = Parameters()
    axis = store.he_axis(parameters)
    he = axis[store.in_split(axis, split)]
    step = parameters.fs / parameters.block_size * parameters.aperture / parameters.c
    assert he[0] == axis[0] and he[-1] == axis[-1]
    band = he[1:-1]
    assert band[0] >= 4.0 > band[0] - step and band[-1] <= 16.0 < band[-1] + step
    np.testing.assert_allclose(np.diff(band), step)
