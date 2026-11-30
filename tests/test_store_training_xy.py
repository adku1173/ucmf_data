"""Single-frequency .npy files of store_training_xy."""

from pathlib import Path

from ucmf_data import Parameters
from ucmf_data import store_training_xy as store

import numpy as np
import pytest
import ray

SIZE, M, N_GRID = 12, 4, 5


class FakeDataset:
    """Stands in for acoupipe's Dataset: unordered float64 rows of one frequency."""

    def get_ray_dataset(self, features, size, split):
        rows = np.random.default_rng(0).permutation(size)
        return ray.data.from_items(
            [{'idx': i, 'y': np.full((1, M), 10.0 * i), 'x': np.full((1, N_GRID), -10.0 * i)} for i in rows]
        )

    def save_h5(self, features, size, name, split):
        self.h5_call = (features, size, split)
        Path(name).write_bytes(b'')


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


def test_store_split_writes_the_test_split_only_as_test_h5(tmp_path, monkeypatch):
    monkeypatch.setitem(store.SIZES, 'test', SIZE)
    dataset = FakeDataset()
    store.store_split(dataset, 'test', tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['test.h5']
    assert store.is_complete(tmp_path, 'test')
    features, size, split = dataset.h5_call
    assert set(features) == {'x', 'y', 'cleansc', 'source_strength', 'source_locations'}
    assert (size, split) == (SIZE, 'test')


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
