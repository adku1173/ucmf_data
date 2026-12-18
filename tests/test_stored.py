"""Loading the single-frequency datasets of store_training_xy."""

import subprocess
import sys

from ucmf_data import stored
from ucmf_data.vectorization import kept_rows, vectorize_csm

import h5py
import numpy as np
import pytest

# Splits stored per frequency: 3.0118 only holds test, 30.1755 misses meta.npz (incomplete).
SPLITS = {
    2.0078: ('training', 'validation', 'test'),
    3.0118: ('test',),
    4.0155: ('training', 'validation'),
    4.0746: ('training', 'validation'),
    30.1755: ('training', 'validation'),
}
ROWS, M, N_GRID = 50, 9, 5  # M = 3 * 3: full vectorization of three microphones
TEST_SCENES = 12  # scene i of test.h5 has i % 3 + 1 sources


def write_test_h5(path, he):
    """test.h5 column-wise like write_test, float64 but the bool masks; y = 1000 He + idx, NaN beyond the sources."""
    idx = np.arange(TEST_SCENES)
    present = np.arange(3) < (idx % 3 + 1)[:, None]  # (N, J_max)
    with h5py.File(path, 'w') as file:
        file['idx'] = idx
        file['y'] = (1000 * he + idx)[:, None].repeat(M, axis=1).astype(np.float64)
        file['x'] = -idx[:, None].repeat(N_GRID, axis=1).astype(np.float64)
        file['cleansc'] = 2.0 * idx[:, None].repeat(N_GRID, axis=1)
        file['source_strength'] = np.where(present, 3.0 * idx[:, None], np.nan)
        file['source_locations'] = np.where(present[:, None], 4.0 * idx[:, None, None], np.nan).repeat(3, axis=1)
        for name in ('cg2_mask', 'drae_mask', 'drpe_mask'):
            file[name] = np.arange(N_GRID) < idx[:, None] % N_GRID


@pytest.fixture
def root(tmp_path):
    """Frequencies laid out like store_training_xy; y[i] = 1000 He + i, x = -y."""
    for he, splits in SPLITS.items():
        directory = tmp_path / f'he_{he:07.4f}'
        directory.mkdir()
        for split in splits:
            if split == 'test':
                write_test_h5(directory / 'test.h5', he)
                continue
            y = (1000 * he + np.arange(ROWS))[:, None].repeat(M, axis=1).astype(np.float32)
            for feature, values in (('y', y), ('x', -y[:, :1].repeat(N_GRID, axis=1))):
                (directory / f'{split}_{feature}').mkdir(parents=True)
                np.save(directory / f'{split}_{feature}' / 'random_name_000000.npy', values)
        if he != 30.1755:
            H = np.full((3, N_GRID), he + 1j, dtype=np.complex64)
            A = np.full((M, N_GRID), he, dtype=np.float32) + np.arange(M)[:, None]
            np.savez(directory / 'meta.npz', H=H, A=A)
    return tmp_path


@pytest.mark.parametrize(
    ('split', 'he'),
    [('training', [2.0078, 4.0155, 4.0746]), ('validation', [2.0078, 4.0155, 4.0746]), ('test', [2.0078, 3.0118])],
)
def test_stored_he_lists_complete_frequencies_of_the_split(root, split, he):
    np.testing.assert_allclose(stored.stored_he(root, split), he)


def test_lookups_skip_frequencies_without_the_split(root):
    np.testing.assert_allclose(stored.load_test(root, 3.0)['y'][0, 0], 1000 * 3.0118, rtol=1e-6)
    np.testing.assert_allclose(stored.load_frequency(root, 3.0, 'training')['y'][0, 0], 1000 * 2.0078, rtol=1e-6)


def test_load_test_reads_the_masks_as_bool_and_the_rest_as_float32(root):
    data = stored.load_test(root, 2.0)
    idx = np.arange(TEST_SCENES)
    np.testing.assert_array_equal(data['idx'], idx)
    masks = ('cg2_mask', 'drae_mask', 'drpe_mask')
    assert all(data[name].dtype == np.float32 for name in data if name not in ('idx', *masks))
    assert all(data[name].dtype == bool for name in masks)
    np.testing.assert_array_equal(data['drpe_mask'].sum(1), idx % N_GRID)
    assert data['y'].shape == (TEST_SCENES, M) and data['x'].shape == data['cleansc'].shape == (TEST_SCENES, N_GRID)
    np.testing.assert_allclose(data['y'][:, 0], 1000 * 2.0078 + idx, rtol=1e-6)
    np.testing.assert_array_equal(data['x'][:, 0], -idx)
    np.testing.assert_array_equal(data['cleansc'][:, 0], 2 * idx)
    assert data['source_strength'].shape == (TEST_SCENES, 3) and data['source_locations'].shape == (TEST_SCENES, 3, 3)
    present = np.arange(3) < (idx % 3 + 1)[:, None]  # (N, J_max)
    np.testing.assert_array_equal(np.isnan(data['source_strength']), ~present)
    np.testing.assert_array_equal(data['source_strength'][present], (3.0 * idx[:, None].repeat(3, 1))[present])
    np.testing.assert_array_equal(np.isnan(data['source_locations']), ~present[:, None].repeat(3, 1))
    np.testing.assert_array_equal(data['source_locations'][:, 0][present], (4.0 * idx[:, None].repeat(3, 1))[present])


def test_load_frequency_takes_nearest_bin(root):
    data = stored.load_frequency(root, 4.06, 'validation')
    assert data['y'].dtype == np.float32 and data['y'].shape == (ROWS, M) and data['x'].shape == (ROWS, N_GRID)
    np.testing.assert_allclose(data['y'][:, 0], 1000 * 4.0746 + np.arange(ROWS), rtol=1e-6)
    np.testing.assert_array_equal(data['x'], -data['y'][:, :1].repeat(N_GRID, axis=1))


def test_load_band_reads_first_rows_per_frequency(root):
    data = stored.load_band(root, 4.0, 16.0, 60, 0, 'training')
    assert data['y'].shape == (60, M) and data['x'].shape == (60, N_GRID) and data['he'].shape == (60,)
    assert set(np.unique(data['he'])) <= {np.float32(4.0155), np.float32(4.0746)}
    for he in np.unique(data['he']):
        rows = data['y'][data['he'] == he, 0]
        np.testing.assert_allclose(rows, 1000 * he + np.arange(rows.size), rtol=1e-6)
    np.testing.assert_array_equal(data['x'], -data['y'][:, :1].repeat(N_GRID, axis=1))


def test_load_bank_stacks_the_band_in_band_order(root):
    np.testing.assert_allclose(stored.band_he(root, 4.0, 16.0, 'training'), [4.0155, 4.0746])
    H, A = stored.load_bank(root, 4.0, 16.0, 'training'), stored.load_bank(root, 4.0, 16.0, 'training', 'A')
    assert H.shape == (2, 3, N_GRID) and H.dtype == np.complex64 and A.shape == (2, M, N_GRID)
    np.testing.assert_allclose(H[:, 0, 0].real, [4.0155, 4.0746], rtol=1e-6)


def test_load_band_index_points_to_the_bank_entry_of_each_row(root):
    data = stored.load_band(root, 0.0, 16.0, 40, 2, 'training')
    bank_he = stored.band_he(root, 0.0, 16.0, 'training')
    np.testing.assert_allclose(bank_he[data['index']], data['he'], rtol=1e-6)
    H = stored.load_bank(root, 0.0, 16.0, 'training')
    np.testing.assert_allclose(H[data['index'], 0, 0].real, data['he'], rtol=1e-6)


def test_kept_rows_select_the_r_diag_vectorization():
    rng = np.random.default_rng(0)
    h = rng.standard_normal((3, 2)) + 1j * rng.standard_normal((3, 2))
    csm = h @ h.conj().T
    full = vectorize_csm(csm, False)
    np.testing.assert_array_equal(vectorize_csm(csm, True), full[kept_rows(3, True)])
    assert kept_rows(3, False).all() and kept_rows(3, True).sum() == 6


def test_r_diag_drops_the_diagonal_rows_of_y_and_a(root):
    rows = kept_rows(3, True)
    full, reduced = (stored.load_band(root, 0.0, 16.0, 20, 3, 'training', r_diag=r) for r in (False, True))
    np.testing.assert_array_equal(reduced['y'], full['y'][:, rows])
    np.testing.assert_array_equal(reduced['x'], full['x'])
    reduced_frequency = stored.load_frequency(root, 4.0, 'training', r_diag=True)['y']
    np.testing.assert_array_equal(reduced_frequency, stored.load_frequency(root, 4.0, 'training')['y'][:, rows])
    A = stored.load_bank(root, 0.0, 16.0, 'training', 'A')
    np.testing.assert_array_equal(stored.load_bank(root, 0.0, 16.0, 'training', 'A', r_diag=True), A[:, rows])
    np.testing.assert_array_equal(
        stored.load_bank(root, 0.0, 16.0, 'training', r_diag=True), stored.load_bank(root, 0.0, 16.0, 'training')
    )


def test_load_band_weights_rows_by_inverse_he(root):
    he = stored.load_band(root, 0.0, 16.0, 30, 1, 'training')['he']
    np.testing.assert_array_equal(he, stored.load_band(root, 0.0, 16.0, 30, 1, 'training')['he'])
    assert (he == np.float32(2.0078)).sum() > (he == np.float32(4.0746)).sum()


def test_stored_does_not_import_acoular():
    # A fresh interpreter, as the test session has imported Acoular already.
    code = 'import sys; from ucmf_data import stored; assert "acoular" not in sys.modules'
    subprocess.run([sys.executable, '-c', code], check=True)
