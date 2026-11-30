"""Load the single-frequency datasets written by ``store_training_xy``.

The splits cover different frequencies (test more than training and validation), so
every lookup is per split: a frequency is stored for a split if its directory
``he_<He>/`` holds ``meta.npz`` and the directories ``<split>_y/`` and ``<split>_x/``,
or ``test.h5`` for the test split. Training and validation load with ``load_frequency``
and ``load_band``, the test split with ``load_test``.
Arrays are returned as float32 NumPy arrays; rows of y and x correspond. The files hold
the full vectorization (r_diag=False); r_diag=True drops the CSM diagonal rows of y and A
while loading (kept_rows). H is independent of r_diag, which ucmf's CMF operators take.

A band of frequencies is a bank of dictionaries for training: ``load_bank`` stacks one
dictionary per frequency of the band, and ``load_band`` gives every row the position
``index`` of its frequency in that bank (both ordered by ``band_he`` of the same split).
"""

from math import isqrt
from pathlib import Path

from ucmf_data.vectorization import kept_rows

import h5py
import numpy as np

FEATURES = ('y', 'x')


def holds_split(directory, split):
    """Whether a frequency directory holds meta.npz and the files of a split (test: test.h5)."""
    files = ['test.h5'] if split == 'test' else [f'{split}_{feature}' for feature in FEATURES]
    return all((directory / name).exists() for name in ['meta.npz', *files])


def stored_he(root, split):
    """Sorted Helmholtz numbers of all frequencies under root stored for a split."""
    return np.array(
        sorted(float(directory.name[3:]) for directory in Path(root).glob('he_*') if holds_split(directory, split))
    )


def frequency_dir(root, he, split):
    """Directory of the frequency stored for a split nearest to he; it also holds meta.npz."""
    axis = stored_he(root, split)
    return directory_of(root, axis[np.argmin(np.abs(axis - he))])


def directory_of(root, he):
    """Directory of the stored frequency he, as listed by stored_he."""
    return Path(root) / f'he_{he:07.4f}'


def read(directory, split, feature):
    """Memory-map the single .npy file of one split and feature."""
    (file,) = (Path(directory) / f'{split}_{feature}').glob('*.npy')
    return np.load(file, mmap_mode='r')


def read_rows(directory, split, feature, size=None, r_diag=False):
    """Read the first size rows (all for None) of one split and feature; y without diagonal for r_diag."""
    array = read(directory, split, feature)[:size]
    if feature == 'y':
        return array[:, kept_rows(isqrt(array.shape[1]), r_diag)]
    return np.array(array)


def load_frequency(root, he, split, r_diag=False):
    """Load all rows of the stored frequency nearest to he as {'y': (N, M_eff), 'x': (N, N_grid)}."""
    directory = frequency_dir(root, he, split)
    return {feature: read_rows(directory, split, feature, r_diag=r_diag) for feature in FEATURES}


def load_test(root, he):
    """Load test.h5 of the test frequency nearest to he, as float32 arrays in the order of idx.

    Returns idx (N,), y (N, M), x (N, N_grid), cleansc (N, N_grid), source_strength (N, J_max)
    and source_locations (N, 3, J_max); J_max is the largest source count, the missing sources
    of a scene are NaN.
    """
    with h5py.File(frequency_dir(root, he, 'test') / 'test.h5', 'r') as file:
        groups = sorted(file.values(), key=lambda group: int(group['idx'][()]))
        scenes = [{name: dataset[()] for name, dataset in group.items()} for group in groups]
    j_max = max(scene['source_strength'].shape[-1] for scene in scenes)
    strength = np.full((len(scenes), j_max), np.nan, dtype=np.float32)
    locations = np.full((len(scenes), 3, j_max), np.nan, dtype=np.float32)
    for i, scene in enumerate(scenes):
        j = scene['source_strength'].shape[-1]
        strength[i, :j] = scene['source_strength'][0]
        locations[i, :, :j] = scene['source_locations']
    data = {name: np.stack([scene[name][0] for scene in scenes]).astype(np.float32) for name in ('y', 'x', 'cleansc')}
    return {
        'idx': np.array([scene['idx'] for scene in scenes]),
        **data,
        'source_strength': strength,
        'source_locations': locations,
    }


def band_he(root, lo, hi, split):
    """Ascending Helmholtz numbers of the frequencies stored for a split with lo <= He <= hi; the bank order."""
    axis = stored_he(root, split)
    return axis[(axis >= lo) & (axis <= hi)]


def load_bank(root, lo, hi, split, feature='H', r_diag=False):
    """Stack one dictionary per frequency of the band of a split, in the order of band_he.

    feature 'H' gives the nominal transfer (K, M, N_grid) complex64 for ucmf's CMF
    operators (independent of r_diag), 'A' the dense sensing matrix (K, M_eff, N_grid)
    float32 for MatrixMult, without the diagonal rows for r_diag.
    """
    arrays = []
    for he in band_he(root, lo, hi, split):
        with np.load(directory_of(root, he) / 'meta.npz') as meta:
            arrays.append(meta[feature])
    bank = np.stack(arrays)
    return bank[:, kept_rows(isqrt(bank.shape[1]), r_diag)] if feature == 'A' else bank


def load_band(root, lo, hi, size, seed, split, r_diag=False):
    """Load size rows of the frequencies stored for a split with lo <= He <= hi.

    The number of rows per frequency is drawn with weights 1/He (log-uniform in He,
    as the bins are equally spaced); each frequency contributes the first rows of its
    files, so it is read as one contiguous block. Rows are grouped by frequency and
    'he' (size,) holds the frequency of each row. Each frequency must hold at least
    the drawn number of rows. 'index' (size,) holds the position of each row's frequency
    in band_he, i.e. its entry in the bank of load_bank. r_diag drops the diagonal rows of y.
    """
    band = band_he(root, lo, hi, split)
    weights = 1.0 / band
    counts = np.random.default_rng(seed).multinomial(size, weights / weights.sum())
    data = {
        feature: np.concatenate(
            [read_rows(directory_of(root, he), split, feature, n, r_diag) for he, n in zip(band, counts, strict=True)]
        )
        for feature in FEATURES
    }
    data['he'] = np.repeat(band, counts).astype(np.float32)
    data['index'] = np.repeat(np.arange(band.size), counts)
    return data
