"""Write one dataset per FFT bin. The test split covers all bins from the first with
He >= 2 up to the last below Nyquist; training and validation cover the bins with
4 <= He <= 16 plus these first and last bins.

Run with: uv run python -m ucmf_data.store_training_xy [training] [validation] [test]

Without arguments all splits are written. Every frequency is simulated on its own and
written to ``OUT/he_<He>/``: training and validation hold the lean features y and x as
one uncompressed float32 .npy file each, in the directories ``<split>_y/`` (N, M) and
``<split>_x/`` (N, N_grid), so one frequency loads with a single sequential read. Rows
of y and x correspond; their order is arbitrary. The test split is written once, as
``test.h5`` holding TEST_FEATURES column-wise in the order of idx (see write_test): the
evaluation needs y, x, the source strengths and locations for the level errors, the
CLEAN-SC baseline and the dictionary-reduction masks of the same scene, and loads them with a
few reads. y and A use the full vectorization (r_diag=False); r_diag=True selects rows of both.
``meta.npz`` holds A, the nominal transfer H for the operators built from H, and the settings
of the frequency.

A split is complete once all its outputs exist: they are written into a staging
directory and moved into place afterwards, so an interrupted run continues with the
first incomplete split. Generation is parallelized with Ray across ``GEN_WORKERS``
workers.
"""

import argparse
import os
import shutil

# Keep every Ray worker single-threaded (see DistributedPipeline warning).
for _var in ('NUMBA_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')
# Ray workers use this interpreter instead of re-running `uv run` in a copied working directory,
# where the relative path source ../ucmf does not resolve. Ray reads it when first imported.
os.environ.setdefault('RAY_ENABLE_UV_RUN_RUNTIME_ENV', '0')

from acoupipe.datasets import Dataset

from ucmf_data import Config, Parameters
from ucmf_data.features import frequencies, nominal_transfer, sensing_matrix

import h5py
import numpy as np
import ray

OUT = '/mnt/data/kujawski/promotion/synthetic'
TRAIN_SIZE = 1_000_000  # 1_000_000 for the full dataset
VAL_SIZE = 10_000
TEST_SIZE = 12_600
TASKS = os.cpu_count()
# Leave CPUs free for the downstream write stage; otherwise the generation actor
# pool holds every CPU and the write stage starves (deadlock).
GEN_WORKERS = max(1, TASKS - 8)
SAMPLES_PER_TASK = 64
DATASET_SEED = 0
FEATURES = ('y', 'x')
TEST_FEATURES = ('x', 'y', 'cleansc', 'source_strength', 'source_locations', 'cg2_mask', 'drae_mask', 'drpe_mask')
SIZES = {'training': TRAIN_SIZE, 'validation': VAL_SIZE, 'test': TEST_SIZE}


def he_axis(parameters):
    """FFT-bin Helmholtz numbers from the first with He >= 2 up to the last below Nyquist."""
    step = parameters.fs / parameters.block_size * parameters.aperture / parameters.c
    return np.arange(int(np.ceil(2.0 / step)), parameters.block_size // 2) * step


def in_split(he, split):
    """Mask of the bins of he_axis written for a split: test all of them, training and
    validation those with 4 <= He <= 16 plus the first and the last."""
    if split == 'test':
        return np.ones(he.size, dtype=bool)
    mask = (he >= 4.0) & (he <= 16.0)
    mask[[0, -1]] = True
    return mask


def single_frequency(batch):
    """Drop the frequency axis of the one-frequency features and cast them to float32."""
    return {feature: batch[feature][:, 0].astype(np.float32) for feature in FEATURES}


def write_split(dataset, split, size, path):
    """Generate a split once and write y and x as one .npy file each, with corresponding rows."""
    rows = dataset.get_ray_dataset(list(FEATURES), size=size, split=split)
    rows = rows.map_batches(single_frequency, batch_format='numpy').repartition(1).materialize()
    for feature in FEATURES:
        rows.write_numpy(os.path.join(path, f'{split}_{feature}'), column=feature)


def padded(arrays, j_max):
    """Stack arrays (..., J) of different J into (N, ..., j_max), NaN beyond the J of each."""
    out = np.full((len(arrays), *arrays[0].shape[:-1], j_max), np.nan)
    for row, array in zip(out, arrays, strict=True):
        row[..., : array.shape[-1]] = array
    return out


def write_test(dataset, size, name):
    """Generate the test split once and write it column-wise to the HDF5 file name, float64 but the bool masks.

    Rows follow idx (N,). x, y, cleansc and the masks lose the frequency axis; source_strength
    (N, J_max) and source_locations (N, 3, J_max) are NaN beyond the source count of a scene,
    J_max the largest count of the split.
    """
    rows = dataset.get_ray_dataset(list(TEST_FEATURES), size=size, split='test').take_all()
    rows = sorted(rows, key=lambda row: row['idx'])
    strength = [row['source_strength'][0] for row in rows]
    j_max = max(values.size for values in strength)
    with h5py.File(name, 'w') as file:
        file['idx'] = np.array([row['idx'] for row in rows])
        for feature in ('x', 'y', 'cleansc', 'cg2_mask', 'drae_mask', 'drpe_mask'):
            file[feature] = np.stack([row[feature][0] for row in rows])
        file['source_strength'] = padded(strength, j_max)
        file['source_locations'] = padded([row['source_locations'] for row in rows], j_max)


def split_outputs(split):
    """Names of the files and directories a split writes into the frequency directory."""
    if split == 'test':
        return ['test.h5']
    return [f'{split}_{feature}' for feature in FEATURES]


def is_complete(path, split):
    """Whether all outputs of a split exist in the frequency directory."""
    return all(os.path.exists(os.path.join(path, name)) for name in split_outputs(split))


def store_split(dataset, split, path):
    """Write all outputs of a split into a staging directory, then move them into path."""
    staging = os.path.join(path, f'.{split}.partial')
    shutil.rmtree(staging, ignore_errors=True)
    if split == 'test':
        os.makedirs(staging)
        write_test(dataset, SIZES[split], os.path.join(staging, 'test.h5'))
    else:
        write_split(dataset, split, SIZES[split], staging)
    for name in split_outputs(split):
        target = os.path.join(path, name)
        if os.path.isdir(target):
            shutil.rmtree(target)
        os.replace(os.path.join(staging, name), target)
    os.rmdir(staging)


def write_frequency(he, path, splits):
    """Simulate and write the incomplete ones of the given splits of one He bin, then meta.npz."""
    pending = [split for split in splits if not is_complete(path, split)]
    if not pending:
        return
    os.makedirs(path, exist_ok=True)
    parameters = Parameters(he=he)
    dataset = Dataset(
        config=Config(parameters=parameters), tasks=GEN_WORKERS, samples_per_task=SAMPLES_PER_TASK, seed=DATASET_SEED
    )
    for split in pending:
        store_split(dataset, split, path)
    np.savez(
        os.path.join(path, 'meta.npz'),
        A=sensing_matrix(parameters, {})[0].astype(np.float32),  # (M_eff, N_grid)
        H=nominal_transfer(parameters)[0].astype(np.complex64),  # (M, N_grid)
        r_diag=parameters.r_diag,
        he=np.float32(he),
        frequency=np.float32(frequencies(parameters)[0]),
        dataset_seed=DATASET_SEED,
        nsources=parameters.nsources,
        snr_db=parameters.snr_db,
        block_size=parameters.block_size,
        fs=parameters.fs,
        n_mics=parameters.num_mics,
        aperture=parameters.aperture,
        c=parameters.c,
    )


def parse_splits():
    """Splits named on the command line in the order of SIZES; all splits if none is named."""
    parser = argparse.ArgumentParser(description='Write the single-frequency datasets.')
    parser.add_argument('splits', nargs='*', choices=list(SIZES), help='splits to write (default: all)')
    named = parser.parse_args().splits
    return [split for split in SIZES if split in named or not named]


def main():
    splits = parse_splits()
    ray.init(num_cpus=TASKS, ignore_reinit_error=True)
    he = he_axis(Parameters())
    masks = {split: in_split(he, split) for split in splits}
    for i, value in enumerate(he):
        chosen = [split for split in splits if masks[split][i]]
        if chosen:
            write_frequency(value, os.path.join(OUT, f'he_{value:07.4f}'), chosen)


if __name__ == '__main__':
    main()
