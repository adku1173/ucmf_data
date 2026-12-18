"""Dictionary-reduction masks of the existing CSM for every He, as Acoular's reductions compute them."""

import acoular as ac
from acoupipe.datasets import Dataset

from ucmf_data import Config, Parameters
from ucmf_data.features import frequencies, nominal_transfer, steering

import numpy as np

HE = [8.0, 4.0, 16.0]  # unsorted


def test_steering_transfer_is_the_nominal_transfer():
    parameters = Parameters(he=HE)
    for f, h in zip(frequencies(parameters), nominal_transfer(parameters), strict=True):
        np.testing.assert_allclose(steering(parameters).transfer(f).T, h, rtol=1e-12)


def test_masks_match_acoular_in_original_order():
    parameters = Parameters(he=HE)
    features = ['csm', 'source_strength', 'cg2_mask', 'drae_mask', 'drpe_mask']
    result = next(Dataset(config=Config(parameters=parameters)).generate(features=features, size=1, progress_bar=False))
    n = result['source_strength'].shape[-1]
    reductions = {'cg2_mask': (ac.CG2, {}), 'drae_mask': (ac.DRAE, {'n': n}), 'drpe_mask': (ac.DRPE, {'n': n})}
    for name, (reduction, traits) in reductions.items():
        expected = [
            reduction(
                steer=steering(parameters),
                freq_data=ac.PowerSpectraImport(csm=c[None], frequencies=f),
                freq=f,
                **traits,
            ).mask
            for c, f in zip(result['csm'], frequencies(parameters), strict=True)
        ]
        assert result[name].dtype == bool and result[name].shape == (len(HE), parameters.focus_grid.shape[1])
        assert not result[name].all()  # the reduction removes points
        np.testing.assert_array_equal(result[name], expected)
