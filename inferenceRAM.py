import numpy as np
import deepinv as dinv
import torch
from spyrit.core.meas import HadamSplit2d


def inferenceRAM(y: np.ndarray, ind_hadamard, device, N=64):

    y = torch.from_numpy(y).to(device=device, dtype=torch.float32)
    M, L = y.shape

    ind = torch.as_tensor(ind_hadamard, dtype=torch.long, device=device)

    meas_spyrit = HadamSplit2d(N, device=device, reshape_output=True)

    norm = torch.linalg.norm(meas_spyrit.H, ord=2)
    
    '''
    meas_deepinv = dinv.physics.LinearPhysics(
        A=lambda x: meas_spyrit.measure_H(x)[..., ind],
        A_adjoint=lambda y: meas_spyrit.unvectorize(
            meas_spyrit.adjoint_H(y.new_zeros(*y.shape[:-1], N * N).index_copy(-1, ind, y))),device=device)
    '''
    meas_deepinv = dinv.physics.LinearPhysics(
        lambda y: meas_spyrit.measure_H(y) / norm,
        A_adjoint=lambda y: meas_spyrit.unvectorize(meas_spyrit.adjoint_H(y) / norm),
    )

    model_ram = dinv.models.RAM(pretrained=True, device=device)
    model_ram.sigma_threshold = 1e-1

    reconstructions = []

    with torch.no_grad():

        for l in range(1):

            # Extraction des mesures d'une longueur d'onde
            y_l = y[:, l].view(1, 1, M)

            # Reconstruction
            x_l = model_ram(y_l / norm, meas_deepinv)

            reconstructions.append(x_l[0, 0].to(device))

    # Empilement des reconstructions spectrales
    x_ram = torch.stack(reconstructions, dim=-1)


    return x_ram