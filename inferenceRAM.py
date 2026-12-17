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
            
            print(y_l / norm)
            reconstructions.append(x_l[0, 0].to(device))
            print("norm:", norm.item() if torch.is_tensor(norm) else norm)
            print("y_l min/max/nan:", y_l.min().item(), y_l.max().item(), torch.isnan(y_l).any().item())
            scaled_y = y_l / norm
            print("scaled_y min/max/nan:", scaled_y.min().item(), scaled_y.max().item(), torch.isnan(scaled_y).any().item())


    # Empilement des reconstructions spectrales
    x_test = torch.randn(1, 1, N, N, device=device)
    print("adjointness diff:", meas_deepinv.adjointness_test(x_test))

    def hook_fn(module, inp, out):
        if torch.is_tensor(out) and torch.isnan(out).any():
            print("NaN apparu dans :", module.__class__.__name__)

    hooks = [m.register_forward_hook(hook_fn) for m in model_ram.modules()]
    with torch.no_grad():
        x_l = model_ram(scaled_y, meas_deepinv)
    for h in hooks:
        h.remove()


    x_ram = torch.stack(reconstructions, dim=-1)


    return x_ram