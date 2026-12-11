# -*- coding: utf-8 -*-
"""
Module permettant de récupérer les données des cubes
"""

import numpy as np
import torch
import deepinv as dinv
from metadata_SPC2D import AcquisitionParameters, read_metadata
from spyrit.core.meas import HadamSplit2d

#import re #reordering part

def get_AcquisitionParameters(meta_data_file : str) -> AcquisitionParameters :
    _, acquisition_parameters, _, _ = read_metadata(meta_data_file)
    return acquisition_parameters

def get_reordered_unsplit_measures(spectral_data_file : str, acquisition_parameters : AcquisitionParameters) -> tuple [np.ndarray, np.ndarray] :
    """Permet de récupérer les mesures spectral, la matrice H

    Args:
        spectral_data_file (str): lien vers le fichier des données spectral
        meta_data_file (str): lien vers le fichie des métas données

    Returns:
        m_unsplit (np.ndarray) : Matrice y
        ind_hadamard (np.ndarray) : indices ordonnées de l'acquisition
    """
    
    # Get spectral data
    raw_data = np.load(spectral_data_file, allow_pickle=True)["spectral_data"]
    P, L = raw_data.shape

    print("reordering and unsplitting raw measures...")

    #reordering & unsplit
    order = acquisition_parameters.patterns # order of acquisition patterns
    ind = np.array(order) # corresponding acquisition rows

    m_reordered = np.zeros((P, L)) # create space first
    m_reordered[ind, :]  = raw_data # place rows of m_unsplit following order of ind :)
    m_unsplit = m_reordered[0::2, :] - m_reordered[1::2, :]

    ind_hadamard = np.array(ind[0::2])//2
    
    print("raw_data: ", raw_data.shape)
    print("m_reordered: ", m_reordered.shape)
    print("m_unsplit: ", m_unsplit.shape)
    
    print("done.")
    
    
    return m_unsplit, ind_hadamard

def get_reconstructed_gt(y_full: np.ndarray, acquisition_parameters : AcquisitionParameters) -> np.ndarray: 
    
    #reconstruire les gt par pseudo-inverse
    print("reconstructing gt cube...")
    
    y_raw = y_full
    P, L = y_raw.shape

    #Get pattern order
    N = acquisition_parameters.pattern_dimension_x  # probably np.sqrt(P//2) for uncompressed sensing (? right)

    #N = 64
    # Mesures complètes, réordonnées et déjà unsplit
    
    L = y_raw.shape[1]
    
    device = dinv.utils.get_freer_gpu() if torch.cuda.is_available() else "cpu"
    
    # 1. Définition de l'opérateur Hadamard Spyrit
    meas_spyrit = HadamSplit2d(N, device=device, reshape_output=True)
    
    # 2. Normalisation
    norm = torch.linalg.norm(meas_spyrit.H, ord=2)
    print(f"norm = {norm}")

    # 3. Création de l'opérateur DeepInv
    meas_deepinv = dinv.physics.LinearPhysics(
        A=lambda x: meas_spyrit.measure_H(x) / norm,
        A_adjoint=lambda y: meas_spyrit.unvectorize(
            meas_spyrit.adjoint_H(y) / norm
        ),
    )
    
    # 4. Mise en forme des mesures
    # (L, 1, N*N) : une bande spectrale par élément du batch
    y = torch.from_numpy(y_raw.T).float().to(device)
    y = y.reshape(L, 1, N*N)
    
    # 5. Reconstruction par pseudo-inverse
    with torch.no_grad():
        x_pinv = meas_deepinv.A_dagger(y / norm)
    
    # Dimensions : (L, 1, N, N)
    x_pinv = x_pinv[:, 0, :, :]
    
    # 6. Retour au format cube hyperspectral FORMAT NUMPY ! PAS TENSEUR !
    cube_reconstructed = x_pinv.permute(1, 2, 0).cpu().numpy()
    
    print("done.")
    print(f"shape of reconstructed cube :{cube_reconstructed.shape}")
    # (64, 64, L)    
    # (N, N, L)  
    
    return cube_reconstructed

if __name__=="__main__":
    
    import os
    
    raw_data_dir = os.path.dirname(os.path.abspath(__file__))
    spectral_data_file = os.path.join(raw_data_dir, "data", "tests_downloaded", "tomato_slice_2_zoomx2_spectraldata.npz")
    meta_data_file = os.path.join(raw_data_dir, "data", "tests_downloaded", "tomato_slice_2_zoomx2_metadata.json")
    
    acquisition_parameters = get_AcquisitionParameters(meta_data_file)
    y_full, ind_hadamard = get_reordered_unsplit_measures(spectral_data_file, acquisition_parameters)
    
    #print(y_full)
    #print(ind_hadamard)
    
    #np.save(os.path.join(raw_data_dir, "data", "tests_downloaded", "tomato_slice_2_zoomx2_y_full.npy"), y)
    
    cube_reconstructed = get_reconstructed_gt(y_full, acquisition_parameters)
    
    #print(cube_reconstructed)
    #print(type(cube_reconstructed))
    #print(cube_reconstructed.shape)
        
    