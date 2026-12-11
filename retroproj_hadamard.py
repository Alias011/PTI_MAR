import torch
import deepinv as dinv
from spyrit.core.meas import HadamSplit2d

def retroproj_hadamard(y, ind_hadamard, N):

    ''' calcule la retroprojection par pseudo inverse de y acquis avec des motifs de Hadamard,
        dans l'odre donné par les indices (unsplit) de ind_hadamard
        
        entrees : 
            y : numpy array de taille (K, L), où K est le nombre de mesures gardées après un éventuel sous-échantillonnage
            ind_hadamard: numpy array de dimension (K). 
            N : int, dimension spatiale 
            
        sortie :
            cube_reconstructed : numpy array de taille (N, N, L)
    '''    

    device = dinv.utils.get_freer_gpu() if torch.cuda.is_available() else "cpu"
    
    # 1. Définition de la matrice de Hadamard
    meas_spyrit = HadamSplit2d(N, device=device, reshape_output=True)

    # 2. Sélection des lignes correspondant aux mesures
    indices = torch.as_tensor(ind_hadamard, dtype=torch.long, device=device)
    H = meas_spyrit.H[indices, :]  # (M, N*N)

    # 3. Calcul du facteur de normalisation du pseudo-inverse
    norm_sq = torch.sum(H[0, :] ** 2)

    # 4. conversion en tenseur (sans transposer)
    y = torch.from_numpy(y).float().to(device)

    # 5. Rétroprojection / pseudo-inverse
    with torch.no_grad():
        x_pinv = (H.T @ y) / norm_sq

    # 6. Remise en forme : (L, N, N)
    x_pinv = x_pinv.reshape(-1, N, N)

    # 7. Retour au format cube hyperspectral NumPy : (N, N, L)
    cube_reconstructed = x_pinv.permute(1, 2, 0).cpu().numpy()

    return cube_reconstructed