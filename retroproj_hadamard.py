import torch
import deepinv as dinv
from spyrit.core.meas import HadamSplit2d
from quickplot import quickplot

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
    
    #definition opérateur spyrit
    meas_spyrit = HadamSplit2d(N, device=device, reshape_output=True)

    #conversion des indices et de y en tenseurs pytorch
    ind = torch.as_tensor(ind_hadamard, dtype=torch.long, device=device)
    y = torch.as_tensor(y, dtype=torch.float32, device=device) 
    
    #definition de l'opérateur deepinv : on remplit de zéros les lignes de la matrice pour les indices absents de ind
    physics = dinv.physics.LinearPhysics(
        A=lambda x: meas_spyrit.measure_H(x)[..., ind],
        A_adjoint=lambda y: meas_spyrit.unvectorize(
            meas_spyrit.adjoint_H(y.new_zeros(*y.shape[:-1], N * N).index_copy(-1, ind, y))),) #TODO : comprendre en détail cette ligne A_adjoint
    
    #calcul pseudo du pseudo inverse avec notre matrice remplie de zéros sur les bonnes lignes
    x_pinv = physics.A_dagger(y.T) / N**2 #TODO : vérifier théoriquement si cette normalisation est la bonne
    
    #permutation et conversion numpy du résultat
    x_pinv = x_pinv.permute(1, 2, 0) #(L, N, N) -> (N, N, L)
    cube_reconstructed = x_pinv.cpu().numpy()
    quickplot(cube_reconstructed)
        
    return cube_reconstructed