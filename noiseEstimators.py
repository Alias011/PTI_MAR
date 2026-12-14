import numpy as np
from skimage.restoration import estimate_sigma

def estimate_hyperspectral_noise(cube, ):
    """
    cube : ndarray de dimensions (H, W, L)
           H : hauteur
           W : largeur
           L : nombre de bandes spectrales
    """
    sigma = estimate_sigma(cube, channel_axis=None)
    
    sigmas_3D = np.array([
    estimate_sigma(cube[:, :, i], channel_axis=None)
    for i in range(cube.shape[2])])

    return sigma
