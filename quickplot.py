import numpy as np
import matplotlib.pyplot as plt
def quickplot(x, title="pas de titre spécifié", coupe=None):
    
    if type(x) != np.ndarray:
        x = x.cpu().numpy()
        x = np.squeeze(x)
        
        
    
    if coupe is not None:
        plt.figure()
        plt.imshow(x[:,:,coupe])
        plt.title(title)
    else:
        plt.figure()
        plt.imshow(np.mean(x, axis=-1))
        plt.title(title)
        
