from torch import nn
import torch
from torch.nn.functional import interpolate


class DCNet3D(nn.Module):
    
    def __init__(self, k_size=3):
        super().__init__()
        self.k_size = k_size
        
        self.enc1 = self.doubleConv3d(1,32,64)
        self.enc2 = self.doubleConv3d(64,64,128)
        self.enc3 = self.doubleConv3d(128,128,256)
        self.bott = self.doubleConv3d(256,256,512)
        self.dec3 = self.doubleConv3d(512+256,256,256)      #512 = sortie du bottleneck, 256 = canaux de enc3
        self.dec2 = self.doubleConv3d(256+128, 128, 128)    #256 = sortie de dec3, 128 = canaux de en enc2
        self.dec1 = self.doubleConv3d(128+64,64,64)         #128 = sortie de dec2, 64 = canaux de en enc1
        self.out = nn.Conv3d(64,1, kernel_size=k_size, padding=1) #TODO : VERIFIER SI CETTE COUCHE A LES BONS PARAMETRES !!!
        self.pool = nn.MaxPool3d(2)
        
    def doubleConv3d(self, cin, cmid, cout):
        padding=1
        stride=1 #avec padding et stride de 1, on garde les dimensions entre chaque couche 3x3 (pour Nx, Ny et L). C'est le pooling qui divise ces dimensions par 2.
        return nn.Sequential(
            nn.Conv3d(cin, cmid, self.k_size, padding=padding, stride=stride),
            nn.Conv3d(cmid, cout, self.k_size,padding=padding, stride=stride) # ajouter ReLU dans double convolution ? nn.ReLU(inplace=True),
            )
    
    #fonction pour s'assurer que les dimensions des données qu'on concatène sont cohérentes lors des skipconnections
    def up(self, x_dec, x_enc):
        #ATTENTION interpolate  appelée ainsi suppose que la première dimension est une dimension de batch
        #x_enc.shape[2:] = les dimensions du cube à la profondeur de correspondante de l'encodeur (1, 2 ou 3)
        return interpolate(x_dec, size=x_enc.shape[2:], mode="nearest")
    
    def forward(self, x):   # x : (B, 1, 10, 64, 64)
    
        #première couche : rétroprojection (pseudoinverse)
        
    
        #encodeur : on garde les variables intermédiaires pour skip plus tard
        x1 = self.enc1(x)                       # (64, 64, 64, 512)
        x2 = self.enc2(self.pool(x1))           # (128, 32, 32, 256) le pooling 2x2 divise par deux chaque dimension du cube
        x3 = self.enc3(self.pool(x2))           # (256, 16, 16, 128)  et les couches de l'encodeur multiplient par deux le nombre de canaux
        
        #BOTTLENECK
        xb = self.bott(self.pool(x3))           # (512, 8, 8, 64)
        
        #decodeur : concatenations des homologues de l'encodeur sur la dimension des canaux de features (dim=1)
        d3 = self.dec3(torch.cat([self.up(xb, x3), x3], dim=1)) #cat(512 canaux du bottleneck et 256 canaux du skip (x3 ici))) le tout décodé pour rendre 256 canaux
        d2 = self.dec2(torch.cat([self.up(d3, x2), x2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2, x1), x1], dim=1))
        '''
        d3 = self.dec3(torch.cat([xb, x3], dim=0)) #cat(512 canaux du bottleneck et 256 canaux du skip (x3 ici))) le tout décodé pour rendre 256 canaux
        d2 = self.dec2(torch.cat([d3, x2], dim=0))
        d1 = self.dec1(torch.cat([d2, x1], dim=0))
        '''
        return self.out(d1)                     # (B, 1, 10, 64, 64)