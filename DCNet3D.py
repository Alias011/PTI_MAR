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
        self.bott = self.doubleConv3d(256,526,512)
        self.dec3 = self.doubleConv3d(512+256,256,256)
        self.dec2 = self.doubleConv3d(256+128, 128, 128)
        self.dec1 = self.doubleConv3d(128+64,64,64)
        self.out = nn.Conv3d(128+64,64, kernel_size=k_size, padding=1) #TODO : VERIFIER SI CETTE COUCHE A LES BONS PARAMETRES !!!
        self.pool = nn.MaxPool3d(2)
        
    def doubleConv3d(self, cin, cmid, cout):
        return nn.Sequential(nn.Conv3d(cin, cmid, self.k_size), nn.Conv3d(cmid, cout, self.k_size))
    
    #fonction pour s'assurer que les dimensions des données qu'on concatène sont cohérentes lors des skipconnections
    def up(self, x_dec, x_enc):
        #skip.shape[2:] = les dimensions L, Nx, Ny 
        return interpolate(x_dec, size=x_enc.shape[2:], mode="nearest")
    
    def forward(self, x):   # x : (B, 1, 10, 64, 64)
    
        #première couche : rétroprojection (pseudoinverse)
        
    
        #encodeur : on garde les variables intermédiaires pour skip plus tard
        x1 = self.enc1(x)                       # (B, 64, 10, 64, 64)
        x2 = self.enc2(self.pool(x1))           # (B, 128, 5, 32, 32)
        x3 = self.enc3(self.pool(x2))           # (B, 256, 2, 16, 16)
        xb = self.bott(self.pool(x3))           # (B, 512, 1, 8, 8)
        #decodeur : concatenations des homologues de l'encodeur sur la dimension des canaux de features (dim=1)
        d3 = self.dec3(torch.cat([self.up(xb, x3), x3], dim=1))
        d2 = self.dec2(torch.cat([self.up(d3, x2), x2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2, x1), x1], dim=1))
        
        return self.out(d1)                     # (B, 1, 10, 64, 64)