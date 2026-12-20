"""
   Main du projet  (...)
"""

#%%
import numpy as np
import matplotlib.pyplot as plt
import os
import deepinv as dinv
import torch
import re
from pathlib import Path
from HyperspectralDataset import HyperspectralDataset, MyDataset
from torchvision.transforms import ToTensor
from torch.utils.data import Dataset, DataLoader, random_split
from DCNet3D import DCNet3D
from quickplot import quickplot
from noiseEstimators import estimate_hyperspectral_noise
from inferenceRAM import inferenceRAM
from spyrit.misc.disp import imagesc

device = dinv.utils.get_device()
#device = "cpu"
print(device)
rng = torch.Generator(device=device).manual_seed(0)


#%% dossiers de données 

project_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(project_dir, "data")

x_gt_dir = os.path.join(data_dir, "data_test", "x_gt_binned")
x_tilde_dir = os.path.join(data_dir, "data_test", "x_tilde")
y_dir = os.path.join(data_dir, "data_test", "y_subsampled")
ind_dir = os.path.join(data_dir, "data_test", "ind_hadamard")

#%% test bruit
xgt1 = np.load(os.path.join(x_gt_dir, "x_gt_binned2.npy"))
xtilde1 = np.load(os.path.join(x_tilde_dir, "x_tilde2.npy"))
sigma_gt = estimate_hyperspectral_noise(xgt1)
sigma_tilde = estimate_hyperspectral_noise(xtilde1)
print(f"std estimes : gt : {sigma_gt}, tilde : {sigma_tilde}")
print(f"intensité gt : {np.sum(xgt1)}")
print(f"intensité tilde : {np.sum(xtilde1)}")

#%% test modèle RAM
'''
y_test = np.load(os.path.join(y_dir, "y_subsampled3.npy"))
y_test = np.array([y_test,y_test,y_test,y_test])
ind_test = np.load(os.path.join(ind_dir, "ind_hadamard3.npy"))
K = y_test.shape[0]
x_ram = inferenceRAM(y_test, ind_test[:K], device=device)
imagesc(x_ram.cpu().numpy()[:, :, 0], "RAM reconstruction - bande 0")
#quickplot(x_ram, title="avec modele RAM")
'''
#%% CREATION DU DATASET (forme : (x_tilde, x_gt))

#on instancie le dataset depuis la classe Dataset
dataset = MyDataset(x_tilde_dir, x_gt_dir)

batch_size = 1
lr = 0.0001

n_train = int(0.8 * len(dataset))
n_test  = len(dataset) - n_train
train_set, test_set = random_split( #TODO : lire la doc de random_split
    dataset, [n_train, n_test],
    generator=torch.Generator().manual_seed(0) # même séparation à chaque lancement
)

#création des DataLoader qui sont des itérables des données du dataset (on peut utiliser next(iter))
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False) #train loader rajoute tout seul une dimension de batch


#%% affichages de vérification

print("__________ infos sur les données  __________")
x_tilde_test, x_gt_test = next(iter(train_loader))
quickplot(x_tilde_test, title="x_tilde du set d'entrainement")
quickplot(x_gt_test, title="", cmap="gray")
quickplot(x_tilde_test, title="", cmap="gray")

quickplot(x_tilde_test - x_gt_test, title="différence")

print(f"dimensions x_tilde : {x_tilde_test.shape}")
print(f"dimensions x_gt : {x_gt_test.shape}")
print("")
print(f"Taille train_set : {n_train}")
print(f"Taille test_set : {n_test}")
print("________________________________________________")


#%% modele
model = DCNet3D().to(device)
loss_fun = torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

print("__________ hyperparamètres choisis  ____________")
print(f"batch size : {batch_size}")
print(f"learning rate : {lr}")
print(f"loss function : {loss_fun}")
print("________________________________________________")
#%% tentative entrainement : squelette du code issu du tuto pytorch

nb_epochs = 1
for epoch_index in range(nb_epochs):
    running_loss = 0.
    last_loss = 0.

    # Here, we use enumerate(training_loader) instead of
    # iter(training_loader) so that we can track the batch
    # index and do some intra-epoch reporting
    for i, data in enumerate(train_loader):
        # Every data instance is an input + label pair
        x_tilde, x_gt = data
        x_tilde = x_tilde.to(device)
        x_gt = x_gt.to(device)

        # Zero your gradients for every batch!
        optimizer.zero_grad()

        # Make predictions for this batch
        outputs = model(x_tilde)

        # Compute the loss and its gradients
        loss = loss_fun(outputs, x_gt)
        loss.backward()

        # Adjust learning weights
        optimizer.step()

        # Gather data and report
        running_loss += loss.item()
        if i % 1 == 0:
            last_loss = running_loss / 1 # loss per batch
            print(f'  batch {i + 1} loss: {last_loss}')
            #tb_x = epoch_index * len(train_loader) + i + 1
            #tb_writer.add_scalar('Loss/train', last_loss, tb_x)
            running_loss = 0.


#%%
'''
dataset = HyperspectralDataset(gt_dir, retroproj_meas_dir)

# Vérification de compatibilité DeepInverse
dinv.datasets.check_dataset(dataset)
#%% création du DataLoader et petits affichages de test
device = dinv.utils.get_freer_gpu() if torch.cuda.is_available() else "cpu"

dataloader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=True
)

# Chargement d'un échantillon
sample = next(iter(dataloader))

x = sample["x"].to(device)
y = sample["y"].to(device)

print("Ground truth :", x.shape)
print("Measurement  :", y.shape)


print("GT original :", np.load(os.path.join(gt_dir, "cube0.npy")).shape)
print("Measurement :", np.load(os.path.join(retroproj_meas_dir, "y_1024_0.npy")).shape)

print("GT tensor :", x.shape)
print("Measurement tensor :", y.shape)

plt.imshow(x[0].cpu().numpy(), cmap="gray")
plt.axis("off")
plt.show()
'''