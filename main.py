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
from torch.utils.tensorboard import SummaryWriter
from DCNet3D import DCNet3D
from quickplot import quickplot
from noiseEstimators import estimate_hyperspectral_noise
from inferenceRAM import inferenceRAM
from spyrit.misc.disp import imagesc
from datetime import datetime

device = dinv.utils.get_device()
#device = torch.device("cpu")
print(device)
rng = torch.Generator(device=device).manual_seed(0)

print("PyTorch :", torch.__version__)
print("CUDA disponible :", torch.cuda.is_available())
print("CUDA utilisée :", torch.version.cuda)
print("GPU :", torch.cuda.get_device_name(0))

#après diagnostic, le crash lorsqu'on utilise le GPU (qui n'arrive pas lorsqu'on force le cpu) est dû à un optimiseur des calculs de convolution de PyTorch (CuDNN)
#donc on tente de désactiver cudnn
#torch.backends.cudnn.enabled = False
#en fait il faut l'activer sinon out of memory car sous opti
torch.backends.cudnn.enabled = True


#%% dossiers de données 



project_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(project_dir, "data")
dataset_dir = os.path.join(data_dir, "goodCubes_dataset") # CHOIX DU DATASET ICI!

models_dir = os.path.join(project_dir, "models")

x_gt_dir = os.path.join(dataset_dir, "x_gt_binned")
x_tilde_dir = os.path.join(dataset_dir, "x_tilde")
y_dir = os.path.join(dataset_dir, "y_subsampled")
ind_dir = os.path.join(dataset_dir, "ind_hadamard")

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

#80-10-10
n_train = int(0.8 * len(dataset))
n_valid = np.ceil(0.1 * len(dataset))
n_test  = len(dataset) - (n_train+n_valid)
train_set, validation_set, test_set = random_split( #TODO : lire la doc de random_split
    dataset, [n_train, n_valid, n_test],
    generator=torch.Generator().manual_seed(0) # même séparation à chaque lancement
)

#création des DataLoader qui sont des itérables des données du dataset (on peut utiliser next(iter))
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
validation_loader  = DataLoader(validation_set,  batch_size=batch_size, shuffle=False) #train loader rajoute tout seul une dimension de batch
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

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
print(f"Taille valid_set : {n_valid}")
print(f"Taille test_set : {n_test}")
print("________________________________________________")


#%% modele
model = DCNet3D().to(device)
loss_fun = torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
variable_float_precision = False

print("__________ hyperparamètres choisis  ____________")
print(f"batch size : {batch_size}")
print(f"learning rate : {lr}")
print(f"loss function : {loss_fun}")
print("________________________________________________")

#%% tentative entrainement : squelette du code issu du tuto pytorch


def train_one_epoch(epoch_index, tb_writer):

    running_loss = 0.

    # Here, we use enumerate(training_loader) instead of
    # iter(training_loader) so that we can track the batch
    # index and do some intra-epoch reporting
    
    for i, data in enumerate(train_loader): #boucle des batches
        # Every data instance is an input + label pair
        x_tilde, x_gt = data
        x_tilde = x_tilde.to(device)
        x_gt = x_gt.to(device)

        # Zero your gradients for every batch!
        optimizer.zero_grad()

        ### debug cuda
        print("Entrée :", x_tilde.device, x_tilde.shape)
        print("Modèle :", next(model.parameters()).device)
        print("CuDNN disponible :", torch.backends.cudnn.is_available())
        print("CuDNN activé :", torch.backends.cudnn.enabled)
        
        if variable_float_precision:
            print("batch :", x_tilde.shape[0], x_tilde.dtype)
            libre, total = torch.cuda.mem_get_info()
            print(f"libre : {libre/1e9:.1f} / {total/1e9:.1f} Go")
            print(f"alloué par PyTorch : {torch.cuda.memory_allocated()/1e9:.1f} Go")
            with torch.autocast("cuda", dtype=torch.float16):
                outputs = model(x_tilde)
                loss = loss_fun(outputs, x_gt)
            # en dehors du bloc with
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        elif not variable_float_precision:
            # Make predictions for this batch
            outputs = model(x_tilde)
            # Compute the loss and its gradients
            loss = loss_fun(outputs, x_gt)
            loss.backward()
            # Adjust learning weights
            optimizer.step()

        # Gather data and report after each batch (in the batch loop)
        batch_loss = loss.item()
        running_loss += batch_loss #loss de l'epoch += loss du batch 
        print(f'  batch {i + 1} loss: {batch_loss}')
        tb_x = epoch_index * len(train_loader) + i + 1
        tb_writer.add_scalar('Loss/train', batch_loss, tb_x)
    
    
    avg_batches_loss = running_loss / len(train_loader) #moyenne des loss de chaque batch
    return avg_batches_loss 
#%% per-epoch activity (cf. tuto pytorch)
########################
#On utilise tensorboard (package à installer sur l'env)
#qui va ouvrir une fenêtre séparée et afficher ce qu'on lui dit d'afficher
#syntaxe : instancier un objet writer = SummaryWriter(<dossier où sera enregistré le rapport>)
#exemple d'écriture : writer.add_scalar("loss, train", loss, epoch)
#fermeture : writer.close()
#ouvrir la fenetre séparée : dans un terminal, tensorboard --logdir=runs
########################

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
writer = SummaryWriter('runs/trainingAttempt')
epoch_number = 0

nb_epochs = 10

best_vloss = 1_000_000.

if variable_float_precision:
    scaler = torch.amp.GradScaler("cuda")
    

for epoch in range(nb_epochs):
    print(f'EPOCH {epoch_number + 1}:')

    # Make sure gradient tracking is on, and do a pass over the data
    model.train(True)
    avg_loss = train_one_epoch(epoch_number, writer)

    #le petit v signifie validation 
    running_vloss = 0.0
    # Set the model to evaluation mode, disabling dropout and using population
    # statistics for batch normalization.
    model.eval()

    # Disable gradient computation and reduce memory consumption.
    #(on se fiche des gradients quand on fait une inférence, que ce soit pour validation ou test)
    with torch.no_grad():

        for i, (vinputs, vlabels) in enumerate(validation_loader):
            
            #charger l'entrée et le gt
            vinputs = vinputs.to(device)
            vlabels = vlabels.to(device)
            
            #puis on calcule la sortie et la loss
            if variable_float_precision:
                with torch.autocast("cuda", dtype=torch.float16):
                    voutputs = model(vinputs)
                    running_vloss += loss_fun(voutputs, vlabels).item()
            elif not variable_float_precision:
                voutputs = model(vinputs)
                running_vloss += loss_fun(voutputs, vlabels).item()

    avg_vloss = running_vloss / (i + 1)
    print(f'LOSS train {avg_loss} valid {avg_vloss}')

    # Log the running loss averaged per batch
    # for both training and validation
    writer.add_scalars('Training vs. Validation Loss',
                    { 'Training' : avg_loss, 'Validation' : avg_vloss },
                    epoch_number + 1)
    writer.flush()

    # Track best performance, and save the model's state
    if avg_vloss < best_vloss:
        best_vloss = avg_vloss
        model_path = os.path.join(models_dir,f'model_{timestamp}_{epoch_number}')
        torch.save(model.state_dict(), model_path)

    epoch_number += 1
last_model_path = model_path

#%% charger le modèle et le tester sur les échantillons test
saved_model = DCNet3D()
saved_model.load_state_dict(torch.load(last_model_path))
saved_model.eval() #cette ligne est nécessaire avant de faire une inférence

for i, data_test in enumerate(test_loader):
    x_tilde, x_gt = data_test
    x_hat = saved_model.forward(x_tilde)
    x_hat_squeeze = x_hat.squeeze((0,1))
    x_gt_squeeze = x_gt.squeeze((0,1))
    x_tilde_squeeze = x_tilde.squeeze((0,1))
    
    quickplot(x_gt_squeeze, title=f"$test {i+1}: x* $")
    quickplot(x_tilde_squeeze, title=f"$test {i+1}: \tilde x$")
    quickplot(x_hat_squeeze.detach().numpy(), title=f"$test {i+1}: \widehat x$") #TODO : comprendre pourquoi ya besoin de faire detach
    print(f"loss {i+1}: {loss_fun(x_gt_squeeze,x_hat_squeeze)}")
    print(f"MSE retroproj {i+1}: {loss_fun(x_tilde_squeeze,x_hat_squeeze)}\n")
