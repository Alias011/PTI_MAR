"""
  module pre-processing qui sert à : prépare les données pour le réseau.
    et les placer dans un dossier cible sous format de tableau numpy avec un document npy contenant les paramètres
"""

import os
import numpy as np
from Loaders import get_AcquisitionParameters, get_unsplit_measures_and_indices, get_reconstructed_gt, get_x_tilde
from pathlib import Path
import csv

def preprocessing(name_spectral_data_file : str, name_meta_data_file : str, bin_number : int, K : int, name_destination_dir : str, name_raw_data_dir : str) -> None:
    """Fonction de prép-processing permet de sauvegarder dans un repertoire de destination 
    contenant trois repertoires avec le x le y et le h contenant leur valeur en .npy


    Args:
        name_spectral_data_file (str): nom du fichier du spectre des données
        name_meta_data_file (str): nom du fichier des méta données
        bin_number (int): entier représentant la compression sur les longueurs d'ondes
        K (int): entier représantant le nombre du subsampled
        name_destination_dir (str): nom du fichier de destination (sous-dossier de data)
        name_raw_data_dir (str) : nom du fichier où sont stockées les données brutes (sous-dossier de data)
    """

    project_dir = os.path.dirname(os.path.abspath(__file__))
    #REPERTOIRE A CHANGER SELON LA OU SONT LES DONNEES A TRAITER
    raw_data_dir = os.path.join(project_dir, "data", name_raw_data_dir)
    destination_dir = os.path.join(project_dir, "data", name_destination_dir)

    spectral_data_file = os.path.join(raw_data_dir, name_spectral_data_file)
    meta_data_file = os.path.join(raw_data_dir, name_meta_data_file)

    destination_path = Path(destination_dir)
    parameter_file =  destination_path / "parameters.npy"
    
    #vérification des paramétres dans le dossier de sortie
    if destination_path.exists():
        if parameter_file.exists():
            parameters_save = np.load(parameter_file, allow_pickle=True)
            if bin_number != parameters_save[0] or K != parameters_save[1]:
                print("Erreur, pas les bons paramètres dans le dossier de sortie !!!!")
                raise ValueError
    
    #Récupération des paramètres d'acquisitions
    acquisition_parameters = get_AcquisitionParameters(meta_data_file)

     #recuperer, reordonnancer et unsplitter les mesures
    y_full, ind_hadamard = get_unsplit_measures_and_indices(spectral_data_file, acquisition_parameters)
    
    #court circuiter les indices
    #ind_hadamard = np.arange(64**2)
    

    #reconstruire les ground truths avec un pseudoinverse (hadamard) sur y_full 
    x_gt_full = get_reconstructed_gt(y_full, ind_hadamard, acquisition_parameters)
    

    #bin des mesures et des gt (ON BIN SUR AXE 0 POUR x, puis on permute pour avoir (Nx,Ny,L))
    print("binning x...")
    x_gt_binned = x_gt_full.reshape(x_gt_full.shape[0], x_gt_full.shape[1], x_gt_full.shape[2]//bin_number, bin_number).sum(axis=-1)
    print("done. \n")
    print("binning y...")
    y_binned = y_full.reshape(y_full.shape[0], y_full.shape[1]//bin_number, bin_number).sum(axis=-1)
    print("done. \n")

    #downsample des mesures
    print("subsampling y...")
    y_subsampled = y_binned[0:K, :]
    print("done. \n")
    
    
    #construction des cubes retroprojetes avec les y sous-echantillonnes x_tilde
    x_tilde = get_x_tilde(y_subsampled, ind_hadamard[:K], acquisition_parameters)
    
    
    

    print("_____________")
    print("shapes of pre-processing outputs")
    print("")
    print(f"y_subsampled : {y_subsampled.shape}")
    print(f"x_gt_binned : {x_gt_binned.shape}")
    print(f"x_tilde : {x_tilde.shape}")
    print(f"ind_hadamard : {ind_hadamard.shape}")

    # Comptage des fichiers existant
    n = 0
    while True:
        path_y_sub = destination_path / "y_subsampled" / f"y_subsampled{n}.npy"
        path_x_gt_binned = destination_path / "x_gt_binned" / f"x_gt_binned{n}.npy"
        path_x_tilde = destination_path / "x_tilde" / f"x_tilde{n}.npy"
        path_ind_h = destination_path / "ind_hadamard" / f"ind_hadamard{n}.npy"
        
        if not path_y_sub.exists() and not path_x_gt_binned.exists() and not path_x_tilde.exists() and not path_ind_h.exists():
            break
        n += 1

    path_y_sub.parent.mkdir(parents=True, exist_ok=True)
    path_x_gt_binned.parent.mkdir(parents=True, exist_ok=True)
    path_x_tilde.parent.mkdir(parents=True, exist_ok=True)
    path_ind_h.parent.mkdir(parents=True, exist_ok=True)
    
    if not parameter_file.exists():
        np.save(parameter_file,np.array([bin_number, K]))
        print("Fichier de paramétrage a été enregistré")

    np.save(path_y_sub, y_subsampled)
    np.save(path_x_gt_binned, x_gt_binned)
    np.save(path_x_tilde, x_tilde)
    np.save(path_ind_h, ind_hadamard)

    print(f"y_subsampled{n} a été enregistré")
    print(f"x_gt_binned{n} a été enregistré")
    print(f"x_tilde{n} a été enregistré")
    print(f"ind_hadamard{n} a été enregistré")



def multi_preprocessing(multi_preprofic : str, bin_number : int, K : int, name_destination_dir : str, name_raw_data_dir : str) -> None:
    
    with open(multi_preprofic, mode="r", encoding="utf-8", newline="") as fic:
        read = csv.reader(fic, delimiter=",")

        

        for row in read:
            if not row:
                continue
            name_spectral_data_file = row[0].strip() if len(row) > 0 else ""
            name_meta_data_file = row[1].strip() if len(row) > 1 else ""
            if name_spectral_data_file != "" and name_meta_data_file != "" :
                print(name_spectral_data_file , name_meta_data_file)
                # appel de preprocessing : si ça échoue, on ignore et on écrit dans la console le fichier en cause
                try:
                    preprocessing(name_spectral_data_file, name_meta_data_file, bin_number, K, name_destination_dir, name_raw_data_dir)
                except Exception as e:
                    print(f"Erreur lors du preprocessing de {name_spectral_data_file} : {e}")
                    continue
        next(read, None)


if __name__ == '__main__':
    
    print("test pre-processing")
    
    #name_spectral_data_file = "tomato_slice_2_zoomx2_spectraldata.npz"
    #name_meta_data_file = "tomato_slice_2_zoomx2_metadata.json"
    name_spectral_data_file = "SeimensStar_whiteLamp_linear_color_filter_spectraldata.npz"
    name_meta_data_file = "SeimensStar_whiteLamp_linear_color_filter_metadata.json"
    bin_number = 4
    K = 1024
    name_destination_dir = "goodCubes_preprocessed"
    
    #preprocessing(name_spectral_data_file, name_meta_data_file, bin_number, K, name_destination_dir)
    
    multi_preprofic = "test_multi.csv"
    dir = os.path.dirname(os.path.abspath(__file__))
    raw_multi_preprofic = os.path.join(dir, "data", "multi_prepro", multi_preprofic)
    print(raw_multi_preprofic)
    
    #multi_preprocessing(raw_multi_preprofic, bin_number, K, name_destination_dir)