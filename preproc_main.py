'''
en supposant qu'on a téléchargé des données dans un sous-dossier de data
en utilisant download_data ou downloadGoodCubes par exemple
ce script appelle les bonnes fonctions pour constituer 
le dossier des données prêtes à être converties en dataset pytorch

NB: le fichier csv qui liste les spectraldata.npz et les metadata.json est rangé dans le dossier d'origine (raw_data_dir)
'''
#%% imports
import os
from preprocessing import multi_preprocessing
from list_files_for_multipreproc import list_files_for_multipreproc


#%% INPUTS #####
name_destination_dir = "goodCubes_dataset"
name_raw_data_dir = "goodCubes_downloaded"

K = 1024
bin_number = 4
################

#%% script

#les chemins utiles
project_dir = os.path.dirname(os.path.abspath(__file__))
destination_dir = os.path.join(project_dir, "data", name_destination_dir)
raw_data_dir = os.path.join(project_dir, "data", name_raw_data_dir)
csv_path = os.path.join(raw_data_dir, "files_list.csv")

#enregistrer en csv les noms des fichiers en spectraldata.npz et metadata.json
list_files_for_multipreproc(raw_data_dir, csv_path)

#exécuter le preprocessing
multi_preprocessing(csv_path, bin_number, K, name_destination_dir, name_raw_data_dir)

