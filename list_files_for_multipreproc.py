import os
import csv

def list_files_for_multipreproc(folder_path, csv_path):
    
    '''
    crée un fichier csv dont la première colonne liste tous les fichiers "*spectraldata.npz" de folder path
                        dont la seconde colonne liste tous les fichiers "*metadata.json" de folder path
                        
    c'est le format attendu en entrée de multi_preprocessing
    '''

    files = os.listdir(folder_path)

    spectral = sorted(f for f in files if f.endswith("spectraldata.npz"))
    metadata = sorted(f for f in files if f.endswith("metadata.json"))

    spectral_dict = {
        f.removesuffix("spectraldata.npz"): f for f in spectral
    }
    metadata_dict = {
        f.removesuffix("metadata.json"): f for f in metadata
    }

    prefixes = sorted(set(spectral_dict) | set(metadata_dict))

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        for prefix in prefixes:
            writer.writerow([
                spectral_dict.get(prefix, ""),
                metadata_dict.get(prefix, "")
            ])