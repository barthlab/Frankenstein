

import glob
from os import path

from src.data_loader import load_from_xlsx
from src.pipeline import cherry_picking_pipeline

if __name__ == "__main__":
    filepath = r"C:\Users\maxyc\PycharmProjects\Frankenstein\cherry"
    save_path = "./plots/cherry_ACC_SAT12"
    ClusteringParams = [
        'C (pF)',
        'I.R. (MΩ)',
        'Rise (ms)',
        'Decay (ms)', 
    ]
    Evaluations = [
        'qEPSC (pA)',
        'Depth (μm)', 
        'Vrest (mV)',
        'GrpTrain',
        'Sex', 
        "Sac'd Age (d)", 

        ('GrpTrain', 'qEPSC (pA)'),
        ('GrpTrain', 'Depth (μm)'),
        ('GrpTrain', 'C (pF)'),
        ('GrpTrain', 'I.R. (MΩ)'),
        ('GrpTrain', 'Rise (ms)'),
        ('GrpTrain', 'Decay (ms)'),
    ]
    
    cherry_datasets = [load_from_xlsx(fp) for fp in glob.glob(path.join(filepath, "Clustering_*.xlsx"))]

    cherry_picking_pipeline(cherry_datasets, save_path, ClusteringParams, Evaluations, clustering_separate_by="GrpTrain")
    
