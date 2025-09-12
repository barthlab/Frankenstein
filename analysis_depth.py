from src.data_cleaner import joe_data_cleaner
from src.data_core import Dataset
from src.data_loader import load_from_xlsx
from src.pipeline import gird_search_pipeline


if __name__ == "__main__":
    filepath = [rf"C:\Users\maxyc\PycharmProjects\Frankenstein\data\DataFromJoe\{file_name} qEPSC.xlsx" 
                for file_name in ("ACC", "SAT1", "SAT2")]
    save_path = "./plots/ACC_SAT12"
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

    dataset = sum([load_from_xlsx(fp) for fp in filepath], Dataset())
    cleaned_dataset = dataset.apply(joe_data_cleaner)
    print(cleaned_dataset)

    # plot reference plot
    # from src.plotter.evaluation_plotting import _ax_evaluation_category_dist
    # import matplotlib.pyplot as plt
    # fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    # _ax_evaluation_category_dist(ax, cleaned_dataset.get_param_list('GrpTrain'),
    #                              cleaned_dataset.get_param_list('qEPSC (pA)'), 
    #                              cleaned_dataset.get_param_list('Layer (200um)'), use_barplot=True)
    # ax.set_ylim(0, 22)
    # ax.set_ylabel('qEPSC (pA)')
    # ax.set_xlabel('Layer (200um)')
    # plt.show()
    # exit()

    gird_search_pipeline(cleaned_dataset, save_path, ClusteringParams, Evaluations, clustering_anonymize_by="Depth (μm)", search_only=False)
    
