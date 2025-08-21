import os.path as path
import warnings

import pandas as pd

from src.plotter.clustering_plotting import plot_clustering_results
from src.analysis.clustering import run_clustering_grid_search
from src.data_core import Dataset
from src.data_loader import load_from_xlsx
from src.data_cleaner import joe_data_cleaner
from src.plotter.basic_plotting import plot_correlation, plot_comparison

# warnings.filterwarnings("ignore")

def quick_anova(x, y):
    from scipy import stats
    from collections import defaultdict

    grouped_data = defaultdict(list)
    for label, value in zip(y, x):
        # Skip if label is nan or not a string
        if isinstance(label, str):
            grouped_data[label].append(value)
            
    # Extract the lists of values for the ANOVA test
    # The * operator unpacks the list of lists into separate arguments
    data_for_anova = list(grouped_data.values())
    f_statistic, p_value = stats.f_oneway(*data_for_anova)
    return f_statistic, p_value


def quick_sihoutte(x, y):
    from sklearn.metrics import silhouette_score
    return silhouette_score(x, y)


if __name__ == "__main__":
    all_dataset = []
    for file_name in ("All SAT", "All PSE", "All ACC", "PSEcntl"):
        filepath = rf"C:\Users\maxyc\PycharmProjects\Frankenstein\data\DataFromJoe\{file_name}.xlsx"

        # Load and clean data
        dataset = load_from_xlsx(filepath)
        cleaned_dataset = dataset.apply(joe_data_cleaner)

        print(cleaned_dataset)
        all_dataset.append(cleaned_dataset)

    # Concatenate all datasets
    all_dataset = sum(all_dataset, Dataset())

    # Plot
    print(all_dataset)
    
    TargetParams = [
        'qEPSC (pA)(0-3ms Events)',
        'Depth (μm)', 
    ]
    ClusteringParams = [
        'C (pF)',
        'I.R. (MΩ)',
        'Rise (ms)(0-3ms Events)',
        'Decay (ms)(0-3ms Events)', 
    ]

    CoreParams = [
        'C (pF)',
        'I.R. (MΩ)',
        'Rise (ms)(0-3ms Events)',
        'Decay (ms)(0-3ms Events)', 
        'Vrest (mV)'
    ]

    ControlContinuousParams = [
        'A.R. . (Cut off 25%)', 
        "Sac'd Age (d)", 
        'Performance(Last 20%)',
        'Water (mL)', 
    ]

    ControlCategoricalParams = [
        'Sex', 
        'GrpTrain', 
        'Morphology',
        'Layer (200um)',
    ]

    save_path = "./plots"
    
    # plot_correlation(all_dataset, 'Depth (μm)', 'qEPSC (pA)(0-3ms Events)', save_path=save_path)

    # tmp_path = path.join(save_path, "core_params")
    # for core_param in CoreParams:        
    #     plot_correlation(all_dataset, 'Depth (μm)', 'qEPSC (pA)(0-3ms Events)', color_key=core_param, save_path=tmp_path)
    #     plot_comparison(all_dataset, 'Layer (200um)', core_param, save_path=tmp_path)
    
    # tmp_path = path.join(save_path, "control_params")
    # for control_param in ControlCategoricalParams:
    #     plot_correlation(all_dataset, 'Depth (μm)', 'qEPSC (pA)(0-3ms Events)', color_key=control_param, save_path=tmp_path)
    #     plot_comparison(all_dataset, 'Layer (200um)', 'qEPSC (pA)(0-3ms Events)', color_key=control_param, save_path=tmp_path)
    # for control_param in ControlContinuousParams:
    #     plot_correlation(all_dataset, 'Depth (μm)', 'qEPSC (pA)(0-3ms Events)', color_key=control_param, save_path=tmp_path)
    #     plot_comparison(all_dataset, 'Layer (200um)', control_param, save_path=tmp_path)

    grid_search_results = []
    for labeled_dataset, metadata in run_clustering_grid_search(all_dataset, ClusteringParams):
        tmp_path = path.join(save_path, "clustering", metadata['method_name'])
        print(metadata['title'])
        plot_clustering_results(metadata['visualization_data'], metadata['visualization_label'],
                                metadata['title'], path.join(tmp_path, metadata['filename'] + ".png"))
        
        _, qepsc_pvalue = quick_anova(labeled_dataset.get_param_list('qEPSC (pA)(0-3ms Events)'), labeled_dataset.get_param_list('clustering_label'))
        _, depth_pvalue = quick_anova(labeled_dataset.get_param_list('Depth (μm)'), labeled_dataset.get_param_list('clustering_label'))
        silhouette_score = quick_sihoutte(metadata['visualization_data'], metadata['visualization_label'])
        print(f"qepsc_pvalue: {qepsc_pvalue:.3g}, depth_pvalue: {depth_pvalue:.3g}, silhouette_score: {silhouette_score:.3g}")
        result_row = {
            'method': metadata.get('method_name', 'N/A'),
            'parameters': metadata.get('title', 'N/A'),
            'qepsc_pvalue': qepsc_pvalue,
            'depth_pvalue': depth_pvalue,
            'silhouette_score': silhouette_score
        }
        grid_search_results.append(result_row)

        tmp_labeled_df = pd.DataFrame([inst._data for inst in labeled_dataset.instances])
        tmp_labeled_df.to_excel(path.join(tmp_path, metadata['filename'] + ".xlsx"), index=False)
        
        plot_correlation(labeled_dataset, 'Depth (μm)', 'qEPSC (pA)(0-3ms Events)', color_key="clustering_label", save_path=path.join(tmp_path, metadata['filename']))
        plot_comparison(labeled_dataset, 'Layer (200um)', 'qEPSC (pA)(0-3ms Events)', color_key="clustering_label", save_path=path.join(tmp_path, metadata['filename']))

    results_df = pd.DataFrame(grid_search_results)

    results_output_path = path.join(save_path, "clustering", "grid_search_summary.xlsx")
    results_df.to_excel(results_output_path, index=False)
    
    print(f"\nGrid search results saved to: {results_output_path}")