
from collections import defaultdict
from os import path
import os
from typing import Dict, Optional
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.analysis.grid_search import build_clustering_grid_search_pipelines, grid_enumerate, reduce_dimensions_visualization, select_and_prepare_data
from src.analysis.evaluate import evaluate_clustering
from src.data_core import Dataset
from src.plotter.clustering_plotting import plot_clustering_results
from src.plotter.evaluation_plotting import plot_evaluation_results
from src.plotter.utils import format_params_for_title, valid_file_string
from src.utils import hash_related


def gird_search_pipeline(
        dataset: Dataset,
        save_path: str,
        ClusteringParams: list[str],
        Evaluations: list[str|tuple[str, str]],
        clustering_anonymize_by: Optional[str] = None,
        search_only: bool = False,  # If True, only run grid search, skip plotting, can save a lot of time
):
    """The pipeline to life the universe and everythinga."""
    # Create pipeline
    preproc_factory, viz_builder, cluster_factory = build_clustering_grid_search_pipelines(dataset, ClusteringParams, anonymize_by=clustering_anonymize_by)
    
    # Run grid search
    grid_search_results = []
    for preproc_idx, (postproc_data, preproc_meta) in enumerate(preproc_factory()):  # Preprocessing
        viz_raws = viz_builder(postproc_data) # Pre-compute visualizations
        dir_name = valid_file_string(preproc_meta['description'])
        os.makedirs(path.join(save_path, dir_name), exist_ok=True)
        seen_labels = set()
        print(f"#{preproc_idx} Preprocessing finished: {preproc_meta['description']}")

        for cluster_idx, (labeled_dataset, cluster_meta) in enumerate(cluster_factory(postproc_data)):  # Clustering
            # Hash labels
            visualization_label = cluster_meta['visualization_label']
            labels = tuple(labeled_dataset.get_param_list('clustering_label'))
            hashed_label = hash_related.label_hash(labels)

            # Evaluate clustering
            evaluate_meta = evaluate_clustering(
                labeled_dataset=labeled_dataset, postproc_data=postproc_data, 
                postproc_label=visualization_label, evaluate_instructions=Evaluations)
            result_row= {
                "Preprocessing": preproc_meta['description'],
                "Clustering": cluster_meta['description'],
                "Label Hash": hashed_label,
                **evaluate_meta,
            }
            grid_search_results.append(result_row)

            # Skip duplicate clustering
            if labels in seen_labels:
                print(f"#{preproc_idx}:{cluster_idx}: {cluster_meta['description']}: Duplicate clustering: {hashed_label}, ... Skipping...")
                continue  
            seen_labels.add(labels)

            # Archive new clustering
            tmp_labeled_df = pd.DataFrame([inst._data for inst in labeled_dataset.instances])
            tmp_labeled_df.to_excel(path.join(save_path, dir_name, f"Clustering_{hashed_label}.xlsx"), index=False)

            if search_only:
                print(f"#{preproc_idx}:{cluster_idx}: {cluster_meta['description']}: New clustering found {hashed_label}")
                continue

            # Plotting
            plot_clustering_results(
                viz_raws,
                visualization_label,
                path.join(save_path, dir_name, f"Visualization_{hashed_label}.png"),
            )
            plot_evaluation_results(
                labeled_dataset,
                Evaluations,
                path.join(save_path, dir_name, f"Evaluation_{hashed_label}.png"),
            )
            print(f"#{preproc_idx}:{cluster_idx}: {cluster_meta['description']}: Plots saved for {hashed_label}, ")

    # Save grid search results
    results_df = pd.DataFrame(grid_search_results)
    file_path = path.join(save_path, "grid_search_summary.xlsx")

    with pd.ExcelWriter(file_path, engine='xlsxwriter') as writer:
        results_df.to_excel(writer, sheet_name='grid_search_results', index=False, na_rep='NaN')

        # Auto-adjust columns' width
        for column in results_df:
            column_width = max(results_df[column].astype(str).map(len).max(), len(column))  # type: ignore
            col_idx = results_df.columns.get_loc(column)
            writer.sheets['grid_search_results'].set_column(col_idx, col_idx, column_width)

    print("\nGrid search results saved")


def cherry_picking_pipeline(
        labeled_datasets: list[Dataset],
        save_path: str,
        ClusteringParams: list[str],
        Evaluations: list[str|tuple[str, str]],
        clustering_separate_by: Optional[str] = None,
):  
    example_dataset = labeled_datasets[0]
    example_original_data = select_and_prepare_data(
        example_dataset, ClusteringParams,
        imputation='drop', scaling='standard',
    )
    if clustering_separate_by:
        clustering_separate_values = example_dataset.get_param_list(clustering_separate_by)
        separate_key = np.array([clustering_separate_values[idx] for idx in example_original_data.index])
    else:
        separate_key = None
    
    visualization_options: Dict[str, Dict[str, list]] = {
        'pca': {},
        'tsne': {'perplexity': [3, 4, 5, 6, 7, 8, 9, 10,], 'random_state': [1, 2, 3, 4, 5]},
        'umap': {'n_neighbors': [3, 4, 5, 6, 7, 8, 9, 10,], 'random_state': [1, 2, 3, 4, 5]},
        'dendogram': {"method": ["single", "complete", "average", "weighted", "centroid", "median", "ward"]},
    }
    viz_src_data = defaultdict(list)
    for viz_method, viz_params in tqdm(grid_enumerate(visualization_options)):
        metadata = {
            'visualization': {'Viz method': viz_method, **viz_params},
            'description': f"Viz: {viz_method} ({format_params_for_title(viz_params)})",
        }
        viz_src_data[viz_method].append((metadata, reduce_dimensions_visualization(example_original_data, viz_method, **viz_params)))

    for labeled_dataset in labeled_datasets:
        clustering_label = labeled_dataset.get_param_list('clustering_label')
        hashed_label = hash_related.label_hash(tuple(int(label) if not pd.isna(label) else np.nan for label in clustering_label))
        print(hashed_label)

        visualization_label = np.array([int(clustering_label[idx]) if not pd.isna(clustering_label[idx]) else -1 for idx in example_original_data.index])
        plot_clustering_results(
                viz_src_data,
                visualization_label,
                path.join(save_path, f"Visualization_{hashed_label}.png"),
                marker_variable=separate_key,
            )
        plot_evaluation_results(
                labeled_dataset,
                Evaluations,
                path.join(save_path, f"Evaluation_BOX_{hashed_label}.png"),
                use_barplot_instead_of_box=False,
            )

        plot_evaluation_results(
                labeled_dataset,
                Evaluations,
                path.join(save_path, f"Evaluation_BAR_{hashed_label}.png"),
                use_barplot_instead_of_box=True,
            )