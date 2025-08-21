import pandas as pd
import numpy as np
import itertools
from typing import Dict, Any, Generator, Tuple
from sklearn.manifold import TSNE
import umap
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.mixture import GaussianMixture

from src.data_core import Dataset
from src.plotter.utils import valid_file_string


def select_and_prepare_data(
    dataset: Dataset,
    selected_keys: list[str],
    imputation: str = 'mean',
    scaling: str = 'standard',
) -> pd.DataFrame:
    """
    Extracts, cleans, and scales data for clustering with configurable strategies.

    Steps:
    1. Extract data with `dataset.get_params_array(*selected_keys)` and create a DataFrame.
    2. Convert columns to numeric (coerce non-numeric to NaN).
    3. Impute missing values according to `imputation` ('mean' or 'drop').
       - If 'drop' results in an empty DataFrame, warn and return it immediately.
    4. Scale data according to `scaling` ('standard' or 'minmax').
    5. Return the final DataFrame.
    """
    if not isinstance(dataset, Dataset):
        raise TypeError("dataset must be an instance of Dataset")
    if not selected_keys:
        raise ValueError("selected_keys must be a non-empty list of parameter names")

    # 1. Extract data
    raw_array = dataset.get_params_array(*selected_keys)

    # 2. Ensure numeric types; coerce non-numeric to NaN
    df = pd.DataFrame(raw_array, columns=selected_keys)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # 3. Imputation
    imp_strategy = (imputation or '').lower()
    if imp_strategy == 'mean':
        imputer = SimpleImputer(strategy='mean')
        imputed = imputer.fit_transform(df.values)
        df_imputed = pd.DataFrame(imputed, columns=selected_keys, index=df.index)
    elif imp_strategy == 'drop':
        df_imputed = df.dropna()
    else:
        raise ValueError(f"Unknown imputation: {imputation}. Use 'mean' or 'drop'.")

    # Preserve index after imputation to maintain lineage to original instances
    preserved_index = df_imputed.index


    # 4. Scaling
    scale_strategy = (scaling or '').lower()
    if scale_strategy == 'standard':
        scaler = StandardScaler()
    elif scale_strategy == 'minmax':
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown scaling: {scaling}. Use 'standard' or 'minmax'.")

    scaled = scaler.fit_transform(df_imputed.values)

    # 5. Return as DataFrame with preserved index to maintain lineage
    processed_df = pd.DataFrame(scaled, columns=selected_keys, index=preserved_index)
    return processed_df


def reduce_dimensions(data: pd.DataFrame, method: str, **kwargs) -> pd.DataFrame:
    """
    Performs dimensionality reduction on the given data.

    Functionality:
    1. Check the `method` string.
    2. If 'tsne', initialize `TSNE(n_components=2, random_state=42, **kwargs)`.
    3. If 'umap', initialize `umap.UMAP(n_components=2, random_state=42, **kwargs)`.
    4. If the method is unknown, raise a ValueError.
    5. Fit and transform the input `data` using the initialized model.
    6. Return the result as a new pandas DataFrame with columns ['dim_1', 'dim_2'].
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")

    method = (method or "").lower()

    if method == 'tsne':
        model = TSNE(n_components=2, random_state=42, **kwargs)
    elif method == 'umap':
        model = umap.UMAP(n_components=2, random_state=42, **kwargs)
    else:
        raise ValueError(f"Unknown dimensionality reduction method: {method}")

    reduced = model.fit_transform(data.values)
    return pd.DataFrame(reduced, columns=['dim_1', 'dim_2'])


def perform_clustering(data: pd.DataFrame, method: str, **kwargs) -> np.ndarray:
    """
    Performs clustering on the given data.

    Functionality:
    1. Check the `method` string.
    2. If 'kmeans', initialize `KMeans(random_state=42, n_init=10, **kwargs)`.
    3. If 'spectral', initialize `SpectralClustering(random_state=42, **kwargs)`.
    4. If 'gmm', initialize `GaussianMixture(random_state=42, **kwargs)`.
    5. If the method is unknown, raise a ValueError.
    6. Fit the model to the `data` and return the cluster labels (`.labels_` for KMeans/Spectral, `.predict()` for GMM).
    """
    method = (method or "").lower()

    if method == 'kmeans':
        model = KMeans(random_state=42, n_init=10, **kwargs)
        labels = model.fit_predict(data.values)
        return labels
    elif method == 'spectral':
        model = SpectralClustering(random_state=42, **kwargs)
        labels = model.fit_predict(data.values)
        return labels
    elif method == 'gmm':
        model = GaussianMixture(random_state=42, **kwargs)
        model.fit(data.values)
        labels = model.predict(data.values)
        return labels
    else:
        raise ValueError(f"Unknown clustering method: {method}")



def _format_params_for_title(params: Dict[str, Any]) -> str:
    parts = []
    for k, v in params.items():
        parts.append(f"{k}={v}")
    return ", ".join(parts)


def _create_labeled_dataset(original_dataset: Dataset, processed_data: pd.DataFrame, labels: np.ndarray) -> Dataset:
    """
    Creates a new Dataset with a 'clustering_label' added to each DataInstance.

    Any instances dropped during preprocessing receive a NaN label.
    """
    # Map from processed_data index (which corresponds to original instance indices) to label
    index_to_label = {idx: lab for idx, lab in zip(processed_data.index, labels)}

    new_instances = []
    for i, instance in enumerate(original_dataset.instances):
        label_value = index_to_label.get(i, np.nan)
        new_instances.append(instance.with_updates(clustering_label=f"cluster_{label_value}"))

    return Dataset(new_instances, fix_integrity=True)


def run_clustering_grid_search(
    dataset: Dataset,
    selected_keys: list[str],
) -> Generator[Tuple[Dataset, Dict[str, Any]], None, None]:
    """
    Generator that runs a grid search over preprocessing, clustering and dimensionality reduction parameters.

    Yields a tuple of (labeled_dataset, metadata) for each combination.
    metadata contains at least: 'title', 'save_path', and 'visualization_data' (2D DataFrame).
    """

    # 2. Define grids
    preprocessing_grid: Dict[str, list] = {
        'imputation': ['drop', 'mean'],
        'scaling': ['standard', 'minmax'],
    }
    dim_reduction_grid: Dict[str, Dict[str, list]] = {
        'tsne': {'perplexity': [10, 30, 50]},
        'umap': {'n_neighbors': [5, 15, 30]},
    }
    clustering_grid: Dict[str, Dict[str, list]] = {
        'kmeans': {'n_clusters': [2, 3, 4]},
        'spectral': {'n_clusters': [2, 3, 4]},
        'gmm': {'n_components': [2, 3, 4]},
    }

    # Helper to build all param combinations for a grid entry
    def param_product(grid_params: Dict[str, list]):
        if not grid_params:
            yield {}
            return
        keys = list(grid_params.keys())
        for values in itertools.product(*(grid_params[k] for k in keys)):
            yield dict(zip(keys, values))

    def grid_enumerate(grid: Dict[str, Dict[str, list]]) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
        for method, params_grid in grid.items():
            for params in param_product(params_grid):
                yield method, params

    # Outer loop over preprocessing combinations
    for preproc_params in param_product(preprocessing_grid):
        # 1. Prepare data using current preprocessing params
        original_data = select_and_prepare_data(dataset, selected_keys, **preproc_params)

        if original_data.empty:
            print(f"Skipping combination {preproc_params} as preprocessing resulted in an empty dataset.")
            continue

        preproc_desc = _format_params_for_title(preproc_params)

        # 3. Scenario 1: cluster on original data; visualize in 2D
        for dim_method, dim_params in grid_enumerate(dim_reduction_grid):
            reduced_data_for_viz = reduce_dimensions(original_data, dim_method, **dim_params)

            for cluster_method, cluster_params in grid_enumerate(clustering_grid):
                labels = perform_clustering(original_data, cluster_method, **cluster_params)

                # Titles and filenames with preprocessing info
                dim_desc = _format_params_for_title(dim_params)
                clust_desc = _format_params_for_title(cluster_params)
                title = (
                    f"Preproc: {preproc_desc} | "
                    f"Clustering: {cluster_method} ({clust_desc}) on Original Data | "
                    f"Viz: {dim_method.upper()} ({dim_desc})"
                )
                filename = valid_file_string(f"{dim_desc}_{clust_desc}")
                method_name = valid_file_string(f"{preproc_desc}__orig_{dim_method}__viz_{cluster_method}")

                labeled_dataset = _create_labeled_dataset(dataset, original_data, labels)
                metadata: Dict[str, Any] = {
                    'title': title,
                    'filename': filename,
                    'method_name': method_name,
                    'visualization_data': reduced_data_for_viz,
                    'visualization_label': labels,
                    'preprocessing': preproc_params,
                    'dimensionality_reduction': {'method': dim_method, **dim_params},
                    'clustering': {'method': cluster_method, **cluster_params},
                    'scenario': 'original_data_cluster_viz_2d',
                }
                yield labeled_dataset, metadata

        # 4. Scenario 2: reduce to 2D first; cluster in 2D
        for dim_method, dim_params in grid_enumerate(dim_reduction_grid):
            reduced_data = reduce_dimensions(original_data, dim_method, **dim_params)
            # Ensure reduced_data carries the original indices for correct mapping
            reduced_data.index = original_data.index

            for cluster_method, cluster_params in grid_enumerate(clustering_grid):
                labels = perform_clustering(reduced_data, cluster_method, **cluster_params)

                dim_desc = _format_params_for_title(dim_params)
                clust_desc = _format_params_for_title(cluster_params)
                title = (
                    f"Preproc: {preproc_desc} | "
                    f"Clustering: {cluster_method} ({clust_desc}) on {dim_method.upper()} ({dim_desc}) Data"
                )
                filename = valid_file_string(f"{dim_desc}_{clust_desc}")
                method_name = valid_file_string(f"{preproc_desc}__reduced_{dim_method}__cluster_{cluster_method}")

                labeled_dataset = _create_labeled_dataset(dataset, reduced_data, labels)
                metadata: Dict[str, Any] = {
                    'title': title,
                    'filename': filename,
                    'method_name': method_name,
                    'visualization_data': reduced_data,
                    'visualization_label': labels,
                    'preprocessing': preproc_params,
                    'dimensionality_reduction': {'method': dim_method, **dim_params},
                    'clustering': {'method': cluster_method, **cluster_params},
                    'scenario': 'reduce_then_cluster_2d',
                }
                yield labeled_dataset, metadata

