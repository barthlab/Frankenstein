from collections import defaultdict
import pandas as pd
import numpy as np
import itertools
from typing import Dict, Any, Generator, Optional, Tuple
from sklearn.manifold import TSNE
import umap
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from scipy.cluster.hierarchy import linkage
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA

from src.data_core import Dataset
from src.plotter.utils import format_params_for_title


def select_and_prepare_data(
    dataset: Dataset,
    selected_keys: list[str],
    imputation: str = 'drop',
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


def dim_reduction_2(data: pd.DataFrame, algorithm: str, random_state: int = 42, **kwargs) -> pd.DataFrame:
    """
    Performs dimensionality reduction on the given data.

    Functionality:
    1. Check the `algorithm` string.
    2. If 'none', return the original data.
    3. If 'umap', initialize `umap.UMAP(n_components=2, random_state=42, **kwargs)`.
    4. If 'pca', initialize `PCA(n_components=2, **kwargs)`.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")

    algorithm = (algorithm or "").lower()

    if algorithm == 'none':
        return data
    elif algorithm == 'umap':
        model = umap.UMAP(n_components=2, random_state=random_state, **kwargs)
    elif algorithm == 'pca':
        model = PCA(n_components=2, **kwargs)
    else:
        raise ValueError(f"Unknown dimensionality reduction algorithm: {algorithm}")

    reduced = model.fit_transform(data.values)
    return pd.DataFrame(reduced, columns=['dim_1', 'dim_2'], index=data.index)


def perform_clustering(data: pd.DataFrame, algorithm: str, random_state: int = 42, **kwargs) -> np.ndarray:
    """
    Performs clustering on the given data.

    Functionality:
    1. Check the `algorithm` string.
    2. If 'kmeans', initialize `KMeans(random_state=42, n_init=10, **kwargs)`.
    3. If 'spectral', initialize `SpectralClustering(random_state=42, **kwargs)`.
    4. If 'gmm', initialize `GaussianMixture(random_state=42, **kwargs)`.
    5. If 'hierarchical', initialize `AgglomerativeClustering(**kwargs)`.
    """
    algorithm = (algorithm or "").lower()

    if algorithm == 'kmeans':
        model = KMeans(random_state=random_state, **kwargs)
        labels = model.fit_predict(data.values)
        return labels
    elif algorithm == 'spectral':
        model = SpectralClustering(random_state=random_state, **kwargs)
        labels = model.fit_predict(data.values)
        return labels
    elif algorithm == 'gmm':
        model = GaussianMixture(random_state=random_state, **kwargs)
        labels = model.fit_predict(data.values)
        return labels
    elif algorithm == 'hierarchical':
        model = AgglomerativeClustering(**kwargs)
        labels = model.fit_predict(data.values)
        return labels
    else:
        raise ValueError(f"Unknown clustering algorithm: {algorithm}")


def reduce_dimensions_visualization(data: pd.DataFrame, algorithm: str, random_state: int = 42, **kwargs) -> pd.DataFrame:
    """
    Performs dimensionality reduction on the given data.

    Functionality:
    1. Check the `algorithm` string.
    2. If 'tsne', initialize `TSNE(n_components=2, random_state=42, **kwargs)`.
    3. If 'umap', initialize `umap.UMAP(n_components=2, random_state=42, **kwargs)`.
    4. If 'pca', initialize `PCA(n_components=2, **kwargs)`.
    5. If 'dendogram', return the linkage matrix
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")

    algorithm = (algorithm or "").lower()

    if algorithm == 'tsne':
        model = TSNE(n_components=2, random_state=random_state, init='random', **kwargs)
    elif algorithm == 'umap':
        model = umap.UMAP(n_components=2, random_state=random_state, **kwargs)
    elif algorithm == 'pca':
        model = PCA(n_components=2, **kwargs)
    elif algorithm == 'dendogram':
        return linkage(data.values, **kwargs)
    else:
        raise ValueError(f"Unknown dimensionality reduction algorithm: {algorithm}")

    reduced = model.fit_transform(data.values)
    return pd.DataFrame(reduced, columns=['dim_1', 'dim_2'], index=data.index)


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


# Main pipeline builder
def build_clustering_grid_search_pipelines(
    dataset: Dataset,
    selected_keys: list[str],
    anonymize_by: Optional[str] = None,
):
    """Builds and returns the components of a clustering grid search pipeline.

    This function does not run the grid search itself. Instead, it returns a 
    tuple of three callable "factory" functions. This design provides a flexible 
    interface, allowing the caller to inject custom logic (e.g., de-duplicating
    results based on identical cluster labels) between the pipeline stages.

    Args:
        dataset (Dataset): The input dataset object to be clustered.
        selected_keys (List[str]): A list of column names to select from the 
            dataset for preprocessing and clustering.
        anonymize_by (Optional[str]): If provided, the cluster labels will be
            anonymized based on the values in this key. Defaults to None.

    Returns:
        Tuple[PreprocIteratorFactory, VizDataBuilder, ClusterIteratorFactory]:
        A tuple containing three functions:
        
        1.  **preproc_iterator_factory () -> Generator**: 
            A function that, when called, returns a generator. This generator 
            yields tuples of `(preprocessed_dataframe, metadata)` for each 
            combination of preprocessing parameters.
            
        2.  **viz_data_builder (pd.DataFrame) -> Dict**: 
            A function that takes a preprocessed DataFrame and eagerly computes 
            all visualization dimensionality reductions (e.g., PCA, t-SNE). 
            It returns a dictionary mapping each visualization algorithm to a list 
            of its results.
            
        3.  **cluster_iterator_factory (pd.DataFrame) -> Generator**:
            A function that takes a preprocessed DataFrame and returns a 
            generator. This generator yields tuples of 
            `(labeled_dataset, metadata)` for each combination of clustering
            parameters.

    Example Usage (with de-duplication):
        preproc_factory, viz_builder, cluster_factory = build_clustering_pipelines(...)
        
        for data, preproc_meta in preproc_factory():
            seen_labels = set()
            viz_results = viz_builder(data) # Pre-compute visualizations
            
            cluster_generator = cluster_factory(data)
            for labeled_ds, cluster_meta in cluster_generator:
                labels = tuple(cluster_meta['visualization_label'])
                if labels in seen_labels:
                    continue  # Skip duplicate clustering
                seen_labels.add(labels)
                # ... proceed with processing unique result ...
    """

    # Define grids
    preprocessing_grid: Dict[str, list] = {
        'imputation': ['drop', ],  # TODO: I don't really want to do mean imputation, maybe remove this option
        'scaling': ['standard', 'minmax'],
    }
    dimension_reduction_2_grid: Dict[str, Dict[str, list]] = {
        'none': {},
        'pca': {},
        'umap': {'n_neighbors': [8, 10,], 'random_state': [1,]},
    }
    clustering_grid: Dict[str, Dict[str, list]] = {
        'kmeans': {'n_clusters': [2, 3, 4], 'random_state': [1, 2, 3, 4, 5]},
        'spectral': {'n_clusters': [2, 3, 4], 'random_state': [1, 2, 3, 4, 5]},
        'gmm': {'n_components': [2, 3, 4], 'random_state': [1, 2, 3, 4, 5]},
        'hierarchical': {'n_clusters': [2, 3, 4]},
    }
    visualization_options: Dict[str, Dict[str, list]] = {
        'pca': {},
        'tsne': {'perplexity': [3, 4, 5, 6, 7, 8, 9, 10,], 'random_state': [1, 2, 3, 4, 5]},
        'umap': {'n_neighbors': [3, 4, 5, 6, 7, 8, 9, 10,], 'random_state': [1, 2, 3, 4, 5]},
        'dendogram': {"method": ["single", "complete", "average", "weighted", "centroid", "median", "ward"]},
    }

    def preproc_iterator() -> Generator[Tuple[pd.DataFrame, Dict[str, Any]], None, None]:
        # Prepare data using current preprocessing params
        for preproc_params in param_product(preprocessing_grid):
            for dim_reduc_2_method, dim_reduc_2_params in grid_enumerate(dimension_reduction_2_grid):
                original_data = select_and_prepare_data(dataset, selected_keys, **preproc_params)
                reduced_data = dim_reduction_2(original_data, dim_reduc_2_method, **dim_reduc_2_params)

                if reduced_data.empty:
                    print(f"Skipping combination {preproc_params} + {dim_reduc_2_method} + {dim_reduc_2_params}"
                          " as preprocessing resulted in an empty dataset.")
                    continue
                
                meta_data = {
                    'preprocessing': preproc_params | {'dim_reduc_2_method': dim_reduc_2_method, **dim_reduc_2_params}, 
                    "description": format_params_for_title(preproc_params) +
                        f" | {dim_reduc_2_method} ({format_params_for_title(dim_reduc_2_params)})",
                }
                yield reduced_data, meta_data
    
    def viz_dict(original_data: pd.DataFrame) -> Dict[str, list]:
        # Prestore visualization dimension decomposition result
        viz_src_data = defaultdict(list)
        for viz_method, viz_params in grid_enumerate(visualization_options):
            metadata = {
                'visualization': {'Viz method': viz_method, **viz_params},
                'description': f"Viz: {viz_method} ({format_params_for_title(viz_params)})",
            }
            viz_src_data[viz_method].append((metadata, reduce_dimensions_visualization(original_data, viz_method, **viz_params)))
        return viz_src_data
    
    def cluster_iterator(original_data: pd.DataFrame) -> Generator[Tuple[Dataset, Dict[str, Any]], None, None]:
        # Cluster on original data
        for cluster_method, cluster_params in grid_enumerate(clustering_grid):
            labels = perform_clustering(original_data, cluster_method, **cluster_params)
            labeled_dataset = dataset.insert_key_by_index(
                'clustering_label', {idx: lab for idx, lab in zip(original_data.index, labels)}, 
                anonymize_by=anonymize_by)
            metadata: Dict[str, Any] = {
                'clustering': {'Cluster method': cluster_method, **cluster_params},
                'description': f"Clustering: {cluster_method} ({format_params_for_title(cluster_params)})",
                'visualization_label': labels.astype(int),
            }
            yield labeled_dataset, metadata
    
    return preproc_iterator, viz_dict, cluster_iterator

