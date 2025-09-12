from typing import Any, Dict, Optional, Tuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.cluster import hierarchy

from src.plotter.colors import CLUSTERING_COLORMAP


def _ax_clustering_scatter(
        ax: plt.Axes,
        raw_data: Any,
        labels: np.ndarray,
        marker_variable: Optional[np.ndarray] = None,
):  
    # If no marker variable is given, the original method works fine.
    if marker_variable is None:
        ax.scatter(
            raw_data['dim_1'], raw_data['dim_2'],
            c=[CLUSTERING_COLORMAP.get(label, 'gray') for label in labels],
            s=60, alpha=0.9, edgecolors='k', linewidths=0.5,
        )
    # If a marker variable IS provided, we must loop to assign unique markers.
    else:
        markers = ['o', 's', '^', 'D', 'v', 'P', '*']
        unique_marker_cats = np.unique(marker_variable)
        marker_map = {cat: markers[i % len(markers)] for i, cat in enumerate(unique_marker_cats)}

        # Loop through each group and plot it with a single color and single marker
        for label in np.unique(labels):
            for cat, marker_style in marker_map.items():
                # Create a boolean mask for the current data subset
                mask = (labels == label) & (marker_variable == cat)
                if not np.any(mask):
                    continue

                ax.scatter(
                    raw_data['dim_1'][mask],
                    raw_data['dim_2'][mask],
                    c=CLUSTERING_COLORMAP.get(label, 'gray'), # One color
                    marker=marker_style,                     # One marker
                    s=60, alpha=0.9, edgecolors='k', linewidths=0.5
                )

    # --- Axis and Legend Configuration (same as original, with minor improvements) ---
    ax.set_xlabel('Dim 1')
    ax.set_ylabel('Dim 2')
    ax.grid(True, linestyle='--', alpha=0.4)

    # Build the legend
    legend_elements = []
    unique_labels = np.sort(np.unique(labels))
    legend_elements.extend([
        Patch(facecolor=CLUSTERING_COLORMAP.get(int(label), 'gray'),
              edgecolor='k',
              label=f'Cluster {label}') for label in unique_labels
    ])
    
    if marker_variable is not None:
        # This part is simplified by reusing the marker_map from the plotting logic
        unique_marker_cats = np.unique(marker_variable)
        marker_map = {cat: markers[i % len(markers)] for i, cat in enumerate(unique_marker_cats)}
        legend_elements.extend([
            Line2D([0], [0], marker=m, color='k', label=cat,
                   linestyle='None', markersize=8)
            for cat, m in marker_map.items()
        ])

    ax.legend(handles=legend_elements, loc='best')



def _ax_clustering_dendrogram(
        ax: plt.Axes,
        raw_data: Any,
        labels: np.ndarray,
):
    dendro = hierarchy.dendrogram(
        raw_data, ax=ax, labels=np.arange(len(labels)), leaf_rotation=90)
    ordered_labels = labels[dendro['leaves']]
    ordered_colors = [CLUSTERING_COLORMAP[label] for label in ordered_labels]

    xtick_labels = ax.get_xticklabels()
    for i, label in enumerate(xtick_labels):
        label.set_color(ordered_colors[i])
    ax.set_ylabel('Dendrogram')
    ax.set_xlabel('Index')

    
def plot_clustering_results(
    viz_raws: Dict[str, list[Tuple[Dict[str, Any], pd.DataFrame]]], 
    labels: np.ndarray, 
    save_path: str,
    max_ax_in_row: int = 5,
    marker_variable: Optional[np.ndarray] = None,
):
    mosaic_layout = [[]]
    for viz_method, viz_results in viz_raws.items():
        for metadata, viz_data in viz_results:
            viz_description = metadata['description']
            row_viz_description = viz_description.split('random_state')[0]
            if (len(mosaic_layout[-1]) > 0) and (row_viz_description not in mosaic_layout[-1][-1]):
                mosaic_layout.append([])
            mosaic_layout[-1].append(viz_description)
            if len(mosaic_layout[-1]) >= max_ax_in_row:
                mosaic_layout.append([])
    max_column = max(len(row) for row in mosaic_layout)
    padded_mosaic = [row + ['.',] * (max_column - len(row)) for row in mosaic_layout]
    final_mosaic = [list(t) for t in zip(*padded_mosaic)]
    n_row, n_col = max_column, len(padded_mosaic) 

    # Create figure
    fig, axes = plt.subplot_mosaic(final_mosaic, figsize=(n_col * 5, n_row * 5), constrained_layout=True)
    for viz_method, viz_results in viz_raws.items():
        for metadata, viz_data in viz_results:
            viz_description = metadata['description']
            ax = axes[viz_description]
            if viz_method == 'dendogram':
                _ax_clustering_dendrogram(ax, viz_data, labels)
            else:
                _ax_clustering_scatter(ax, viz_data, labels, marker_variable=marker_variable)
            ax.set_title(viz_description.replace(' | ', '\n'))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=100)
    plt.close(fig)