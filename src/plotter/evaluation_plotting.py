import os
from matplotlib import pyplot as plt
import matplotlib.markers
import matplotlib.cm as cm
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from src.data_core import Dataset
from src.plotter.colors import CLUSTERING_COLORMAP
from src.utils.variable_type import is_continuous



def _ax_evaluation_box(
        ax: plt.Axes,
        continuous_variable: np.ndarray,
        labels: np.ndarray,
        use_barplot: bool = False,
):
    # Convert data to DataFrame for seaborn
    df = pd.DataFrame({
        'value': continuous_variable,
        'cluster': labels
    })

    # Define the order for plotting
    unique_labels = np.sort(np.unique(labels))

    # Create a palette that maps cluster labels to colors (matching the data types in DataFrame)
    palette = {label: CLUSTERING_COLORMAP.get(label, 'gray') for label in unique_labels}
    if use_barplot:
        # Barplot showing mean and standard deviation
        sns.barplot(x='cluster', y='value', data=df, order=unique_labels,
                    ax=ax, palette=palette, hue='cluster', hue_order=unique_labels,
                    legend=False, estimator='mean', errorbar='se', capsize=0.1,
                    width=0.6, alpha=0.8)
        for p in ax.patches:
            if p.get_height() > 0 and not np.isnan(p.get_height()):
                ax.annotate(f'{p.get_height():.2f}',
                            (p.get_x() + p.get_width() / 2., 0),
                            ha='center', va='bottom',
                            xytext=(0, 5),  # 5 points vertical offset
                            textcoords='offset points',
                            fontsize=9, color='black')
    else:
        # boxplot
        sns.boxplot(x='cluster', y='value', data=df, order=unique_labels,
                ax=ax, showfliers=False, width=0.6, palette=palette,
                hue='cluster', hue_order=unique_labels, legend=False)

    # Plot swarmplot on top with hue to avoid deprecation warning
    sns.swarmplot(x='cluster', y='value', hue='cluster', data=df,
              order=unique_labels, hue_order=unique_labels,
              ax=ax, palette=palette, size=4, legend=False,
              edgecolor='black', linewidth=0.5)

    # Update x-axis labels
    ax.set_xticks(range(len(unique_labels)))
    ax.set_xticklabels([f'Cluster {label}' for label in unique_labels])

    # Remove automatic legend from swarmplot and create custom legend
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()

    # Create legend handles from colors
    legend_elements = [Patch(facecolor=CLUSTERING_COLORMAP.get(label, 'gray'),
                             label=f'Cluster {label}') for label in unique_labels]
    ax.legend(handles=legend_elements, loc='best')
    

def _ax_evaluation_count(
        ax: plt.Axes,
        categorical_variable: np.ndarray,
        labels: np.ndarray,
):
    unique_labels = np.sort(np.unique(labels))
    unique_categories = np.sort(np.unique(categorical_variable))
    
    label_position = {label: pos for pos, label in enumerate(unique_labels) if not pd.isna(label)}
    category_position = {category: pos for pos, category in enumerate(unique_categories)}
    num_categories = len(unique_categories)

    cmap = cm.get_cmap('viridis', num_categories)
    category_colors = {category: cmap(i) for i, category in enumerate(unique_categories)}

    bar_width_total = 0.7
    bar_width_single = bar_width_total / num_categories
    
    for label, label_pos in label_position.items():
        subset = categorical_variable[labels == label]
        for category, category_pos in category_position.items():
            count = np.sum(subset == category)
            # Center the group of bars around the label position
            offset = (category_pos - (num_categories - 1) / 2) * bar_width_single
            ax.bar(label_pos + offset, count, width=bar_width_single * 0.9, # Add small gap
                   color=category_colors[category], alpha=0.8, label=category)
            if count > 0:
                ax.annotate(f'{count}',
                            (label_pos + offset, 0),
                            ha='center', va='bottom',
                            xytext=(0, 3),  # 3 points vertical offset
                            textcoords='offset points',
                            fontsize=8, color='black')

    ax.set_xticks(list(label_position.values()))
    ax.set_xticklabels([f'Cluster {label}' for label in label_position.keys()])
    
    legend_elements = [Patch(facecolor=color, label=cat) for cat, color in category_colors.items()]
    ax.legend(handles=legend_elements, loc='best')


def _ax_evaluation_category_dist(
        ax: plt.Axes,
        categorical_variable: np.ndarray,
        continuous_variable: np.ndarray,
        labels: np.ndarray,
        use_barplot: bool = False,
):
    # Convert data to DataFrame for seaborn
    df = pd.DataFrame({
        'cont_variable': continuous_variable,
        'cat_variable': categorical_variable,
        'cluster': labels
    })

    # Define the order for plotting
    unique_labels = np.sort(np.unique(labels))
    unique_categories = np.sort(np.unique(categorical_variable))

    # Create color mapping for categories (matching the data types in DataFrame)
    num_categories = len(unique_categories)
    cmap = cm.get_cmap('viridis', num_categories)
    category_colors = {category: cmap(i) for i, category in enumerate(unique_categories)}

    if use_barplot:
        # Plot grouped barplots representing the mean and std dev
        sns.barplot(x='cluster', y='cont_variable', hue='cat_variable',
                    data=df, order=unique_labels, hue_order=unique_categories,
                    ax=ax, palette=category_colors, capsize=0.1,
                    estimator='mean', errorbar='se',
                    alpha=0.5)
        for container in ax.containers:
            for p in container.patches:
                if p.get_height() > 0 and not np.isnan(p.get_height()):
                    ax.annotate(f'{p.get_height():.2f}',
                                (p.get_x() + p.get_width() / 2., 0),
                                ha='center', va='bottom',
                                xytext=(0, 3),  # 3 points vertical offset
                                textcoords='offset points',
                                fontsize=7, color='black')
    else:
        # boxplots
        sns.boxplot(x='cluster', y='cont_variable', hue='cat_variable',
                    data=df, order=unique_labels, hue_order=unique_categories,
                    ax=ax, showfliers=False,
                    palette=category_colors,
                    boxprops=dict(alpha=0.5))

    # Plot grouped swarmplots
    sns.swarmplot(x='cluster', y='cont_variable', hue='cat_variable',
              data=df, order=unique_labels, hue_order=unique_categories,
              ax=ax, dodge=True,
              palette=category_colors,
              edgecolor='black', linewidth=0.5, size=4)
    
    # Create custom legend with markers
    markers = ['o', 's', '^', 'D', 'v', 'P', '*']
    category_markers = {category: markers[i % len(markers)] for i, category in enumerate(unique_categories)}

    num_labels = len(unique_labels)
    total_collections = num_labels * num_categories
    
    # Get all collections created by the swarmplot
    swarm_collections = ax.collections[-total_collections:]
    
    # Create the list of markers in the same order as the hue_order
    hue_markers = [category_markers[cat] for cat in unique_categories]

    # Loop through all swarm collections and apply the markers in a repeating pattern
    for i, collection in enumerate(swarm_collections):
        # The marker repeats for each label, so we use the modulo operator
        marker_style = hue_markers[i % num_categories]
        
        path = matplotlib.markers.MarkerStyle(marker_style).get_path().transformed(
            matplotlib.markers.MarkerStyle(marker_style).get_transform())
        collection.set_paths([path])

    # Update x-axis labels
    ax.set_xticks(range(len(unique_labels)))
    ax.set_xticklabels([f'Cluster {label}' for label in unique_labels])

    legend_elements = [
        Line2D([0], [0], marker=category_markers[cat], color='w', label=cat,
               markerfacecolor=category_colors[cat], markeredgecolor='k', markersize=8)
        for cat in unique_categories
    ]

    # Remove automatic legend and add custom one
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()
    ax.legend(handles=legend_elements, loc='best')


def plot_evaluation_results(
        labeled_dataset: Dataset,
        evaluate_instructions: list[str|tuple[str, str]],
        save_path: str,
        use_barplot_instead_of_box: bool = False,
):
    n_col = len(evaluate_instructions)
    labels = np.array([-1 if pd.isna(label) else int(label) 
                       for label in labeled_dataset.get_param_list('clustering_label')], dtype=int)
    fig, axses = plt.subplots(1, n_col, figsize=(n_col * 5, 5), constrained_layout=True)
    for ax, instruction in zip(axses, evaluate_instructions):
        if isinstance(instruction, str):
            evaluate_variable = np.array(labeled_dataset.get_param_list(instruction))
            if is_continuous(evaluate_variable):
                _ax_evaluation_box(ax, evaluate_variable, labels, 
                                   use_barplot=use_barplot_instead_of_box)
                ax.set_xlabel("Clusters")
                ax.set_ylabel(instruction)
            else:
                _ax_evaluation_count(ax, evaluate_variable, labels)
                ax.set_xlabel("Clusters")
                ax.set_ylabel("Count")
            ax.set_title(instruction)
        elif isinstance(instruction, tuple):
            assert len(instruction) == 2
            cat_variable = np.array(labeled_dataset.get_param_list(instruction[0]))
            cont_variable = np.array(labeled_dataset.get_param_list(instruction[1]))
            _ax_evaluation_category_dist(ax, cat_variable, cont_variable, labels,
                                         use_barplot=use_barplot_instead_of_box)
            ax.set_xlabel("Clusters")
            ax.set_ylabel(instruction[1])
            ax.set_title(f"{instruction[0]} vs {instruction[1]}")
            if instruction[1] == "qEPSC (pA)":
                ax.set_ylim(0, 22)
            elif instruction[1] == "Depth (μm)":
                ax.set_ylim(0, 350)
        else:
            raise ValueError(f"Unknown instruction {instruction}")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=100)
    plt.close(fig)