from typing import Optional, Dict, Any
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import pandas as pd
import os

from src.plotter.stats_plotting import add_stats_and_fit_line, add_stats_and_plot_comparison_line
from src.plotter.utils import valid_file_string
from src.data_core import Dataset 

# Helper function for data preparation
def _prepare_dataframe(dataset: Dataset, x_key: str, y_key: str, color_key: Optional[str]) -> pd.DataFrame:
    """Extracts and cleans data into a pandas DataFrame."""
    data: Dict[str, Any] = {
        'x': dataset.get_param_list(x_key),
        'y': dataset.get_param_list(y_key),
    }
    if color_key:
        data['color'] = dataset.get_param_list(color_key)

    df = pd.DataFrame(data)
    df.dropna(subset=['x', 'y'], inplace=True)

    if not len(df):
        raise ValueError(f"No valid numeric data points found for '{x_key}' and '{y_key}'.")
    return df

def _is_continuous(data) -> bool:
    return pd.api.types.is_numeric_dtype(data)


# Helper function for plotting scatter points
def _draw_scatter_points(ax: plt.Axes, df: pd.DataFrame, color_key: Optional[str], test: Optional[str] = "pearson") -> None:
    """Handles the logic for drawing scatter points with or without color encoding."""
    # Case 1: No color key provided
    if not color_key:
        ax.scatter(df['x'], df['y'], alpha=0.7)
        add_stats_and_fit_line(ax, df['x'].to_numpy(), df['y'].to_numpy(), test=test)
        return

    # Case 2: Color key is numeric
    is_numeric_color = _is_continuous(df['color'])
    if is_numeric_color:
        valid_color_df = df.dropna(subset=['color'])
        nan_color_df = df[df['color'].isna()]
        
        # Plot points with valid numeric color
        scatter = ax.scatter(valid_color_df['x'], valid_color_df['y'], 
                             c=valid_color_df['color'], cmap='viridis', alpha=0.7)
        plt.colorbar(scatter, ax=ax, label=color_key)

        # Plot points with missing color data in gray
        if not nan_color_df.empty:
            ax.scatter(nan_color_df['x'], nan_color_df['y'], c='gray', alpha=0.5, label='Missing color data')        
        
        add_stats_and_fit_line(ax, valid_color_df['x'].to_numpy(), valid_color_df['y'].to_numpy(), test=test)

    # Case 3: Color key is categorical
    else:
        categories = df['color'].dropna().unique()
        colors = cm.get_cmap('tab10')((np.arange(len(categories))%10)/10)
        color_map = dict(zip(categories, colors))

        for category, color in color_map.items():
            subset = df[df['color'] == category]
            ax.scatter(subset['x'], subset['y'], c=[color], label=str(category), alpha=0.7)
        
        nan_color_df = df[df['color'].isna()]
        if not nan_color_df.empty:
            ax.scatter(nan_color_df['x'], nan_color_df['y'], c='gray', alpha=0.5, label='Missing color data')
        
        for category, color in color_map.items():
            subset = df[df['color'] == category]
            add_stats_and_fit_line(ax, subset['x'].to_numpy(), subset['y'].to_numpy(), test=test, line_color=color)


def plot_correlation(
    dataset: Dataset, 
    x_key: str, 
    y_key: str,
    color_key: Optional[str] = None,
    test: Optional[str] = "pearson",
    save_path = None,
) -> None:
    """
    Plots an elegant correlation scatter between two parameters in a dataset.

    Args:
        dataset: Dataset object containing the data.
        x_key: Parameter name for the x-axis.
        y_key: Parameter name for the y-axis.
        color_key: Optional parameter name for coloring points.
        test: Optional correlation test ('pearson' or 'spearman').
              If None, no statistical analysis is performed.
    """
    # 1. Prepare and clean data
    clean_df = _prepare_dataframe(dataset, x_key, y_key, color_key)
    
    # 2. Setup the plot
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    
    # 3. Draw the scatter points
    _draw_scatter_points(ax, clean_df, color_key, test=test)

    # 5. Finalize plot aesthetics
    ax.set_xlabel(x_key, fontsize=12)
    ax.set_ylabel(y_key, fontsize=12)
    ax.set_title(f"Correlation between {y_key} and {x_key}", fontsize=14)
    ax.grid(True, linestyle='--', alpha=0.5)
    
    if any(ax.get_legend_handles_labels()):
        ax.legend(loc='best', ncol=2)

    if save_path:
        os.makedirs(save_path, exist_ok=True)
        y_str, x_str, color_str = valid_file_string(y_key), valid_file_string(x_key), "color_by_" + valid_file_string(color_key) if color_key else "NoColor"
        plt.savefig(os.path.join(save_path, f"{y_str}_vs_{x_str}_{color_str}.png"), dpi=300)
    else:
        plt.show()
    plt.close(fig)




# Main comparison plotting function
def plot_comparison(
        dataset: Dataset,
        x_key: str,
        y_key: str,
        color_key: Optional[str] = None,
        save_path: Optional[str] = None,
) -> None:
    """
    Plots a boxplot with a stripplot overlay to compare a continuous variable
    across different categories. The stripplot provides better visual separation
    from the boxplot compared to a swarmplot.

    Args:
        dataset: Dataset object containing the data.
        x_key: Categorical parameter name for the x-axis.
        y_key: Numeric parameter name for the y-axis.
        color_key: Optional parameter to group data by hue.
        save_path: Optional directory path to save the plot.
    """
    # 1. Prepare and clean data
    clean_df = _prepare_dataframe(dataset, x_key, y_key, color_key)
    if _is_continuous(clean_df["x"]):
        raise ValueError(f"x_key '{x_key}' must be categorical for plot_comparison.")
    
    # 2. Setup the plot
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)

    # 3. Draw the box and strip plots for better visual separation
    import seaborn as sns  # Add this import
    sns.boxplot(ax=ax, data=clean_df, x='x', y='y', hue='color' if color_key else None,
                boxprops=dict(alpha=0.6), showfliers=False) 
    
    sns.stripplot(ax=ax, data=clean_df, x='x', y='y', hue='color' if color_key else None, 
                  color='k' if not color_key else None,
                  dodge=True if color_key else False, jitter=0.2, size=4, alpha=0.7)

    # 4. Add statistical analysis
    # Perform stats on the whole dataset, not per hue group, for simplicity.
    if not color_key:
        add_stats_and_plot_comparison_line(ax, clean_df['x'].to_numpy(), clean_df['y'].to_numpy())

    # 5. Finalize plot aesthetics (match plot_correlation)
    ax.set_xlabel(x_key, fontsize=12)
    ax.set_ylabel(y_key, fontsize=12)
    ax.set_title(f"Comparison of {y_key} by {x_key}", fontsize=14)
    ax.grid(True, linestyle='--', alpha=0.5)

    if any(ax.get_legend_handles_labels()):
        # Handle duplicate legend entries from box and strip plots
        handles, labels = ax.get_legend_handles_labels()
        unique_labels: Dict[str, Any] = dict(zip(labels, handles))
        ax.legend(unique_labels.values(), unique_labels.keys(), loc='best')

    # 6. Save or show the plot
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        y_str = valid_file_string(y_key)
        x_str = valid_file_string(x_key)
        color_str = f"hue_by_{valid_file_string(color_key)}" if color_key else "NoHue"
        filename = f"comparison_{y_str}_by_{x_str}_{color_str}.png"
        plt.savefig(os.path.join(save_path, filename), dpi=300)
    else:
        plt.show()

    plt.close(fig)