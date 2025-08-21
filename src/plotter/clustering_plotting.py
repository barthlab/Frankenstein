import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


def plot_clustering_results(data: pd.DataFrame, labels: np.ndarray, title: str, save_path: str):
    """
    Creates and saves a scatter plot of clustering results.

    Functionality:
    1. Check if the input `data` has exactly 2 columns. If not, raise a ValueError as this function is for visualizing 2D data.
    2. Create a new figure and axes using `plt.subplots()`.
    3. Use `sns.scatterplot()` to plot the data.
       - x-axis: `data.iloc[:, 0]`
       - y-axis: `data.iloc[:, 1]`
       - hue: `labels` (the cluster assignments)
       - palette: 'viridis' or another suitable colormap
       - legend: 'full'
    4. Set the plot title using the `title` parameter. The title should be descriptive.
    5. Ensure the save directory from `save_path` exists using `os.makedirs(os.path.dirname(save_path), exist_ok=True)`.
    6. Save the figure to the `save_path`.
    7. Close the plot to free memory.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if data.shape[1] != 2:
        raise ValueError("plot_clustering_results expects 2D data (exactly 2 columns)")

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    sns.scatterplot(
        ax=ax,
        x=data.iloc[:, 0],
        y=data.iloc[:, 1],
        hue=labels,
        palette='viridis',
        legend='full',
        s=40,
        alpha=0.9,
    )

    ax.set_xlabel(data.columns[0])
    ax.set_ylabel(data.columns[1])
    ax.set_title(title.replace(' | ', '\n'))
    ax.grid(True, linestyle='--', alpha=0.4)

    # 5. Ensure save directory exists
    directory = os.path.dirname(save_path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    # 6. Save and close
    fig.savefig(save_path, dpi=300)
    plt.close(fig)

