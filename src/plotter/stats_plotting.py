from typing import Optional
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


# Helper function for statistics and best-fit line
def add_stats_and_fit_line(ax: plt.Axes, x_array: np.ndarray, y_array: np.ndarray, test: Optional[str],
                            show_text: bool = True, line_color: str = 'red'):
    """Calculates correlation, adds a text box, and plots a line of best fit."""
    if len(x_array) < 2 or len(y_array) < 2:
        return
    textstr = ""
    if test:
        correlation_funcs = {
            'pearson': stats.pearsonr,
            'spearman': stats.spearmanr
        }

        test_func = correlation_funcs.get(test.lower())
        if not test_func:
            raise ValueError(f"Unsupported test: {test}. Use 'pearson' or 'spearman'.")

        if x_array.ndim > 1 or y_array.ndim > 1:
            raise ValueError("x_array and y_array must be 1-dimensional.")
        
        r_value, p_value = test_func(x_array, y_array)

        # Display correlation results on the plot (only if show_text is True)
        if show_text:
            textstr = f'{test.capitalize()} r = {r_value:.3f}\np-value = {p_value:.3f}'

    # Plot line of best fit
    slope, intercept, _, _, _ = stats.linregress(x_array, y_array)
    xmin, xmax = x_array.min(), x_array.max()
    dx = (xmax - xmin) * 0.1
    x_line = np.linspace(xmin - dx, xmax + dx, 10)
    y_line = intercept + slope * x_line
    ax.plot(x_line, y_line, '--', linewidth=2, color=line_color, label=textstr)


# Helper for comparison statistics annotation
def add_stats_and_plot_comparison_line(ax: plt.Axes, x_array: np.ndarray, y_array: np.ndarray) -> None:
    """Performs t-test for 2 groups or ANOVA for >2 groups and plots a bar chart."""
    # Identify groups based on categorical x
    unique_groups = np.unique(x_array)
    num_groups = len(unique_groups)

    if num_groups < 2:
        return

    # Group the y_array data by the unique categories in x_array
    grouped_data = [y_array[x_array == group] for group in unique_groups]

    # Perform statistical test
    stat_str = ""
    if num_groups == 2:
        # Independent t-test for two groups
        t_stat, p_value = stats.ttest_ind(grouped_data[0], grouped_data[1])
        stat_str = f'T-test: t = {t_stat:.2f}\np = {p_value:.3g}'
    else:
        # ANOVA for more than two groups
        f_stat, p_value = stats.f_oneway(*grouped_data)
        stat_str = f'ANOVA: F = {f_stat:.2f}\np = {p_value:.3g}'

    # Visualize the statistical result with a bar and text
    
    # 1. Determine the y-position for the annotation bar.
    # It should be placed above the highest data point in the relevant groups.
    y_max = np.max(y_array)
    y_range = np.max(y_array) - np.min(y_array)
    # Handle cases with no variance to avoid zero margin
    if y_range == 0:
        y_range = y_max if y_max != 0 else 1.0

    # Define the height of the annotation bar and its ticks
    bar_height = y_max + y_range * 0.15
    tick_height = y_range * 0.05

    # 2. Determine the x-positions for the annotation bar.
    # For categorical plots, groups are typically at integer positions 0, 1, 2...
    # The bar will span from the first group to the last group.
    x1, x2 = 0, num_groups - 1

    # 3. Plot the horizontal bar and vertical ticks.
    ax.plot([x1, x2], [bar_height, bar_height], lw=1.5, c='k')
    ax.plot([x1, x1], [bar_height - tick_height, bar_height], lw=1.5, c='k')
    ax.plot([x2, x2], [bar_height - tick_height, bar_height], lw=1.5, c='k')

    # 4. Add the statistical result as text above the bar.
    ax.text((x1 + x2) * 0.5, bar_height + tick_height, stat_str,
            ha='center', va='bottom', color='k')
    
    # 5. Adjust plot y-axis limits to ensure the annotation is fully visible.
    # We increase the top limit slightly above the text annotation.
    current_top_lim = ax.get_ylim()[1]
    new_top_lim = bar_height + y_range * 0.2
    ax.set_ylim(top=max(current_top_lim, new_top_lim))