import re
import os
from typing import Optional, Dict, Any
import numpy as np


def format_params_for_title(params: Dict[str, Any]) -> str:
    parts = []
    for k, v in params.items():
        parts.append(f"{k}={v}")
    return ", ".join(parts)


def valid_file_string(s: Optional[str], max_len: int = 100) -> str:
    """
    Convert a string to a valid filename by replacing invalid characters and
    ensuring a safe length.
    """
    if not s:
        return "None"
    
    # Remove leading/trailing whitespace
    s = s.strip()

    # Replace invalid filename characters with an underscore
    # This includes < > : " / \ | ? * and control characters
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '', s)

    # Prevent "File name too long" errors by truncating
    if len(s) > max_len:
        # Truncate while preserving the file extension, if one exists
        name, ext = os.path.splitext(s)
        s = name[:max_len - len(ext)] + ext

    # On Windows, some names are reserved. Add an underscore to avoid issues.
    reserved = {
        'CON', 'PRN', 'AUX', 'NUL', 'COM1', 'COM2', 'COM3', 'COM4',
        'COM5', 'COM6', 'COM7', 'COM8', 'COM9', 'LPT1', 'LPT2', 'LPT3',
        'LPT4', 'LPT5', 'LPT6', 'LPT7', 'LPT8', 'LPT9'
    }
    if os.path.splitext(s)[0].upper() in reserved:
        s = '_' + s
        
    # A filename can't be empty or just dots
    if not s or s.strip('.') == '':
        return 'Empty'

    return s


def _merge_intervals(intervals):
    """Helper function to merge overlapping intervals."""
    if not intervals:
        return []
    
    # Sort intervals based on their start point
    intervals.sort(key=lambda x: x[0])
    
    merged = [intervals[0]]
    for current in intervals[1:]:
        previous = merged[-1]
        # If the current interval overlaps with the previous one, extend the previous one
        if current[0] <= previous[1]:
            merged[-1] = (previous[0], max(previous[1], current[1]))
        else:
            merged.append(current)
            
    return merged

def beeswarm(y, diameter=1.0):
    """
    Calculates x-coordinates for a bee swarm plot using a greedy algorithm.

    This improved algorithm places points one by one, sorted by their y-value,
    finding the position closest to the center line (x=0) that does not overlap
    with any previously placed points. This avoids the "V-shape" artifacts
    common in simpler binning-based methods and produces plots similar to
    those from libraries like Seaborn.

    Args:
        y (array-like): The input data points (y-coordinates).
        diameter (float, optional): The minimum separation between the centers
                                    of two points. This value is crucial for
                                    controlling the plot's appearance and should
                                    be tuned based on the point size used in the
                                    final visualization. Defaults to 1.0.

    Returns:
        numpy.ndarray: An array of x-coordinates corresponding to the input y-array.
    """
    y = np.asarray(y)
    if y.size <= 1:
        return np.zeros_like(y, dtype=float)

    # Sort y-values while keeping track of original indices to unsort later
    sorted_indices = np.argsort(y)
    y_sorted = y[sorted_indices]

    x_sorted = np.zeros(len(y))
    # Keep track of (x, y) coordinates of points already placed
    placed_points = []
    
    # Pre-calculate squared diameter for efficiency in distance checks
    diameter_sq = diameter**2

    # Process each point one by one in sorted y-order
    for i in range(len(y_sorted)):
        yi = y_sorted[i]

        # Optimization: only consider recent points that could possibly overlap
        placed_points = [p for p in placed_points if yi - p[1] < diameter]

        if not placed_points:
            # If this is the first point or no neighbors are close, place it at the center
            x_sorted[i] = 0.0
            placed_points.append((0.0, yi))
            continue

        # Calculate forbidden x-intervals based on neighbors' positions
        forbidden_intervals = []
        for xn, yn in placed_points:
            dy_sq = (yi - yn)**2
            # Only points within `diameter` on the y-axis can constrain the x-position
            if dy_sq < diameter_sq:
                dx = np.sqrt(diameter_sq - dy_sq)
                forbidden_intervals.append((xn - dx, xn + dx))

        # Merge overlapping forbidden intervals to get a clear picture of available space
        merged_intervals = _merge_intervals(forbidden_intervals)

        # Find the position closest to 0 in the allowed regions
        pos = 0.0
        is_zero_valid = True
        for start, end in merged_intervals:
            if start <= 0.0 <= end:
                is_zero_valid = False
                break
        
        if is_zero_valid:
            pos = 0.0
        else:
            # If the center (0) is forbidden, find the closest available spot,
            # which must be at the edge of one of the forbidden intervals.
            min_abs_pos = float('inf')
            
            for start, end in merged_intervals:
                if abs(start) < min_abs_pos:
                    min_abs_pos = abs(start)
                    pos = start
                if abs(end) < min_abs_pos:
                    min_abs_pos = abs(end)
                    pos = end

        x_sorted[i] = pos
        placed_points.append((pos, yi))

    # Reorder the calculated x-coordinates to match the original y-array's order
    final_x = np.zeros(len(y))
    final_x[sorted_indices] = x_sorted

    return final_x
