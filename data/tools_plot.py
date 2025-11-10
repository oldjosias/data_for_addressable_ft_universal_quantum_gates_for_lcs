from typing import Any, Union,Tuple

import os
import ast
import re
import pathlib
import matplotlib.cm as cm
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit, root_scalar
from scipy.interpolate import interp1d
from tabulate import tabulate
from sigfig import round

def parse_experiment_string(s: str) -> dict:
    # Split by commas that are not inside braces or quotes
    parts = re.split(r',\s*(?=[^{}]*?(?:\{|$))', s)
    result = {}

    for part in parts:
        if not part.strip():
            continue
        key, value = part.split('=', 1)
        key = key.strip()
        value = value.strip()

        # Try to safely evaluate Python literals (e.g. dicts, numbers, strings)
        try:
            parsed_value = ast.literal_eval(value)
        except Exception:
            parsed_value = value

        result[key] = parsed_value

    return result

def reload_data(DIR, filter_time: bool = False, not_older_than: str = 'today', add_columns: dict[str, str] = None, replace_vals: dict[str, tuple[str, str]] = None, add_file_path : bool = False):
    if filter_time:
        date_from = datetime.today().date() if not_older_than == 'today' else datetime.fromisoformat(not_older_than).date()

    PATH = os.path.join(os.getcwd(), DIR)
    files = [pathlib.Path(os.path.join(PATH, FILE)) for FILE in os.listdir(PATH) if FILE.endswith('.csv')]

    # Initialize an empty list to store individual DataFrames
    dfs = []

    # Loop through each CSV file and read its data into a DataFrame
    for file in files:
        file_path = os.path.join(PATH, file)

        try:
            date = datetime.fromisoformat(file.name.__str__().split('_')[1]).date()

            if filter_time and date < date_from:
                continue
        except:
            print('can\'t filter by date because of file name format, skipping...')

        df = pd.read_csv(file_path)

        if add_columns is not None:
            for col, val in add_columns.items():
                if col not in df.columns:
                    df[col] = val
            df.to_csv(file_path, index=False)

        if replace_vals is not None:
            for col, (old_val, new_val) in replace_vals.items():
                if col in df.columns:
                    df[col] = df[col].replace(old_val, new_val)
            df.to_csv(file_path, index=False)

        if add_file_path and 'file_path' not in df.columns:
            df['file_path'] = file_path
            df.to_csv(file_path, index=False)

        dfs.append(df)

    # Concatenate all DataFrames in the list into one
    df_all = pd.concat(dfs, ignore_index=True)

    return df_all

def cm2inch(*tupl):
    inch = 2.54
    if isinstance(tupl[0],tuple):
        return tuple(i/inch for i in tupl[0])
    else:
        return tuple(i/inch for i in tupl)
    
def generate_plot_size(cmd_arg : str) -> tuple[float]:
        if cmd_arg.split('x')[0] == 'fw':
                plot_size_w = 17.9219
                plot_size_h = float(cmd_arg.split('x')[1])
        elif cmd_arg.split('x')[0] == 'hw':
                plot_size_w = 8.64468
                plot_size_h = float(cmd_arg.split('x')[1])
        elif cmd_arg.split('x')[0] == 'tw':
                plot_size_w = 17.9219/3
                plot_size_h = float(cmd_arg.split('x')[1])
        elif cmd_arg.split('x')[0] == 'ffw':
                plot_size_w = 20
                plot_size_h = float(cmd_arg.split('x')[1])
        else:
                plot_size_w = float(cmd_arg.split('x')[0])
                plot_size_h = float(cmd_arg.split('x')[1])
        FS = cm2inch(plot_size_w,plot_size_h)
        return FS

def error_bar(p : np.ndarray, N : int, kind : str = 'wald'):
    if isinstance(p, pd.Series):
        p = p.to_numpy()
    if kind == 'wald':
        return np.sqrt((p * (1-p)) / N)
    elif kind == 'wilson':
        p_plus = N/(N+1) * (p + 1/(2*N) + np.sqrt((p * (1-p) / N) + 1/(4*N**2)))
        p_minus = N/(N+1) * (p + 1/(2*N) - np.sqrt((p * (1-p) / N) + 1/(4*N**2)))
        error_bars = (p_plus - p_minus)/2
        return error_bars

def get_failure_rate_data(
    df: pd.DataFrame,
    configs: list[dict[str, Any]],
    n_fail_threshold: Union[int, float, None] = 10,
    verbose: bool = False
) -> list[Tuple[dict[tuple[tuple[str, Any], ...], dict[str, pd.Series]], dict[str, Any]]]:
    """
    Process DataFrame to extract failure rate data and fixed parameter values for specified configurations.
    Groups data by parameters, applies filters, and optionally combines basis measurements.
    Returns a list of tuples, each containing:
    - A dictionary with keys as tuples of (param_name, value) pairs for vary_params, mapping to dicts with 'x', 'y', 'yerr' Series.
    - A dictionary with fixed parameter column names and their exact-match condition values.

    Parameters:
    - df: DataFrame with raw experiment data (including 'p', 'n_shots', 'n_fails', and parameter columns)
    - configs: List of dictionaries, each with:
        - 'fixed_params': List of dicts with 'column', 'condition', optional 'context'
        - 'vary_params': List of parameters to vary (must not include basis_column if combine_bases=True)
        - 'x_column': Column name or function of df for x-axis (default: 'p')
        - 'y_column': Column name or function of df for y-axis (default: lambda df: df['n_fails'] / df['n_shots'])
        - 'combine_bases': If True, compute p_L as 1 - (1 - p_L^x)(1 - p_L^z) for basis='x' and 'z' (default: False)
        - 'basis_column': Name of the column containing basis values (default: 'basis')
    - n_fail_threshold: If set, discards data where n_fails <= n_fail_threshold (default: 10)
    - verbose: If True, print debugging information (default: False)

    Returns:
    - data_and_params_list: List of tuples, each containing:
        - plotted_data: Dict mapping tuples of (param_name, value) pairs to {'x': Series, 'y': Series, 'yerr': Series}
        - fixed_params_values: Dict mapping fixed parameter column names to their condition values
    """
    # Initialize list to store (data, fixed_params) tuples for each config
    data_and_params_list = []

    # Process each configuration
    for idx, config in enumerate(configs):
        if verbose:
            print(f'config {idx}: \n', config)
        fixed_params = config.get('fixed_params', [])
        vary_params = config.get('vary_params', [])
        x_column = config.get('x_column', 'p')
        y_column = config.get('y_column', lambda df: df['n_fails'] / df['n_shots'])
        combine_bases = config.get('combine_bases', False)
        basis_column = config.get('basis_column', 'basis')

        # Validate combine_bases
        if combine_bases:
            if basis_column not in df.columns:
                raise ValueError(f"Config {idx}: '{basis_column}' column not found in DataFrame. "
                                 f"Ensure the DataFrame contains the column specified by 'basis_column' (default: 'basis') "
                                 f"or set combine_bases=False.")
            if basis_column in vary_params:
                raise ValueError(f"Config {idx}: '{basis_column}' must not be in vary_params when combine_bases=True")
            if not set(['x', 'z']).issubset(df[basis_column].unique()):
                raise ValueError(f"Config {idx}: DataFrame must contain 'x' and 'z' in '{basis_column}' column")

        # Define the columns to group by
        group_cols = [col for col in df.columns if col not in ['n_shots', 'n_fails', 'n_discards', 'file_path']]
        if combine_bases:
            group_cols = [col for col in group_cols if col != basis_column]

        # Group the data and aggregate 'n_shots' and 'n_fails'
        if 'n_discards' in df.columns:
            grouped = df.groupby(group_cols).agg({'n_shots': 'sum', 'n_fails': 'sum', 'n_discards': 'sum'}).reset_index()
        else:
            grouped = df.groupby(group_cols).agg({'n_shots': 'sum', 'n_fails': 'sum'}).reset_index()

        
        # Apply n_fail_threshold if provided
        if n_fail_threshold is not None:
            grouped = grouped[grouped['n_fails'] >= n_fail_threshold]
        
        # Filter the grouped DataFrame based on fixed_params
        filtered = grouped.copy()
        fixed_params_values = {}  # Store exact-match fixed parameter values
        fixed_cols = [spec['column'] for spec in fixed_params]
        for spec in fixed_params:
            col = spec.get('column')
            condition = spec.get('condition')
            context = spec.get('context', None)
            
            if col not in filtered.columns:
                print(f"Warning (config {idx}): '{col}' not found in DataFrame columns.")
                continue
            
            # Apply context if present
            # Enhanced context handling: support multiple columns, values, and logical connections
            if context:
                # If context is a dict with 'columns', 'values', and optional 'logic'
                if 'columns' in context and 'values' in context:
                    columns = context['columns']
                    values = context['values']
                    logic = context.get('logic', 'and').lower()
                    if not isinstance(columns, list) or not isinstance(values, list) or len(columns) != len(values):
                        print(f"Warning (config {idx}): Context 'columns' and 'values' must be lists of equal length.")
                        mask = pd.Series(True, index=filtered.index)
                    else:
                        masks = []
                        for ccol, cval in zip(columns, values):
                            if ccol not in filtered.columns:
                                print(f"Warning (config {idx}): Context column '{ccol}' not found in DataFrame columns.")
                                masks.append(pd.Series(False, index=filtered.index))
                            else:
                                masks.append(filtered[ccol] == cval)
                        if logic == 'and':
                            mask = masks[0]
                            for m in masks[1:]:
                                mask = mask & m
                        elif logic == 'or':
                            mask = masks[0]
                            for m in masks[1:]:
                                mask = mask | m
                        else:
                            print(f"Warning (config {idx}): Unknown logic '{logic}' in context, defaulting to 'and'.")
                            mask = masks[0]
                            for m in masks[1:]:
                                mask = mask & m
                # Fallback to single column/value as before
                else:
                    context_col = context.get('column')
                    context_val = context.get('value')
                    if context_col not in filtered.columns:
                        print(f"Warning (config {idx}): Context column '{context_col}' not found in DataFrame columns.")
                        mask = pd.Series(True, index=filtered.index)
                    else:
                        mask = filtered[context_col] == context_val
            else:
                mask = pd.Series(True, index=filtered.index)
            
            # Apply the condition
            if callable(condition):
                filtered = filtered[mask & filtered[col].apply(condition) | ~mask]
            elif isinstance(condition, tuple) and len(condition) == 2 and condition[1] == 'c':
                other_col = condition[0]
                if other_col not in filtered.columns:
                    print(f"Warning (config {idx}): Column reference '{other_col}' not found in DataFrame columns.")
                    continue
                filtered = filtered[mask & (filtered[col] == filtered[other_col]) | ~mask]
            else:
                filtered = filtered[mask & (filtered[col] == condition) | ~mask]
                if not context:  # Only store exact matches (no context)
                    fixed_params_values[col] = condition
        
        # Check if there is data after filtering
        if filtered.empty:
            print(f"Warning (config {idx}): No data matches the fixed parameters or n_fail_threshold.")
            data_and_params_list.append(({}, fixed_params_values))
            continue
        
        # Compute n based on lattice_style and d
        if 'lattice_style' in filtered.columns:
            filtered['n'] = filtered.apply(
                lambda row: 2*row['d']**2 - 1 if row['lattice_style'] == 'rotated' else 4*row['d']**2 - 4*row['d'] + 1,
                axis=1
            )
        
        # Handle combine_bases
        if combine_bases:
            # Merge back with original df to get basis_column
            merge_cols = [col for col in df.columns if col not in ['n_shots', 'n_fails', 'file_path']]
            filtered = filtered.merge(df[merge_cols + ['n_shots', 'n_fails']], on=merge_cols, how='left')
            
            # Pivot to get p_L^x and p_L^z
            pivot = filtered.groupby(group_cols + [basis_column]).agg({'n_shots': 'sum', 'n_fails': 'sum'}).reset_index()
            pivot['p_L'] = pivot['n_fails'] / pivot['n_shots']
            pivot = pivot.pivot_table(index=group_cols, columns=basis_column, values=['p_L', 'n_shots', 'n_fails'])
            
            # Flatten column names
            pivot.columns = [f'{col[0]}_{col[1]}' for col in pivot.columns]
            pivot = pivot.reset_index()
            
            # Check for missing x or z data
            if 'p_L_x' not in pivot.columns or 'p_L_z' not in pivot.columns:
                print(f"Warning (config {idx}): Missing 'x' or 'z' basis data in '{basis_column}' after pivoting.")
                data_and_params_list.append(({}, fixed_params_values))
                continue
            
            # Compute combined p_L
            filtered = pivot
            filtered['y'] = 1 - (1 - filtered['p_L_x']) * (1 - filtered['p_L_z'])
            
            # Compute error bars using error propagation
            filtered['var_x'] = filtered['p_L_x'] * (1 - filtered['p_L_x']) / filtered['n_shots_x']
            filtered['var_z'] = filtered['p_L_z'] * (1 - filtered['p_L_z']) / filtered['n_shots_z']
            filtered['y_eb'] = np.sqrt(
                (1 - filtered['p_L_z'])**2 * filtered['var_x'] +
                (1 - filtered['p_L_x'])**2 * filtered['var_z']
            )
        else:
            # Compute x and y values
            if callable(x_column):
                filtered['x'] = x_column(filtered)
            elif isinstance(x_column, str) and x_column in filtered.columns:
                filtered['x'] = filtered[x_column]
            else:
                raise ValueError(f"x_column (config {idx}) must be a callable or a valid column name, got {x_column}")
            
            if callable(y_column):
                filtered['y'] = y_column(filtered)
            elif isinstance(y_column, str) and y_column in filtered.columns:
                filtered['y'] = filtered[y_column]
            else:
                raise ValueError(f"y_column (config {idx}) must be a callable or a valid column name, got {y_column}")
            
            # Calculate error bars
            filtered['y_eb'] = error_bar(filtered['y'], filtered['n_shots'], kind='wilson')
        
        # Compute x values for combine_bases case
        if combine_bases:
            if callable(x_column):
                filtered['x'] = x_column(filtered)
            elif isinstance(x_column, str) and x_column in filtered.columns:
                filtered['x'] = filtered[x_column]
            else:
                raise ValueError(f"x_column (config {idx}) must be a callable or a valid column name, got {x_column}")
        
        # Collect data for each group
        plotted_data = {}
        for _, group in filtered.groupby(vary_params):
            group = group.sort_values('x')
            # Create tuple key from vary_params as (param_name, value) pairs
            vary_key = tuple(sorted((param, group[param].iloc[0]) for param in vary_params))
            plotted_data[vary_key] = {
                'x': group['x'],
                'y': group['y'],
                'yerr': group['y_eb']
            }
            
            # Verbose output
            if verbose:
                print('** ', dict(vary_key))
                p = group['x'].to_numpy()
                nf = group['n_fails'].to_numpy()
                ns = group['n_shots'].to_numpy()
                print(tabulate(np.array([p, nf, ns]).T, floatfmt=('.5f', '.0f', '.0f')))
        
        # Store processed data and fixed params
        data_and_params_list.append((plotted_data, fixed_params_values))

    return data_and_params_list

def find_intersection(x_data, y_data, y_err, target_func):
    # Interpolate the data with errors
    interp_central = interp1d(x_data, y_data, kind='linear', fill_value='extrapolate')
    interp_lower = interp1d(x_data, y_data - y_err, kind='linear', fill_value='extrapolate')
    interp_upper = interp1d(x_data, y_data + y_err, kind='linear', fill_value='extrapolate')

    # Function to find intersection using root finding
    def f_intersection(interp_func):
        def obj(x):
            return target_func(x) - interp_func(x)
        # Use root_scalar to find the root of the difference function
        res = root_scalar(obj, bracket=(x_data.min(), x_data.max()), method='brentq')
        if res.converged:
            x_inter = res.root
            y_inter = target_func(x_inter)
            return x_inter, y_inter
        else:
            raise ValueError("Root finding did not converge")

    # Find intersections
    x_central, y_central = f_intersection(interp_central)
    x_lower, y_lower = f_intersection(interp_lower)
    x_upper, y_upper = f_intersection(interp_upper)


    # Compute errors
    x_err = abs((x_upper - x_lower) / 2)
    dy_dx = 3 * (1 - x_central)**2
    y_err = abs(dy_dx) * x_err
    
    return x_central, y_central, x_err, y_err

def plot_failure_rate(
    df: pd.DataFrame,
    subplot_configs: list[dict[str, Any]],
    nrows: int = 1,
    ncols: int = 1,
    add_textbox: bool = False,
    n_fail_threshold: Union[int, float, None] = 10,
    sharex: bool = False,
    sharey: bool = False,
    verbose: bool = False,
    **kwargs
) -> tuple[plt.Figure, list[plt.Axes], list[dict[tuple[Any, ...], dict[str, pd.Series]]], list[list]]:
    """
    Plot multiple subplots of y_column vs. x_column with error bars and optional curve fitting.
    Assigns:
    - Colors based on the first parameter in vary_params,
    - Linestyles based on the second parameter in vary_params (if present),
    - Markers based on the third parameter in vary_params (if present).
    Legend shows:
    - Rectangles for colors (first param),
    - Lines only for linestyles (second param),
    - Markers only for markers (third param).
    Supports fixed_params as a list of filter specifications with optional context.
    Notifies about differing non-fixed parameters and ambiguous plot properties.
    Ensures textbox and legend do not overlap in each subplot.
    
    Parameters:
    - df: DataFrame with raw experiment data (including 'p', 'n_shots', 'n_fails', and parameter columns)
    - subplot_configs: List of dictionaries, each with:
        - 'fixed_params': List of dicts with 'column', 'condition', optional 'context'
        - 'vary_params': List of parameters to vary
        - 'x_column': Column name or function of df for x-axis (default: 'p')
        - 'y_column': Column name or function of df for y-axis (default: lambda df: df['n_fails'] / df['n_shots'])
        - 'title': Plot title (default: "p_L vs. p")
        - 'xlabel': Custom x-axis label (default: column name or 'x')
        - 'ylabel': Custom y-axis label (default: column name or 'y')
        - 'fit_func': Callable for curve fitting (e.g., lambda x, a, b: a * x + b), or None (default: None)
        - 'p0': Initial guess for fit parameters (default: [1.0, 1.0])
        - 'alpha': Transparency for markers (0.0 to 1.0, default: 1.0)
        - 'fixed_fit_param': Name of a vary_params column to use as a fixed parameter in fit_func (default: None)
        - 'series_styles': Dict mapping tuples of vary_params values to style dicts (e.g., {'alpha': 0.5}) (default: {})
    - nrows: Number of rows in the subplot grid (default: 1)
    - ncols: Number of columns in the subplot grid (default: 1)
    - add_textbox: If True, adds a textbox with fixed parameter values (exact matches only) to each subplot
    - n_fail_threshold: If set, discards data where n_fails <= n_fail_threshold (default: 10)
    - sharex: If True, share x-axis across subplots (default: False)
    - sharey: If True, share y-axis across subplots (default: False)
    - **kwargs: Additional arguments, including:
        - figsize: Tuple of (width, height) for figure size (default: (10, 6))
    
    Returns:
    - fig: matplotlib Figure object
    - axes: List of matplotlib Axes objects (one per subplot)
    - plotted_data_list: List of dictionaries with keys as tuples of vary_params values and values as dicts with 'x', 'y', 'yerr' Series
    - legend_elements_list: List of lists of legend elements (Rectangle or Line2D) for each subplot
    """
    # Extract kwargs with defaults
    figsize = kwargs.get('figsize', (10, 6))
    colormap = kwargs.get('colormap', 'tab10')
    num_colors = kwargs.get('num_colors',10)
    outside_axes = kwargs.get('outside_axes', True)
    extend_x_fit_to = kwargs.get('extend_x_fit_to',None)
    fit_label = kwargs.get('fit_label',True)
    filter_x_values_for_plot = kwargs.get('filter_x_values_for_plot',None)
    cl = kwargs.get('constrained_layout', True)
    custom_marker_map = kwargs.get('custom_marker_map', None)
    also_use_different_markers = kwargs.get('also_use_different_markers',False)

    # Validate number of subplots
    n_subplots = nrows * ncols
    if len(subplot_configs) > n_subplots:
        raise ValueError(f"Number of subplot_configs ({len(subplot_configs)}) exceeds grid size ({n_subplots})")

    # Create figure and axes grid with constrained layout and shared axes if specified
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, 
                             sharex=sharex, sharey=sharey, constrained_layout=cl)
    # 
    if outside_axes and nrows > 1:
        for row in range(nrows):
            axes[row,-1].yaxis.set_label_position("right")
            axes[row,-1].yaxis.tick_right()
    axes_flat = axes.flatten()  # Flatten for easy iteration

    # Initialize lists to store plotted data and legend elements for each subplot
    plotted_data_list = []
    legend_elements_list = []
    fit_values = []

    # Process each subplot
    for idx, config in enumerate(subplot_configs):
        if verbose: 
            print(f'subplot {idx}: \n',config)
        ax = axes_flat[idx]
        fixed_params = config.get('fixed_params', [])
        vary_params = config.get('vary_params', [])
        x_column = config.get('x_column', 'p')
        y_column = config.get('y_column', lambda df: df['n_fails'] / df['n_shots'])
        title = config.get('title', 'p_L vs. p')
        xlabel = config.get('xlabel', x_column if isinstance(x_column, str) else 'x')
        ylabel = config.get('ylabel', y_column if isinstance(y_column, str) else 'y')
        fit_func = config.get('fit_func', None)
        fit_bounds = config.get('fit_bounds', (0,None))
        p0 = config.get('p0', None)  # Default initial guess for two parameters
        alpha = config.get('alpha', 1.0)  # Default alpha is fully opaque
        fillstyle = config.get('fillstyle', 'none')  # Default none is not filled
        fixed_fit_param = config.get('fixed_fit_param', None)  # Name of vary_params column to fix in fit
        series_styles = config.get('series_styles', {})  # Dict mapping vary_params tuples to style dicts
        additional_summation = config.get('additional_summation',[])
        
        # Define the columns to group by: all parameters including 'p', excluding 'n_shots', 'n_fails', 'file_path'
        group_cols = [col for col in df.columns if col not in ['n_shots', 'n_fails', 'file_path', 'unique_identifier'] + additional_summation]
        
        # Group the data and aggregate 'n_shots' and 'n_fails'
        grouped = df.groupby(group_cols).agg({'n_shots': 'sum', 'n_fails': 'sum'}).reset_index()
        # Apply n_fail_threshold if provided
        if n_fail_threshold is not None:
            grouped = grouped[grouped['n_fails'] >= n_fail_threshold]
        
        # Filter the grouped DataFrame based on fixed_params
        filtered = grouped.copy()
        textbox_params = {}  # To store exact match params for textbox
        fixed_cols = [spec['column'] for spec in fixed_params]
        for spec in fixed_params:
            col = spec.get('column')
            condition = spec.get('condition')
            context = spec.get('context', None)
            
            if col not in filtered.columns:
                print(f"Warning (subplot {idx}): '{col}' not found in DataFrame columns.")
                continue
            # Apply context if present, otherwise use a full True Series
            if context:
                context_col = context.get('column')
                context_val = context.get('value')

                if context_col not in filtered.columns:
                    print(f"Warning (subplot {idx}): Context column '{context_col}' not found in DataFrame columns.")
                    continue
                mask = filtered[context_col] == context_val
            else:
                mask = pd.Series(True, index=filtered.index)  # Full True Series for no context
            
            # Apply the condition
            if callable(condition):
                filtered = filtered[mask & filtered[col].apply(condition) | ~mask]
            elif isinstance(condition, tuple) and len(condition) == 2 and condition[1] == 'c':
                other_col = condition[0]
                if other_col not in filtered.columns:
                    print(f"Warning (subplot {idx}): Column reference '{other_col}' not found in DataFrame columns.")
                    continue
                filtered = filtered[mask & (filtered[col] == filtered[other_col]) | ~mask]
            elif isinstance(condition, tuple) and len(condition) == 3 and condition[0] == 'c':
                other_col = condition[1]
                factor = condition[2]
                if other_col not in filtered.columns:
                    print(f"Warning (subplot {idx}): Column reference '{other_col}' not found in DataFrame columns.")
                    continue
                filtered = filtered[mask & (filtered[col] == factor*filtered[other_col]) | ~mask]
            else:
                filtered = filtered[mask & (filtered[col] == condition) | ~mask]
                if not context:  # Only add to textbox if no context (global exact match)
                    textbox_params[col] = condition
        
        # Check if there is data after filtering
        if filtered.empty:
            print(f"Warning (subplot {idx}): No data matches the fixed parameters or n_fail_threshold.")
            ax.text(0.5, 0.5, "No data", ha='center', va='center')
            plotted_data_list.append({})
            legend_elements_list.append([])
            continue
        
        if 'lattice_style' in filtered.columns:
            filtered['n'] = filtered.apply(lambda row: 2*row['d']**2 - 1 if row['lattice_style'] == 'rotated' else 4*row['d']**2 - 4*row['d'] + 1, axis=1)
        
        # Compute x and y values based on x_column and y_column
        if callable(x_column):
            filtered['x'] = x_column(filtered)
        elif isinstance(x_column, str) and x_column in filtered.columns:
            filtered['x'] = filtered[x_column]
        else:
            raise ValueError(f"x_column (subplot {idx}) must be a callable or a valid column name, got {x_column}")
        
        if callable(y_column):
            filtered['y'] = y_column(filtered)
        elif isinstance(y_column, str) and y_column in filtered.columns:
            filtered['y'] = filtered[y_column]
        else:
            raise ValueError(f"y_column (subplot {idx}) must be a callable or a valid column name, got {y_column}")
        
        # Calculate error bars based on n_fails/n_shots (assuming Wilson interval for proportions)
        filtered['y_eb'] = error_bar(filtered['n_fails'] / filtered['n_shots'], filtered['n_shots'], kind='wilson')
        
        # Define plot properties
        cmap = cm.get_cmap(colormap)
        colors = [cmap(i) for i in np.linspace(0, 1, num_colors)]
        linestyles = ['--', '-', '-.', ':']  # For second parameter
        markers = ['o', 'x', 's', '^', 'D', 'v', '<', '>', 'p', '*']  # For third parameter
        
        # Define plot properties
        # colors = [f'C{i}' for i in range(10)]  # Standard Matplotlib color palette (C0 to C9)
        linestyles = ['--', '-', '-.', ':']  # For second parameter
        markers = ['o', 'x', 's', '^', 'D', 'v', '<', '>', 'p', '*']  # For third parameter or second if len=2
        
        # Create mappings for plot properties based on unique values
        first_param = vary_params[0] if vary_params else None
        if first_param and first_param in filtered.columns:
            unique_first = sorted(filtered[first_param].unique())
            color_map = {val: colors[i % len(colors)] for i, val in enumerate(unique_first)}
        else:
            color_map = {None: 'black'}  # Default if no first parameter
        
        second_param = vary_params[1] if len(vary_params) > 1 else None
        as_str_second = False
        if second_param and second_param in filtered.columns:
            try:
                unique_second = sorted(filtered[second_param].unique())
            except:
                unique_second = sorted(filtered[second_param].astype(str).unique())
                as_str_second = True
            print(unique_second)
            if len(vary_params) == 2:
                # Cycle through linestyles and markers evenly for second param when exactly 2 vary_params
                n_styles = len(unique_second)
                linestyle_map = {val: linestyles[i % len(linestyles)] for i, val in enumerate(unique_second)}
                marker_map = {val: markers[i % len(markers)] for i, val in enumerate(unique_second)}
                style_combinations = [(linestyle_map[val], marker_map[val]) for val in unique_second]
            else:
                linestyle_map = {val: linestyles[i % len(linestyles)] for i, val in enumerate(unique_second)}
        else:
            linestyle_map = {None: '-'}
            marker_map = {None: 'o'}  # Default if no second parameter

        third_param = vary_params[2] if len(vary_params) > 2 else None
        as_str_third = False
        if third_param and third_param in filtered.columns:
            try:
                unique_third = sorted(filtered[third_param].unique())
            except:
                unique_third = sorted(filtered[third_param].astype(str).unique())
                as_str_third = True
            marker_map = {val: markers[i % len(markers)] for i, val in enumerate(unique_third)}
        elif len(vary_params) != 2:
            marker_map = {None: 'o'}  # Default if not exactly 2 vary_params
        
        if custom_marker_map:
            marker_map = custom_marker_map
        
        # Identify non-fixed columns (excluding vary_params, fixed_cols, and computed columns)
        non_fixed_cols = [col for col in filtered.columns if col not in fixed_cols + vary_params + ['n_shots', 'n_fails', 'x', 'y', 'y_eb', 'file_path', y_column, x_column]]
        # if isinstance(x_column, str) and x_column in filtered.columns:
        #     non_fixed_cols.append(x_column)  # Add x_column to non-fixed cols to avoid ambiguity warning
        
        
        # Track plot properties and parameter values
        style_to_params = {}  # For style ambiguity
        all_groups = []  # For non-fixed parameter variation
        plotted_data = {}  # To store plotted data for this subplot
        legend_elements = []  # To store legend elements for this subplot
        
        # Plot each group with error bars and collect data
        for vary_values, group in filtered.groupby(vary_params):
            group = group.sort_values('x')  # Sort by computed x-column
            param_label = ", ".join([f"{param}={value}" for param, value in zip(vary_params, vary_values)])
            
            # Extract values for first, second, and third parameters (if any)
            first_val = group[first_param].iloc[0] if first_param and first_param in group.columns else None
            second_val = group[second_param].iloc[0] if second_param and second_param in group.columns else None
            third_val = group[third_param].iloc[0] if third_param and third_param in group.columns else None
            
            
            # Assign plot properties
            color = color_map.get(first_val, 'black')
            linestyle = linestyle_map.get(second_val, '-') if as_str_second == False else linestyle_map.get(str(second_val), '-')
            marker = marker_map.get(second_val if len(vary_params) == 2 else third_val, 'o') if as_str_third == False else marker_map.get(str(second_val) if len(vary_params) == 2 else str(third_val), 'o')
            
            if len(vary_params) == 1 and also_use_different_markers:
                marker = marker_map.get(first_val, 'o')

            # Get series-specific alpha if available, else use default
            series_alpha = series_styles.get(tuple(vary_values), {}).get('alpha', alpha)
            
            # Create a unique key for the style combination
            style_key = (color, linestyle, marker, series_alpha)
            
            # Record non-fixed parameter values for this group (first row as representative)
            non_fixed_values = {col: group[col].iloc[0] for col in non_fixed_cols}
            
            # Check for style ambiguity
            if style_key in style_to_params:
                style_to_params[style_key].append((param_label, non_fixed_values))
            else:
                style_to_params[style_key] = [(param_label, non_fixed_values)]
            
            # Collect all groups for non-fixed parameter check
            all_groups.append((param_label, non_fixed_values))
            
            # Store plotted data
            # Check if the 'basis' column has different values
            
            vary_key = tuple(vary_values)
            plotted_data[vary_key] = {
                'x': group['x'],
                'y': group['y'],
                'yerr': group['y_eb']
            }
            
            
            
            if verbose:
                print('** ',vary_key)
                p= group['x'].to_numpy()
                nf=group['n_fails'].to_numpy()
                ns=group['n_shots'].to_numpy()
                print(tabulate(np.array([p,nf,ns]).T, floatfmt=('.5f','.0f','.0f')))
            
            if filter_x_values_for_plot is not None:
                plot_group = group[group['x'].isin(filter_x_values_for_plot)]
            else:
                plot_group = group
            
            # Plot with error bars, applying alpha
            if fit_func is None: 
                ax.errorbar(plot_group['x'], plot_group['y'], yerr=plot_group['y_eb'], 
                            linestyle=linestyle, marker=marker, color=color, label=param_label, alpha=series_alpha, fillstyle=fillstyle)
            elif fit_func is not None and fit_bounds != (0,None):
                ax.errorbar(plot_group['x'][fit_bounds[0]:fit_bounds[1]], plot_group['y'][fit_bounds[0]:fit_bounds[1]], yerr=plot_group['y_eb'][fit_bounds[0]:fit_bounds[1]], 
                            linestyle='none', marker=marker, color=color, alpha=series_alpha, fillstyle=fillstyle)
                ax.errorbar(plot_group['x'][fit_bounds[1]-1:], plot_group['y'][fit_bounds[1]-1:], yerr=plot_group['y_eb'][fit_bounds[1]-1:], 
                            linestyle=linestyle, marker=marker, color=color, label=param_label, alpha=series_alpha, fillstyle=fillstyle)
            
            # Fit curve or plot original line
            if fit_func is not None:
                try:
                    # Prepare data for fitting
                    x_data = plot_group['x'].values[fit_bounds[0]:fit_bounds[1]]
                    y_data = plot_group['y'].values[fit_bounds[0]:fit_bounds[1]]
                    y_data_err = plot_group['y_eb'].values[fit_bounds[0]:fit_bounds[1]]
                    # Skip fitting if insufficient data points
                    if len(x_data) < 2:
                        print(f"Warning (subplot {idx}, curve '{param_label}'): Fit skipped - insufficient data points ({len(x_data)})")
                        continue
                    
                    
                    # Handle fixed parameter if specified
                    if fixed_fit_param and fixed_fit_param in vary_params:
                        # Get the index of the fixed parameter in vary_params
                        fixed_idx = vary_params.index(fixed_fit_param)
                        fixed_value = vary_values[fixed_idx]
                        
                        # Create a wrapped fit function with the fixed parameter
                        # Assume the fixed parameter is the second argument (after x)
                        def wrapped_fit_func(x, *params):
                            all_params = [x, fixed_value] + list(params)
                            return fit_func(*all_params)
                        
                        # Perform the fit with the wrapped function
                        popt, pcov, infodict,mesg,ier = curve_fit(wrapped_fit_func, x_data, y_data, sigma=y_data_err, p0=p0, full_output=True)
                        
                        # Print fitted parameters (excluding the fixed one)
                        param_names = fit_func.__code__.co_varnames[2:]  # Exclude 'x' and fixed param
                        print(f"Fit for subplot {idx}, curve '{param_label}' (fixed {fixed_fit_param}={fixed_value}):")
                        for name, value, valueerr in zip(param_names, popt, np.sqrt(np.diag(pcov))):
                            print(f"  {name} = {round(value,valueerr)}")
                        
                        # Plot the fitted curve
                        if extend_x_fit_to is not None:
                            x_max = extend_x_fit_to
                        else:
                            x_max = max(x_data)
                        x_fit = np.linspace(min(x_data), x_max, 1000)
                        y_fit = wrapped_fit_func(x_fit, *popt)
                    else:
                        # No fixed parameter, fit as usual
                        popt, pcov, infodict,mesg,ier = curve_fit(fit_func, x_data, y_data, sigma=y_data_err, p0=p0, full_output=True)
                        
                        # Print fitted parameters
                        param_names = fit_func.__code__.co_varnames[1:]  # Exclude 'x'
                        print(f"Fit for subplot {idx}, curve '{param_label}':")
                        for name, value, valueerr in zip(param_names, popt, np.sqrt(np.diag(pcov))):
                            print(f"  {name} = {round(value,valueerr)}")
                        # Plot the fitted curve
                        if extend_x_fit_to is not None:
                            x_max = extend_x_fit_to
                        else:
                            x_max = max(x_data)
                        x_fit = np.linspace(min(x_data), x_max, 1000)
                        y_fit = fit_func(x_fit, *popt)
                        
                    fit_values += [(popt, pcov, infodict,mesg,ier)]
                    # # Perform the fit with the provided initial guess
                    # if p0 is None:
                    #     p0 = [1.0] * (len(fit_func.__code__.co_varnames)-1)
                    # popt, pcov = curve_fit(fit_func, x_data, y_data, sigma=y_data_err, p0=p0, bounds=(0,10))
                    
                    # # Print fitted parameters
                    # param_names = fit_func.__code__.co_varnames[1:]  # Exclude 'x'
                    # print(f"Fit for subplot {idx}, curve '{param_label}':")
                    # for name, value in zip(param_names, popt):
                    #     print(f"  {name} = {value:.4f}")
                    
                    # # Plot the fitted curve with the same linestyle
                    # x_fit = np.linspace(group['x'].values[0], group['x'].values[-1], 100)
                    # n_max = (-1/popt[1] * np.log(1E-7/popt[0]))**(1/popt[2])
                    # x_fit = np.linspace(group['x'].values[0], n_max, 100)
                    # y_fit = fit_func(x_fit, *popt)
                    ax.plot(x_fit, y_fit, color=color, linestyle=linestyle, lw=2, label=f'{param_label} (fit)' if fit_label else None, alpha=series_alpha)
                    
                except Exception as e:
                    print(e)
                    print(f"Warning (subplot {idx}, curve '{param_label}'): Fit failed - {str(e)}")
            # else:
            #     # Plot the original line if no fit_func
            #     ax.plot(group['x'], group['y'], color=color, linestyle=linestyle, label=param_label)
        
        # Notify about style ambiguity
        for style_key, param_entries in style_to_params.items():
            if len(param_entries) > 1:
                print(f"Warning (subplot {idx}): Style ambiguity detected in plotted lines with style (color={style_key[0]}, linestyle={style_key[1]}, marker={style_key[2]}):")
                for label, _ in param_entries:
                    print(f"  - {label}")
        
        # Check for non-fixed parameter variations across all groups
        non_fixed_variations = {}
        for col in non_fixed_cols:
            values = [entry[1][col] for entry in all_groups]
            unique_values = set(values)
            if len(unique_values) > 1:  # Different values exist
                non_fixed_variations[col] = {entry[0]: entry[1][col] for entry in all_groups}
        
        if non_fixed_variations:
            print(f"Notification (subplot {idx}): Non-fixed parameters with differing values detected:")
            for param, values_dict in non_fixed_variations.items():
                print(f"  {param}:")
                for label, value in values_dict.items():
                    print(f"    {label}: {value}")
        
        # Manually create legend entries for unique properties
        if first_param and first_param in vary_params:
            for val in unique_first:
                legend_elements.append(Rectangle((0, 0), 1, 1, facecolor=color_map[val], 
                                                edgecolor='none', label=f'{first_param}={val}'))
        
        if second_param and second_param in vary_params:
            for val in unique_second:
                if len(vary_params) == 2:
                    # Show both linestyle and marker for second param
                    legend_elements.append(Line2D([0], [0], color='black', linestyle=linestyle_map[val], 
                                                  marker=marker_map[val], markersize=8, fillstyle=fillstyle, 
                                                  label=f'{second_param}={val}'))
                else:
                    legend_elements.append(Line2D([0], [0], color='black', linestyle=linestyle_map[val], 
                                                  lw=2, label=f'{second_param}={val}'))  # No marker
        
        if third_param and third_param in vary_params:
            for val in unique_third:
                legend_elements.append(Line2D([0], [0], color='black', linestyle='', 
                                              marker=marker_map[val], markersize=8, fillstyle=fillstyle,
                                              label=f'{third_param}={val}'))  # No line
        
        # Add textbox with fixed parameters (exact matches only) if requested
        if add_textbox:
            if textbox_params:
                # Create the text string
                textbox_text = "\n".join([f"{key}={value}" for key, value in textbox_params.items()])
                # Place the textbox in the upper left corner with padding
                ax.text(0.05, 0.95, textbox_text, transform=ax.transAxes, 
                        fontsize=10, verticalalignment='top', horizontalalignment='left',
                        bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.5'))
        
        # Add legend with 'best' placement, no bbox_to_anchor
        if legend_elements:
            ax.legend(handles=legend_elements, loc='best', frameon=True, ncols=kwargs.get('ncols_legend',1))
        
        # Set plot properties with dynamic labels from config, without $ encapsulation
        row = idx // ncols
        col = idx % ncols
        if not sharex or row == nrows - 1:
            ax.set_xlabel(xlabel)
        if not sharey or col == 0:
            ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True)
        
        # Store plotted data and legend elements for this subplot
        plotted_data_list.append(plotted_data)
        legend_elements_list.append(legend_elements)

    # return fig, axes_flat[:len(subplot_configs)], plotted_data_list, legend_elements_list
    if fit_func is not None:
        return fig, axes_flat, plotted_data_list, legend_elements_list, fit_values
    else:
        return fig, axes_flat, plotted_data_list, legend_elements_list