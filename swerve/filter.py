import numpy as np
import pandas as pd

# This function will input the raw GIC data and clean for spikes and baseline offset. It will then
# determine if there is an error with the timeseries. If there is, it will log the error and output it
# will be added to info.py and run before metrics are calculated

def filter(data, start, stop, logger=None):
    """low_signal_threshold, baseline_buffer, spike_threshold, and std_limit in [A]
       max_cadence, max_gap, and max_constant in [s]
       Returns a list of detected error messages (empty list if none)."""
    from swerve import cadence, config, parse_datetime
    from datetime import timedelta
    CONFIG = config()
    if 'filter_kwargs' in CONFIG:
        gic_filter_kwargs = CONFIG['filter_kwargs']
    else: # Set defaults
        gic_filter_kwargs = {'spike_filt_type': 'median', # 'difference' or 'median' or null
                        'low_signal_threshold': 4, # [A]
                        'baseline_buffer': 1, # [A]
                        'spike_threshold': 40, # [A]
                        'median_window': 20, # [number of points]
                        'noise_threshold': 3, # [unitless]
                        'max_cadence': 60, # [s]
                        'max_gap': 600, # [s]
                        'max_const': 300 # [s]
        }

    errors = []
    corrections = ''

    data_meas = data['data']
    time_meas = data['time']
    data_df = pd.DataFrame({'data': np.array(data_meas).ravel()}, index=pd.to_datetime(time_meas))
    
    # Correcting large, unphysical spikes (> spike_threshold [A])
    spike_threshold = gic_filter_kwargs['spike_threshold']
    spike_filt_type = gic_filter_kwargs['spike_filt_type']
    if spike_filt_type == None:
        pass
    elif spike_filt_type == 'difference':
        data_df['data'], corrections = _diff_spike_filt(data_df['data'], spike_threshold, corrections)
    elif spike_filt_type == 'median':
        median_window = gic_filter_kwargs['median_window']
        data_df['data'], corrections = _median_spike_filt(data_df['data'], spike_threshold, corrections, win=median_window)
    else:
        raise ValueError(f"Unknown spike_filt_type: {spike_filt_type}")

    # Correcting baseline offset [A]
    median_val = np.nanmedian(data_df['data'].to_numpy())
    baseline_buffer = gic_filter_kwargs['baseline_buffer']
    if median_val > baseline_buffer or median_val < -baseline_buffer:
        data_df['data'] = data_df['data'] - median_val
        corrections += f"Baseline offset of {median_val:.2f} A corrected. "

    data_series = data_df['data']

    # Removing any sites with all negative or all positive values
    if np.all(data_series >= 0):
        errors.append("All GIC values are positive")
    if np.all(data_series <= 0):
        errors.append("All GIC values are negative")
    if np.all(data_series == 0):
        errors = []
        errors.append("All GIC values are zero")
    # Require more than three flat excursions within 0.1 A of the same bound.
    roundoff = np.finfo(float).eps * max(1.0, abs(median_val))
    values = data_series.to_numpy()
    for bound, message in (
        (data_series.min(), "Negative plot values cut off"),
        (data_series.max(), "Positive plot values cut off"),
    ):
        near_bound = np.isclose(values, bound, atol=0.1 + roundoff, rtol=0)
        edges = np.flatnonzero(np.diff(np.r_[False, near_bound, False]))
        excursion_count = 0
        for start_idx, end_idx in zip(edges[::2], edges[1::2]):
            if (end_idx - start_idx >= 3
                    and start_idx > 0 and end_idx < len(values)
                    and np.isfinite(values[start_idx - 1]) and np.isfinite(values[end_idx])):
                excursion_count += 1
                if excursion_count > 3:
                    errors.append(message)
                    break
    # Don't remove timeseries that have both positive and negative flags.
    if 'Negative plot values cut off' in errors and 'Positive plot values cut off' in errors:
        errors = [error for error in errors if 'cut off' not in error]


    # Removing sites with low signal (all values within +/- low_signal_threshold [A])
    low_signal_threshold = gic_filter_kwargs['low_signal_threshold']
    if np.all((-low_signal_threshold <= data_series) & (data_series <= low_signal_threshold)):
        errors.append(f"Low signal: all GIC values within +/- {low_signal_threshold} A")

    # Removing noisy sites before/after storm (std before/after > 1/noise_threshold * std during)
    storm_start = parse_datetime(start)
    start_time_diff = storm_start - data_df.index[0]
    storm_stop = parse_datetime(stop)
    stop_time_diff = data_df.index[-1] - storm_stop
    if start_time_diff < timedelta(hours=1) and stop_time_diff < timedelta(hours=1):
        logger.warning("Storm start time is less than 1 hr before the first data point and storm stop time is less than 1 hr before the last data point. Cannot check for pre-storm noise.")
    else:
        noise_threshold = gic_filter_kwargs['noise_threshold']
        outside_mask = (data_df.index < storm_start) | (data_df.index > storm_stop)
        during_mask = (data_df.index >= storm_start) & (data_df.index <= storm_stop)
        std_outside = float(np.nanstd(data_df['data'][outside_mask].to_numpy()))
        std_during = float(np.nanstd(data_df['data'][during_mask].to_numpy()))
        # if std_pre > 1/noise_threshold * std_post then flag as noisy before storm
        if std_during == 0.0:
            if std_outside > 0.0:
                errors.append("Excessive noise: nonzero std before/after while std during is zero")
        elif noise_threshold*std_outside > std_during:
                errors.append(f"Excessive noise: std before/after ({std_outside:.4f} A) > 1/{noise_threshold} * std during ({std_during:.4f} A)")
                # If excessive noise and cutoff already flagged, remove cutoff from error since it is likely caused by noise
                errors = [error for error in errors if 'cut off' not in error]

    # Removing any sites with dt >= max_cadence [s] or with gap in data >= max_gap [s]
    from swerve import subset
    crop_time_meas, crop_data_meas = subset(data_df.index, data_df['data'], start, stop)
    dt = cadence(crop_time_meas, logger=logger, logger_indent=2) # returns cadence in ns
    dt_array = (np.array(dt)).astype(np.float64)
    if dt_array.size:
        max_cadence = gic_filter_kwargs['max_cadence']
        max_gap = gic_filter_kwargs['max_gap']
        if (any(dt_array >= max_cadence*1e9) and len(dt_array) == 1):
            errors.append(f"Cadence is >= {max_cadence} seconds ({max(dt_array)/1e9} seconds)")
        if any(dt_array >= max_gap*1e9):
            errors.append(f"Data gap detected >= {max_gap/60} minutes ({max(dt_array)/1e9} seconds)")
        # checking for gaps of NaN values
        valid_times = crop_time_meas[~np.isnan(crop_data_meas)]
        if len(valid_times) > 1:
            time_gaps = np.diff(valid_times)
            gap_durations = time_gaps.astype('timedelta64[s]').astype(int)
            max_detected_gap = np.nanmax(gap_durations) if len(gap_durations) > 0 else 0
            if max_detected_gap >= max_gap:
                errors.append(f"Data gap detected >= {max_gap/60} minutes ({max_detected_gap} seconds) due to NaN values")

    # Remove sites with constant values for more than max_const [s]
    try:
        time_array = np.asarray(crop_time_meas, dtype='datetime64[s]').astype(np.int64)
    except (TypeError, ValueError):
        time_array = np.array([t.timestamp() for t in crop_time_meas])
    crop_data_array = np.array(crop_data_meas).ravel()
    crop_diffs = np.diff(crop_data_array)
    window_s = gic_filter_kwargs['max_const'] 
    # Find runs of constant values
    change_idx = np.where(crop_diffs != 0)[0] + 1
    if change_idx.size:
        run_starts = np.concatenate(([0], change_idx))
        run_ends = np.concatenate((change_idx, [len(crop_data_array)]))
    else:
        run_starts = np.array([0])
        run_ends = np.array([len(crop_data_array)])
    for start, end in zip(run_starts, run_ends):
        if end - start > 1:
            elapsed_s = time_array[end - 1] - time_array[start]
            if elapsed_s >= window_s:
                error_time = pd.to_datetime(crop_time_meas[start]).round('s')
                errors.append(f"Data is constant for at least {int(window_s/60)} minutes starting at time {error_time}")
                break
    if errors==[]:
        errors = None

    # Return data in same simple form as the input: dict with 'data' and 'time'
    out_data = {
        'data': np.array(data_df['data']).ravel(),
        'time': list(data_df.index)
    }

    return out_data, errors, corrections

def _expand_mask(mask, pre=2, post=8):
    # expands mask to include values before/after detected spike
    mask = mask.squeeze() if hasattr(mask, 'squeeze') else mask
    broad_mask = np.zeros(len(mask), dtype=bool)
    for i, value in enumerate(mask):
        if value:
            if i < pre:
                broad_mask[:i+post] = True
            elif i > len(mask) - post - 1:
                broad_mask[i-pre:] = True
            else:
                broad_mask[i-pre:i+post] = True
    return broad_mask

def _diff_spike_filt(data, spike_threshold, corrections, diff_window=5, std_window=20):
    series = data.squeeze()
    ddat = series.diff() #d/dt proxy
    dddat = ddat.diff().shift(-1) #d^2/dt^2 proxy, shifted to align with the middle point of the 3-point stencil
    d = abs(ddat).rolling(diff_window, center=True).sum() #magnitude of d/dt over a window
    dd = abs(dddat).rolling(diff_window, center=True).sum() #magnitude of d^2/dt^2 over a window
    d_std = abs(series).rolling(std_window, center=True).std() #local variability, helps distinguish spikes from real variation
    spike_mask = (d > spike_threshold) & (dd >= spike_threshold*2) & (d_std <= spike_threshold)
    if spike_mask.any():
        mask = _expand_mask(spike_mask)
        data[mask] = np.nan
        corrections += f"Removed {spike_mask.sum()} spikes. "
    return data, corrections

def _median_spike_filt(data, spike_threshold, corrections, win=20):
    if not isinstance(data, pd.Series):
        data = np.asarray(data).reshape(-1)
    n = len(data)
    if n < 2:
        return data, corrections
    # moving window median filter: use window size (win)
    use_iloc = hasattr(data, 'iloc')
    if win % 2 == 0:
        win -= 1
    half = win // 2
    deviations = np.empty(n, dtype=np.float64)
    for i in range(n):
        start = max(0, i - half)
        end = min(n, i + half + 1)
        window = data.iloc[start:end] if use_iloc else data[start:end]
        median = np.median(window)
        value = data.iloc[i] if use_iloc else data[i]
        deviations[i] = abs(value - median)

    if any(deviations > spike_threshold):
        spike_mask = deviations > spike_threshold
        mask = _expand_mask(spike_mask)
        if use_iloc:
            data.iloc[mask] = np.nan
        else:
            data[mask] = np.nan
        corrections += f"Removed {spike_mask.sum()} spikes. "
    return data, corrections