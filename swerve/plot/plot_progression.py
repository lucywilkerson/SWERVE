"""Plot measured-GIC processing stages without writing processed data caches.

Usage:
  python -m swerve.plot.plot_progression --config tva.yaml --sites "Bull Run" --event 2024-05-10
"""

import os

import numpy as np
import pandas as pd

from swerve import config, read_info_dict, resample, savefig, subset
from swerve.filter import _diff_spike_filt, _median_spike_filt
from swerve.read.orig_readers import _site_read_orig


def _processing_stages(original, start, stop, filter_kwargs, rate):
  """Return independent time/data snapshots in processing order."""
  if 'error' in original:
    raise ValueError(f"Cannot plot original data: {original['error']}")
  time = np.asarray(original['time'], dtype='datetime64[ns]')
  values = np.asarray(original['data'], dtype=float)
  if values.ndim == 2 and values.shape[1] == 1:
    values = values[:, 0]
  if time.ndim != 1 or values.ndim != 1 or time.size != values.size:
    raise ValueError("Expected one measured-GIC column and a matching time array.")
  if not time.size or np.isnat(time).any() or not np.isfinite(values).any():
    raise ValueError("Original data must contain valid timestamps and finite GIC values.")
  if np.datetime64(start, 'ns') > np.datetime64(stop, 'ns'):
    raise ValueError("Storm start must not be after storm stop.")

  stages = [('raw', 'Raw data', time.copy(), values.copy())]
  series = pd.Series(values.copy(), index=pd.to_datetime(time))
  spike_type = filter_kwargs['spike_filt_type']
  corrections = ''
  if spike_type == 'difference':
    series, corrections = _diff_spike_filt(series, filter_kwargs['spike_threshold'], corrections)
  elif spike_type == 'median':
    series, corrections = _median_spike_filt(
      series, filter_kwargs['spike_threshold'], corrections, win=filter_kwargs['median_window'],
    )
  elif spike_type is not None:
    raise ValueError(f"Unknown spike_filt_type: {spike_type}")
  spike_title = 'Spike filtering disabled' if spike_type is None else f"After {spike_type} spike filter"
  stages.append(('spikes', spike_title, time.copy(), series.to_numpy(copy=True)))

  if not np.isfinite(series.to_numpy()).any():
    raise ValueError("No finite GIC values remain after spike filter.")
  median = np.nanmedian(series.to_numpy())
  offset_title = 'After offset correction (not needed)'
  if abs(median) > filter_kwargs['baseline_buffer']:
    series = series - median
    offset_title = f"After offset correction ({median:.2f} A removed)"
  corrected = series.to_numpy(copy=True)
  stages.append(('offset', offset_title, time.copy(), corrected.copy()))

  crop_time, crop_data = subset(time, corrected, start, stop)
  if not len(crop_time):
    raise ValueError("No measured-GIC samples fall within the storm interval.")
  stages.append(('cropped', 'Cropped to storm time', crop_time.copy(), crop_data.copy()))

  if rate is None:
    final_time, final_data = crop_time.copy(), crop_data.copy()
    title = 'Resampling disabled (native timestamps)'
  else:
    if len(np.unique(time)) < 2:
      raise ValueError("Resampling requires at least two distinct timestamps.")
    # Match site_read: infer native cadence before cropping to the storm window.
    final_time, final_data = resample(time, corrected, start, stop, ave=rate)
    title = f"After resampling ({rate} averages)"
  stages.append(('resampled', title, final_time, final_data))
  return stages


def plot_progression(sid, event, logger=None, show_plots=False):
  """Save five separate figures for each measured-GIC source at a site/event."""
  from matplotlib import pyplot as plt
  from datetick import datetick
  from swerve import plt_config

  CONFIG = config()
  if logger is None:
    logger = CONFIG['logger'](**CONFIG['logger_kwargs'])
  if CONFIG['event'][event].get('event_type', 'event') == 'annual':
    raise ValueError("Progression plots require a storm event, not an annual partition.")
  start, stop = CONFIG['event'][event]['data_limits']
  info = read_info_dict(sid=sid, event=event, logger=logger)
  sources = info.get('GIC', {}).get('measured', {})
  requested_sources = CONFIG['info_kwargs']['data_source']
  if requested_sources is not None:
    if isinstance(requested_sources, str):
      requested_sources = [requested_sources]
    sources = {source: meta for source, meta in sources.items() if source in requested_sources}
  if not sources:
    logger.warning(f"No requested measured-GIC sources for '{sid}', {event}; no progression plots written.")
    return

  out_dir = os.path.join(
    CONFIG['dirs']['processed'], 'summary', 'progression', event,
  )
  plt_config()
  for source in sources:
    logger.info(f"Plotting measured-GIC progression for '{sid}/{source}', {event}")
    original = _site_read_orig(sid, 'GIC', 'measured', source, event, logger)
    if 'error' not in original and sid in CONFIG['single_phase_sids']:
      logger.info("  Multiplying GIC by 3 to account for a single-phase transformer.")
      original = {**original, 'data': np.asarray(original['data']) * 3}
    stages = _processing_stages(original, start, stop, CONFIG['filter_kwargs'], '60s')
    _, _, raw_time, raw_values = stages[0]
    x_limits = None
    for name, title, time, values in stages:
      fig, ax = plt.subplots()
      try:
        ax.plot(raw_time, raw_values, color='black', linewidth=1, label='GIC original')
        if x_limits is None:
          ax.autoscale_view()
          x_limits = ax.get_xlim()
        if name != 'raw':
          ax.plot(time, values, color='orange', linewidth=0.4, label='GIC Modified')
        legend = ax.legend(ncol=1, frameon=True, loc='upper right')
        for line in legend.get_lines():
          line.set_linewidth(1.5)
        ax.set_title(f"{sid} / {source} / {event}\n{title}", pad=12)
        ax.set_ylabel(f"({original['unit']})")
        ax.grid(True)
        #if name in ('raw', 'spikes', 'offset'):
          #ax.axvline(np.datetime64(start), color='gray', linestyle='--', linewidth=0.7)
          #ax.axvline(np.datetime64(stop), color='gray', linestyle='--', linewidth=0.7)
        ax.set_xlim(*x_limits)
        datetick('x')
        x_limits = ax.get_xlim()
        savefig(out_dir, f"{sid}_{name}_{source}", logger=logger, logger_indent=2)
        if show_plots:
          plt.show()
      finally:
        plt.close(fig)


def main():
  from swerve import cli, sids

  args = cli('plot_progression.py')
  if args['config'] is None:
    raise ValueError("Specify --config, for example --config tva.yaml.")
  if not args['sites'] or ',' in args['sites']:
    raise ValueError("Specify exactly one site with --sites, for example --sites \"Bull Run\".")
  if not args['event']:
    raise ValueError("Specify one event with --event, for example --event 2024-05-10.")
  CONFIG = config()
  event = args['event']
  if event not in CONFIG['event']:
    raise ValueError(f"Event '{event}' is not in this config. Available events: {', '.join(CONFIG['event'])}")
  logger = CONFIG['logger'](**CONFIG['logger_kwargs'])
  if not os.path.exists(CONFIG['files']['info']):
    import runpy
    runpy.run_path(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'info.py'), run_name='__main__')
  info_kwargs = {**CONFIG['info_kwargs'], 'data_type': ['GIC'], 'data_class': ['measured']}
  site = args['sites'].strip()
  pairs = sids(**info_kwargs, key=[site], add_event=True, logger=logger)
  selected = [(sid, partition) for sid, partition in pairs if sid == site and partition == event]
  if not selected:
    raise ValueError(f"No requested measured-GIC data for site '{site}' during event '{event}'.")
  plot_progression(site, event, logger=logger)


if __name__ == '__main__':
  main()