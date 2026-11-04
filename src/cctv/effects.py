"""C2 peak hours with bootstrap CIs, C3 rain effect with a fixed-effects regression (called from cctv.analysis).

Peak hours: the hourly profile of the relative index is averaged over cameras. Its uncertainty comes from a
cluster bootstrap over *cameras* (cameras are the independent units; hours of one camera are correlated).
For the morning (06-11) and evening (14-20) windows the peak hour is reported with the share of bootstrap
replicates that pick the same hour, and the weekday - weekend gap per hour with its CI (cameras with both).

Rain: OLS  y ~ raining + camera + hour of day + date  (fixed effects), standard errors clustered by camera.
The camera / hour / date effects remove "where", "what time" and "which day", so the coefficient compares a rainy hour
with dry hours of the same camera at the same time of day. Also by rain intensity (light / moderate / heavy).
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from cctv import config

B = 1000
SEED = 42
AM, PM = range(6, 12), range(14, 21)
OUTCOMES = {'rel_index': 'traffic index', 'mean_total': 'vehicles in view', 'share_motorcycle': 'motorcycle share', 'share_heavy': 'bus/truck share'}
INTENSITY = [(-np.inf, 0.5, 'dry'), (0.5, 2, 'light (0.5-2 mm)'), (2, 5, 'moderate (2-5 mm)'), (5, np.inf, 'heavy (>5 mm)')]


def _boot(mat, rng):
    """mat: cameras x hours (NaN allowed) -> bootstrap replicates of the across-camera mean, B x hours"""
    idx = rng.integers(0, len(mat), size=(B, len(mat)))
    return np.stack([np.nanmean(mat[i], axis=0) for i in idx])


def peak_hours(h, col='rel_index'):
    rng = np.random.default_rng(SEED)
    h = h.assign(day_type=np.where(h.is_weekend, 'weekend', 'weekday'))
    rows, peaks, mats = [], [], {}
    for dt, g in h.groupby('day_type'):
        mat = g.groupby(['camera_id', 'hour'])[col].mean().unstack().reindex(columns=range(6, 21))
        mats[dt] = mat
        reps = _boot(mat.values, rng)
        mean = np.nanmean(mat.values, axis=0)
        lo, hi = np.nanpercentile(reps, [2.5, 97.5], axis=0)
        for k, hr in enumerate(mat.columns):
            rows.append((dt, hr, mean[k], lo[k], hi[k], int(mat[hr].notna().sum())))
        for name, win in [('morning', AM), ('evening', PM)]:
            cols = [list(mat.columns).index(x) for x in win]
            best = win[int(np.nanargmax(mean[cols]))]
            boot_best = np.array(list(win))[np.nanargmax(reps[:, cols], axis=1)]
            peaks.append({'day_type': dt, 'window': name, 'peak_hour': best, 'index_at_peak': round(float(mean[cols].max()), 3),
                          'bootstrap_share_same_hour': round(float((boot_best == best).mean()), 3),
                          'peak_hour_90pct_range': f'{int(np.percentile(boot_best, 5))}-{int(np.percentile(boot_best, 95))}'})
    prof = pd.DataFrame(rows, columns=['day_type', 'hour', 'rel_index', 'ci_low', 'ci_high', 'cameras'])
    # weekday - weekend gap, paired by camera
    both = mats['weekday'].index.intersection(mats['weekend'].index) if len(mats) == 2 else []
    gap = []
    if len(both):
        d = (mats['weekday'].loc[both] - mats['weekend'].loc[both]).values
        reps = _boot(d, rng)
        lo, hi = np.nanpercentile(reps, [2.5, 97.5], axis=0)
        gap = pd.DataFrame({'hour': range(6, 21), 'weekday_minus_weekend': np.nanmean(d, axis=0), 'ci_low': lo, 'ci_high': hi})
        gap['significant'] = (gap.ci_low > 0) | (gap.ci_high < 0)
    return prof.round(3), pd.DataFrame(peaks), (gap.round(3) if len(both) else pd.DataFrame())


def rain_effect(h):
    d = h.dropna(subset=['precipitation']).copy()
    d['raining'] = (d.precipitation >= 0.5).astype(int)
    d['intensity'] = pd.cut(d.precipitation, [b[0] for b in INTENSITY] + [np.inf], labels=[b[2] for b in INTENSITY], right=False)
    d['date'] = d.date.astype(str)
    rows = []
    for y, label in OUTCOMES.items():
        g = d.dropna(subset=[y])
        if g.raining.sum() < 5 or g.camera_id.nunique() < 5:
            continue
        fit = lambda f: smf.ols(f, data=g).fit(cov_type='cluster', cov_kwds={'groups': g.camera_id.astype('category').cat.codes})
        m = fit(f'{y} ~ raining + C(camera_id) + C(hour) + C(date)')
        base = g.loc[g.raining == 0, y].mean()
        ci = m.conf_int().loc['raining']
        rows.append({'outcome': label, 'variable': y, 'rain': 'any rain (>= 0.5 mm)', 'effect': m.params['raining'], 'ci_low': ci[0], 'ci_high': ci[1],
                     'p_value': m.pvalues['raining'], 'relative_to_dry': m.params['raining'] / base if base else np.nan,
                     'n_camera_hours': int(m.nobs), 'n_rainy': int(g.raining.sum())})
        mi = fit(f'{y} ~ C(intensity, Treatment("dry")) + C(camera_id) + C(hour) + C(date)')
        for name in [b[2] for b in INTENSITY[1:]]:
            key = f'C(intensity, Treatment("dry"))[T.{name}]'
            if key in mi.params:
                ci = mi.conf_int().loc[key]
                rows.append({'outcome': label, 'variable': y, 'rain': name, 'effect': mi.params[key], 'ci_low': ci[0], 'ci_high': ci[1],
                             'p_value': mi.pvalues[key], 'relative_to_dry': mi.params[key] / base if base else np.nan,
                             'n_camera_hours': int(mi.nobs), 'n_rainy': int((g.intensity == name).sum())})
    return pd.DataFrame(rows).round(4)


def figures(prof, gap, rain):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = config.REPORTS / 'figures'
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb'})
    colors = {'weekday': '#2a78d6', 'weekend': '#eb6834'}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={'width_ratios': [1.4, 1]})
    fig.suptitle('Peak hours: mean over cameras with 95% bootstrap CI (resampling cameras)', x=0.01, ha='left', fontsize=15, weight='bold')
    for dt, g in prof.groupby('day_type'):
        a1.fill_between(g.hour, g.ci_low, g.ci_high, color=colors[dt], alpha=0.18, lw=0)
        a1.plot(g.hour, g.rel_index, color=colors[dt], lw=2, marker='o', ms=4, label=dt)
    a1.set_xlabel('hour of day'); a1.set_ylabel('traffic index'); a1.set_xticks(range(6, 21)); a1.legend(frameon=False)
    if len(gap):
        a2.axhline(0, color='#8a8984', lw=0.8)
        a2.bar(gap.hour, gap.weekday_minus_weekend, color=np.where(gap.significant, '#2a78d6', '#c9c8c2'), width=0.7)
        a2.errorbar(gap.hour, gap.weekday_minus_weekend, yerr=[gap.weekday_minus_weekend - gap.ci_low, gap.ci_high - gap.weekday_minus_weekend],
                    fmt='none', ecolor='#52514e', lw=1, capsize=2)
        a2.set_title('weekday − weekend (same cameras); blue = CI excludes 0', fontsize=10.5, loc='left'); a2.set_xticks(range(6, 21))
    fig.savefig(out / '15_peak_hours.png', dpi=200, bbox_inches='tight'); plt.close(fig)

    if len(rain):
        r = rain[rain.rain == 'any rain (>= 0.5 mm)'].iloc[::-1]
        fig, ax = plt.subplots(figsize=(10, 3.6))
        ax.set_title('Rain effect: change vs dry hours (same camera, hour, date), 95% CI clustered by camera', loc='left', fontsize=13, weight='bold')
        rel = r.relative_to_dry * 100
        lo, hi = r.ci_low / (r.effect / r.relative_to_dry) * 100, r.ci_high / (r.effect / r.relative_to_dry) * 100
        y = np.arange(len(r))
        ax.axvline(0, color='#8a8984', lw=0.8)
        ax.errorbar(rel, y, xerr=[rel - lo, hi - rel], fmt='o', color='#2a78d6', ecolor='#2a78d6', ms=8, capsize=3, lw=1.5)
        for yi, v, p in zip(y, rel, r.p_value):
            ax.text(v, yi + 0.22, f'{v:+.1f}%  (p={p:.3f})', ha='center', fontsize=9.5, color='#0b0b0b')
        ax.set_yticks(y, r.outcome); ax.set_xlabel('% change relative to the dry-hour mean'); ax.set_ylim(-0.6, len(r) - 0.3)
        fig.savefig(out / '16_rain_effect.png', dpi=200, bbox_inches='tight'); plt.close(fig)


def run(h, con):
    """compute, save (Parquet + DuckDB tables), draw; return markdown lines for reports/analysis.md"""
    prof, peaks, gap = peak_hours(h)
    rain = rain_effect(h)
    tables = {'peak_profile': prof, 'peak_hours': peaks, 'weekday_gap': gap, 'rain_effect': rain}
    for name, df in tables.items():
        df.to_parquet(config.GOLD / f'{name}.parquet', index=False)
        if len(df):
            con.register('_df', df); con.execute(f'CREATE OR REPLACE TABLE {name} AS SELECT * FROM _df'); con.unregister('_df')
    figures(prof, gap, rain)
    lines = ['', '## C2 Peak hours (bootstrap over cameras, B = 1000)', '', peaks.to_markdown(index=False), '']
    if len(gap):
        sig = gap[gap.significant]
        lines += [f'* weekday − weekend gap: CI excludes 0 at hours {sig.hour.tolist() or "none"}; '
                  f'largest gap {gap.weekday_minus_weekend.max():+.3f} at {int(gap.loc[gap.weekday_minus_weekend.idxmax(), "hour"])}:00', '']
    lines += ['![peaks](figures/15_peak_hours.png)', '']
    lines += ['## C3 Rain effect (OLS with camera + hour + date fixed effects, SE clustered by camera)', '',
              rain.to_markdown(index=False) if len(rain) else '(not enough rainy camera-hours)', '', '![rain](figures/16_rain_effect.png)']
    return lines
