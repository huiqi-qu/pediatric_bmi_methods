import numpy as np
import pandas as pd


def trajectory_features(data):
    # Input: one accepted BMI value per individual and measurement day.
    rows = []
    for sid, g in data.groupby('subject_id'):
        g = g.sort_values('visit_agedays')
        x = g.visit_agedays.to_numpy(dtype=float)
        y = g.pct95.to_numpy(dtype=float)
        x5, y5 = x[-5:], y[-5:]
        slope = 0.0
        if len(x5) >= 3 and x5[-1]-x5[0] >= 90:
            age = (x5-x5[-1])/365.25
            slope = np.polyfit(age, y5, 1)[0]
        rows.append(dict(subject_id=sid, n_history=len(x), last_age=x[-1],
                         last_pct95=y[-1], slope=slope))
    return pd.DataFrame(rows)


def split_cohorts(r):
    assert r.subject_id.is_unique
    r = r.sort_values('subject_id').reset_index(drop=True).copy()
    rng = np.random.default_rng(2026)
    idx = rng.permutation(len(r))
    n1, n2 = int(0.4*len(r)), int(0.7*len(r))
    r['cohort'] = 'Evaluation'
    r.loc[idx[:n1], 'cohort'] = 'Development'
    r.loc[idx[n1:n2], 'cohort'] = 'Calibration'
    return r


def predict(data, lam):
    assert (data.gap_days > 0).all()
    last = data.last_pct95
    pred = last + lam*data.slope*data.gap_days/365.25
    return np.where(np.isfinite(pred) & (pred > 0), pred, last)


def select_lambda(dev):
    grid = [0, 0.1, 0.25, 0.5, 0.75, 1.0]
    errors = [np.mean(np.abs((predict(dev, lam)-dev.observed_pct95)*
                             dev.BMI_ref_P95/100)) for lam in grid]
    return grid[int(np.argmin(errors))]


def age_gap_groups(r):
    r = r.copy()
    r['age_group'] = pd.cut(r.age_years, bins=[2,5,8,11,14,17,20], right=False)
    r['gap_group'] = pd.cut(r.gap_days, bins=[0,30,90,180,365,730,np.inf])
    return r


def conformal_quantile(values, coverage):
    values = np.sort(np.asarray(values, dtype=float))
    n = len(values)
    rank = int(np.ceil((n+1)*coverage))
    if rank > n:
        return np.inf
    return values[rank-1]


def calibrate_intervals(cal, method, coverage):
    cal = age_gap_groups(cal)
    cal['score'] = (cal[method]-cal.observed_pct95).abs()
    grouped = {}
    for key, g in cal.groupby(['age_group', 'gap_group'], observed=True):
        if len(g) >= 100:
            grouped[key] = (conformal_quantile(g.score, coverage), len(g))
    pooled = conformal_quantile(cal.score, coverage)
    return grouped, pooled


def prediction_intervals(ev, method, grouped, pooled):
    ev = age_gap_groups(ev)
    keys = list(zip(ev.age_group, ev.gap_group))
    q = np.array([grouped.get(k, (pooled, 0))[0] for k in keys])
    ev['fallback'] = [k not in grouped for k in keys]
    ev['lower_pct95'] = np.maximum(0, ev[method]-q)
    ev['upper_pct95'] = ev[method]+q
    ev['lower_BMI'] = ev.lower_pct95*ev.BMI_ref_P95/100
    ev['upper_BMI'] = ev.upper_pct95*ev.BMI_ref_P95/100
    ev['classifiable'] = (ev.lower_pct95 >= 100) | (ev.upper_pct95 < 100)
    return ev
