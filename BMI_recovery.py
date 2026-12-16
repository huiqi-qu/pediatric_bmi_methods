import numpy as np
import pandas as pd


def recover_bmi(df):
    r = df.loc[df.BMI_recovery_candidate & df.valid_weight].copy()
    assert r.record_id.is_unique
    h = df.loc[df.height_clean & df.valid_height].copy()
    h = h.groupby(['subject_id', 'visit_agedays'], as_index=False).agg(
        previous_height=('visit_height_cm', 'median'),
        previous_ref=('height_ref_median', 'median'))
    h = h.rename(columns={'visit_agedays': 'previous_age'})

    # Exclude same-day and future heights.
    r = pd.merge_asof(r.sort_values('visit_agedays'),
                      h.sort_values('previous_age'),
                      left_on='visit_agedays', right_on='previous_age',
                      by='subject_id', direction='backward',
                      allow_exact_matches=False)
    r['gap_days'] = r.visit_agedays - r.previous_age
    r['height_estimated'] = (r.previous_height + r.height_ref_median
                             - r.previous_ref)
    r['prediction_available'] = (np.isfinite(r.height_estimated) &
                                 (r.height_estimated > 0))
    r['BMI_estimated'] = np.nan
    idx = r.prediction_available
    r.loc[idx, 'BMI_estimated'] = (r.loc[idx, 'visit_weight_kg'] /
                                   (r.loc[idx, 'height_estimated']/100)**2)
    r['BMI_estimated_pct95'] = 100*r.BMI_estimated/r.BMI_ref_P95
    r['distance_pct95'] = (r.BMI_estimated_pct95 - 100).abs()
    for gap in [180, 365, 730]:
        r['eligible_' + str(gap)] = (r.prediction_available &
                                    (r.gap_days <= gap) &
                                    (r.distance_pct95 >= 5))
    return r
