# Longitudinal modeling and genetic architecture of pediatric BMI

## Software

- R 4.4.1; data.table 1.16.0
- Python 3.9.18; NumPy 1.26.4, pandas 1.5.3, SciPy 1.13.1, statsmodels 0.14.4

## Height_reliability.R

`calibrate_height(cal)` estimates residual scales by age and measurement interval. Required columns: `age_years`, `gap_days`, `height_error` (predicted minus observed height, cm). Use one target per individual and calibration individuals independent of evaluation individuals. Restrict intervals to 1–730 days and ages to 2–19 years.

`height_reliability(test, scales)` requires `age_years`, `gap_days`, `visit_height_cm` and `height_predicted`. It returns posterior error probabilities and flags at the initial threshold of 0.68. All evaluation strata must have calibration scales. Predictions must use only preceding measurements.

## BMI_recovery.py

`recover_bmi(df)` requires `subject_id`, `record_id`, `visit_agedays`, `visit_height_cm`, `visit_weight_kg`, `height_ref_median`, `BMI_ref_P95` and Boolean columns `BMI_recovery_candidate`, `valid_weight`, `height_clean`, `valid_height`. Candidates have excluded height and accepted weight. Supply finite positive age- and sex-specific CDC reference values and positive valid weights. Height is in cm, weight in kg.

The function estimates height and BMI and returns eligibility flags for the 180-, 365- and 730-day rules. For temporal evaluation, historical acceptance flags must be obtained without using future measurements. The rules concern binary obesity classification, not agreement across all BMI categories.

## BMI_prediction.py

`trajectory_features(data)` takes `subject_id`, `visit_agedays` and `pct95` (100 × BMI / reference 95th percentile BMI). Use the median of accepted measurements on each date and retain only dates preceding the target. For an augmented history, add eligible recovered BMI dates only where accepted BMI is unavailable; use the 180-day rule.

Merge the returned features with one target per individual. Set `gap_days` to target age in days minus `last_age`. Supply `age_years`, `BMI_ref_P95` and `observed_pct95` for evaluation. Use finite positive BMI and reference values.

```python
from BMI_prediction import (split_cohorts, select_lambda, predict,
                            calibrate_intervals, prediction_intervals)

# targets: prepared target records with historical trajectory features
r = split_cohorts(targets)
lam = select_lambda(r.loc[r.cohort == 'Development'])
r['Tracking'] = predict(r, 0)
r['Regularized_trend'] = predict(r, lam)
cal = r.loc[r.cohort == 'Calibration']
ev = r.loc[r.cohort == 'Evaluation']
grouped, pooled = calibrate_intervals(cal, 'Tracking', 0.95)
intervals = prediction_intervals(ev, 'Tracking', grouped, pooled)
```

Use 0.90 or 0.95 for nominal interval coverage. Pooled calibration is used for strata with fewer than 100 observations; this does not establish coverage within each sparse stratum. Classification is deferred when the interval crosses 100%BMIp95. For sequential updating, apply the same prediction function to successive prefixes of the five most recent historical measurement dates.

## PRS_development.py

Run separately by genetic ancestry. `scale_genetics(gen)` takes one row per individual with `subject_id`, raw `BMI_PRS` and `PC1`–`PC10`. Supply complete finite covariates, nonconstant PCs and PRS. Encode sex as `SEX` (female=0, male=1). For pathway analysis, supply the names of the raw pathway and complementary PRS columns to `scale_genetics`; retain the original ancestry-specific SDs for contrasts.

Use PGS005198 weights for the overall PRS. Pathway scores use the same weights for SNPs within the selected genes and 10 kb flanks (GENCODE v49, GRCh38). The raw complementary score is the overall score minus the pathway score. Both components are centered and divided by the overall PRS SD before relatedness filtering. Scores must use the same scoring universe and dosage conventions.

For pathway analyses, apply the relatedness filter excluding pairs with KING kinship >=0.354 and supply `Family_ID` defined by connected components at kinship >=0.0884. For overall PRS analyses, the primary model clusters by individual.

Merge scaled genetics with accepted observed BMI records, using the mean %BMIp95 per individual-day. `fit_development(dat, pathway=False)` takes `subject_id`, `visit_agedays`, `BMI_pct95`, `SEX`, `PC1`–`PC10`, and `BMI_PRS_Z`; for pathway analysis use `pathway=True`, `Pathway_scaled`, `Complement_scaled` and `Family_ID`. It returns genetic interaction coefficients and their covariance matrix in spline basis order (pathway then complement for the two-component model).

```python
import numpy as np
from PRS_development import (fit_development, joint_test, contrast,
                             developmental_contrasts)

b, V = fit_development(dat)
wald = joint_test(b, V, np.eye(5))
rates = {stage: contrast(c, b, V) for stage, c in
         developmental_contrasts()['stages'].items()}
```

`developmental_contrasts()` returns age contrasts relative to age 3, stage rates, pairwise stage comparisons and childhood/adolescent contrasts. `pathway_contrasts()` constructs common-scale, difference and component-specific SD contrasts. `pathway_joint_tests()` tests the pathway, complement and their difference. Apply multiple-testing correction within the relevant analysis family as specified in the manuscript.

## Acknowledgment

The study builds on earlier pediatric anthropometric modeling by Steven H. Gilhool, including Bayesian height reliability assessment and BMI reference calculations (https://github.com/stgilhool/calculate_bmi_percentile). The initial posterior threshold was informed by that earlier work. The present scripts use a residual-based mixture model with age- and interval-specific variance calibration. They do not include the earlier four-parameter growth model, MCMC implementation, Gaussian process models or BMI percentile and z-score calculator.
