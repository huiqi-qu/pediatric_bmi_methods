import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, norm

PCs = [f'PC{i}' for i in range(1, 11)]
KNOTS = [5, 8, 12, 16]
STAGES = ['2-4', '5-7', '8-11', '12-15', '16-19']
AGE_TERMS = ['age_linear'] + [f'age_after_{k}' for k in KNOTS]


def age_basis(age):
    age = np.asarray(age, dtype=float)
    return np.column_stack([age-3.0] + [np.maximum(age-k, 0) for k in KNOTS])


def scale_genetics(gen, pathway=None, complement=None):
    # Standardize within the original ancestry population, before filtering.
    gen = gen.copy()
    assert gen.subject_id.is_unique
    overall_sd = gen.BMI_PRS.std(ddof=1)
    assert overall_sd > 0
    gen['BMI_PRS_Z'] = (gen.BMI_PRS-gen.BMI_PRS.mean())/overall_sd
    for pc in PCs:
        gen[pc] = (gen[pc]-gen[pc].mean())/gen[pc].std(ddof=1)
    if pathway is not None:
        assert complement is not None
        assert np.allclose(gen[pathway]+gen[complement], gen.BMI_PRS,
                           atol=1.1e-5, rtol=0)
        gen['Pathway_scaled'] = (gen[pathway]-gen[pathway].mean())/overall_sd
        gen['Complement_scaled'] = (gen[complement]-gen[complement].mean())/overall_sd
    return gen


def fit_development(dat, pathway=False):
    # One accepted BMI value per individual-day, with time-invariant covariates.
    dat = dat.copy()
    assert not dat.duplicated(['subject_id', 'visit_agedays']).any()
    dat['age'] = dat.visit_agedays/365.25
    dat = dat.loc[(dat.age >= 2) & (dat.age < 20) &
                  np.isfinite(dat.BMI_pct95) & (dat.BMI_pct95 > 0)].copy()
    history = dat.groupby('subject_id').visit_agedays.agg(['size','min','max'])
    eligible = history.index[(history['size'] >= 3) &
                             (history['max']-history['min'] >= 365.25)]
    dat = dat.loc[dat.subject_id.isin(eligible)].reset_index(drop=True)
    groups = dat.subject_id
    basis = pd.DataFrame(age_basis(dat.age), columns=AGE_TERMS)
    basis = (basis-basis.groupby(groups, sort=False).transform('mean')).to_numpy()
    y = dat.BMI_pct95.astype(float)
    y = y-y.groupby(groups, sort=False).transform('mean')
    genetic = ['Pathway_scaled','Complement_scaled'] if pathway else ['BMI_PRS_Z']
    blocks = [basis]
    names = AGE_TERMS.copy()
    for variable in genetic+['SEX']+PCs:
        assert dat.groupby('subject_id')[variable].nunique().eq(1).all()
        blocks.append(dat[variable].to_numpy(dtype=float)[:, None]*basis)
        names.extend([f'{variable}_x_{term}' for term in AGE_TERMS])
    X = pd.DataFrame(np.column_stack(blocks), columns=names)
    cluster = dat.Family_ID if pathway else groups
    assert cluster.notna().all()
    fit = sm.OLS(y, X).fit(cov_type='cluster',
                           cov_kwds={'groups': cluster, 'use_correction': True})
    assert fit.model.rank == X.shape[1]
    terms = [f'{v}_x_{term}' for v in genetic for term in AGE_TERMS]
    return fit.params.loc[terms].to_numpy(), fit.cov_params().loc[terms,terms].to_numpy()


def joint_test(b, V, R):
    estimate = R @ b
    covariance = R @ V @ R.T
    rank = np.linalg.matrix_rank(covariance)
    assert rank == R.shape[0]
    statistic = float(estimate @ np.linalg.solve(covariance, estimate))
    return dict(Chi_square=statistic, DF=rank, P=chi2.sf(statistic, rank))


def contrast(c, b, V):
    beta = float(c @ b)
    variance = float(c @ V @ c)
    if variance < -1e-12:
        raise ValueError('Negative contrast variance')
    se = np.sqrt(max(variance, 0.0))
    return dict(Beta=beta, SE=se, CI_lower=beta-1.96*se,
                CI_upper=beta+1.96*se, P=2*norm.sf(abs(beta/se)) if se>0 else np.nan)


def developmental_contrasts():
    C = np.tril(np.ones((5, 5)))
    ages = [3, 6, 9.5, 13.5, 17.5]
    childhood = (3*C[0]+3*C[1])/6
    adolescence = (4*C[3]+4*C[4])/8
    return dict(ages=dict(zip(ages, age_basis(ages))),
                stages=dict(zip(STAGES, C)),
                stage_comparisons={(STAGES[i], STAGES[j]): C[j]-C[i]
                                   for i in range(5) for j in range(i+1,5)},
                periods={'Childhood_2_to_8': childhood,
                         'Adolescence_12_to_20': adolescence,
                         'Childhood_minus_adolescence': childhood-adolescence})


def pathway_contrasts(c, pathway_sd, complement_sd, overall_sd):
    zeros = np.zeros(5)
    p = np.concatenate([c, zeros])
    q = np.concatenate([zeros, c])
    return {'Pathway_common': p, 'Complement_common': q,
            'Difference_common': p-q, 'Pathway_per_SD': p*pathway_sd/overall_sd,
            'Complement_per_SD': q*complement_sd/overall_sd}


def pathway_joint_tests(b, V):
    I, Z = np.eye(5), np.zeros((5, 5))
    return {name: joint_test(b, V, R) for name, R in {
        'Pathway_by_age': np.column_stack([I,Z]),
        'Complement_by_age': np.column_stack([Z,I]),
        'Pathway_complement_difference': np.column_stack([I,-I])}.items()}
