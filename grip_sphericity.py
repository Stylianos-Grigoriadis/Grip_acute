"""Sphericity for repeated sets in the mixed ANOVA."""
import numpy as np
from scipy import stats
from scipy.linalg import helmert


def mauchly(complete, groups):
    residuals = complete - complete.groupby(groups).transform("mean")
    residual_df = len(complete) - groups.nunique()
    contrasts = residuals.to_numpy() @ helmert(complete.shape[1]).T
    eigenvalues = np.linalg.eigvalsh(contrasts.T @ contrasts / residual_df)
    k = len(eigenvalues)
    log_w = np.log(eigenvalues).sum() - k * np.log(eigenvalues.mean())
    epsilon = eigenvalues.sum()**2 / (k * np.sum(eigenvalues**2))
    rho = 1 - (2*k*k + k + 2) / (6*k*residual_df)
    chi2 = -residual_df * rho * log_w
    df = k*(k+1)//2 - 1
    # Second-order approximation for Mauchly's test.
    weight = ((k+2)*(k-1)*(k-2)*(2*k**3 + 6*k**2 + 3*k + 2)
              / (288*(residual_df*k*rho)**2))
    tail = stats.chi2.sf(chi2, df)
    p = tail + weight * (stats.chi2.sf(chi2, df+4) - tail)
    return len(complete), np.exp(log_w), chi2, df, p, epsilon
