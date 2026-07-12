import numpy as np
import pandas as pd

def compute_cholesky(cov_matrix):
    """
    Computes the Cholesky decomposition of a covariance matrix.
    L @ L.T = Covariance Matrix.
    """
    if isinstance(cov_matrix, pd.DataFrame):
        cov_matrix_vals = cov_matrix.values
    else:
        cov_matrix_vals = np.asarray(cov_matrix)
        
    try:
        L = np.linalg.cholesky(cov_matrix_vals)
        return L
    except np.linalg.LinAlgError as e:
        # Handle non-positive-definite covariance matrices (e.g. by adding small value to diagonal)
        print("Warning: Covariance matrix is not positive definite. Applying regularization...")
        reg_cov = cov_matrix_vals + np.eye(cov_matrix_vals.shape[0]) * 1e-8
        return np.linalg.cholesky(reg_cov)
