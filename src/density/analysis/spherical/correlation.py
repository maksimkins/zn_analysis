import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray


def radial_correlation_matrices(
    reference: jax.Array,
    moving: jax.Array,
    squared_norms: NDArray[np.float64],
) -> jax.Array:
    """Compute radial correlation matrices (H[l, m, m_prime]).

    Both coefficient arrays must use the same Fourier–Bessel basis and have shape [L, 2*L-1, n_radial]. Angular orders are centered at L-1.
    Pass squared norms N[l, n] (from dirichlet_boundary_conditions)
    """
    if reference.ndim != 3 or reference.shape != moving.shape: raise ValueError("Expected matching coefficient arrays indexed by degree, order, and radial mode.")
    
    bandlimit, n_orders, n_radial = reference.shape
    
    if bandlimit < 1 or n_radial < 1 or n_orders != 2 * bandlimit - 1: raise ValueError("Expected coefficient shape [L, 2*L-1, n_radial] with positive bandlimits.")
    if squared_norms.shape != (bandlimit, n_radial): raise ValueError("Expected squared norms indexed by degree and radial mode.")
    if not np.isfinite(squared_norms).all() or np.any(squared_norms <= 0): raise ValueError("Squared norms must be finite and positive.")
    if not np.isfinite(reference).all() or not np.isfinite(moving).all(): raise ValueError("Coefficients must be finite.")

    return jnp.einsum("lmn,lkn,ln->lmk", jnp.conj(reference), moving, squared_norms)
