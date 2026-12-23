import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from .wigner import conjugate_wigner_matrices


def radial_correlation_matrices(
    reference: jax.Array,
    moving: jax.Array,
    squared_norms: NDArray[np.float64],
) -> jax.Array:
    """Compute radial correlation matrices (H[l, m, m_prime]).

    Both coefficient arrays must use the same FourierвЂ“Bessel basis and have shape [L, 2*L-1, n_radial]. Angular orders are centered at L-1.
    Pass squared norms N[l, n] (from dirichlet_boundary_conditions)
    """
    if reference.ndim != 3 or reference.shape != moving.shape: raise ValueError("Expected matching coefficient arrays indexed by degree, order, and radial mode.")
    
    bandlimit, n_orders, n_radial = reference.shape
    
    if bandlimit < 1 or n_radial < 1 or n_orders != 2 * bandlimit - 1: raise ValueError("Expected coefficient shape [L, 2*L-1, n_radial] with positive bandlimits.")
    if squared_norms.shape != (bandlimit, n_radial): raise ValueError("Expected squared norms indexed by degree and radial mode.")
    if not np.isfinite(squared_norms).all() or np.any(squared_norms <= 0): raise ValueError("Squared norms must be finite and positive.")
    if not np.isfinite(reference).all() or not np.isfinite(moving).all(): raise ValueError("Coefficients must be finite.")

    return jnp.einsum("lmn,lkn,ln->lmk", jnp.conj(reference), moving, squared_norms)


def fourier_bessel_correlation(
    radial_matrices: jax.Array,
    zyz_angles: tuple[float, float, float],
) -> jax.Array:
    """Compute correlation.

    Pass Hs (from radial_correlation_matrices).
    Pass ZYZ Euler angles (alpha, beta, gamma) in radians. 
    The angular orders are centered at L-1.
    """
    if radial_matrices.ndim != 3 or not radial_matrices.shape[0]:raise ValueError("Expected nonempty radial correlation matrices.")
    
    bandlimit = radial_matrices.shape[0]
    n_orders = 2 * bandlimit - 1
    
    if radial_matrices.shape[1:] != (n_orders, n_orders) or not np.isfinite(radial_matrices).all():raise ValueError("Expected finite radial correlation matrices with shape [L, 2*L-1, 2*L-1].")
    wigner = conjugate_wigner_matrices(bandlimit, zyz_angles)
    return rotational_correlation(radial_matrices, wigner)


def rotational_correlation(radial_matrices: jax.Array | NDArray, conjugate_wigner: jax.Array | NDArray) -> jax.Array | np.floating:
    """Contract H with the conjugated Wigner matrices for one rotation, Eq. (22)."""
    xp = np if isinstance(conjugate_wigner, np.ndarray) else jnp
    return xp.einsum("lmk,lmk->", radial_matrices, conjugate_wigner).real


def rotational_correlation_gradient(
    radial_matrices: NDArray, conjugate_wigner: NDArray, generators: NDArray,
) -> NDArray[np.float64]:
    """Differentiate the overlap along the three local rotation axes."""
    product = conjugate_wigner.swapaxes(1, 2) @ radial_matrices
    return np.einsum("ljk,iljk->i", product, generators).real
