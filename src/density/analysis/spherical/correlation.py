import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from s2fft.utils.rotation import generate_rotate_dls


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
    if np.shape(zyz_angles) != (3,) or not np.isfinite(zyz_angles).all():raise ValueError("Expected three finite ZYZ angles in radians.")

    alpha, beta, gamma = map(float, zyz_angles)
    small_d = generate_rotate_dls(bandlimit, beta)
    orders = jnp.arange(1 - bandlimit, bandlimit)
    alpha_phase = jnp.exp(1j * orders * alpha)
    gamma_phase = jnp.exp(1j * orders * gamma)

    return jnp.einsum("lmk,lmk,m,k->", radial_matrices, small_d, alpha_phase, gamma_phase).real
