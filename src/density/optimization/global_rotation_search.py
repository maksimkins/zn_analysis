import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial.transform import Rotation
from ..analysis.spherical.wigner import reduced_wigner_matrices


def fft_global_rotational_search(
    radial_matrices: jax.Array,
    n_beta: int,
    n_alpha: int, 
    n_gamma: int 
) -> tuple[jax.Array, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Global rotational search based on fft.

    Returns scores indexed by z-y-z angle.
    Pass H from radial_correlation_matrices.
    we are not using `fourier_bessel_correlation` because it is not efficient 
    to recompute wigner's matrices eacch time .
    """
    if radial_matrices.ndim != 3 or radial_matrices.shape[0] == 0:raise ValueError("Expected nonempty radial correlation matrices.")

    bandlimit = radial_matrices.shape[0]
    l_max = bandlimit - 1
    n_orders = 2 * l_max + 1

    if radial_matrices.shape[1:] != (n_orders, n_orders) or not np.isfinite(radial_matrices).all(): raise ValueError("Expected finite radial matrices with shape (L, 2*L-1, 2*L-1).")

    for size, minimum in ((n_alpha, n_orders), (n_beta, 1), (n_gamma, n_orders)):
        if isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)) or size < minimum: raise ValueError("Expected integer grid sizes with n_alpha and n_gamma >= 2*l_max+1 and n_beta >= 1.")

    alpha = 2 * np.pi * np.arange(n_alpha) / n_alpha
    beta = np.pi * (np.arange(n_beta) + 0.5) / n_beta
    gamma = 2 * np.pi * np.arange(n_gamma) / n_gamma
    alpha_bins = jnp.arange(-l_max, l_max + 1) % n_alpha

    slices = []
    for angle in beta:
        small_d = reduced_wigner_matrices(bandlimit, float(angle))
        modes = jnp.einsum("lmk,lmk->mk", radial_matrices, small_d)
        modes = 0.5 * (modes + modes[::-1, ::-1].conj())
        spectrum = jnp.zeros((n_alpha, n_gamma // 2 + 1), dtype=modes.dtype)
        spectrum = spectrum.at[alpha_bins, : l_max + 1].set(modes[:, l_max:])
        slices.append(jnp.fft.irfft2(spectrum, s=(n_alpha, n_gamma), norm="forward"))

    return jnp.stack(slices, axis=1), (alpha, beta, gamma)

 
def select_rotation_peaks(
    scores: np.ndarray,
    axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    n_peaks: int = 10,
    separation_deg: float = 12.0,
    exclude_identity: bool = False,
) -> list[tuple[tuple[int, int, int], Rotation]]:
    """Select the strongest distinct FFT maxima in the scorer's ZYZ convention."""
    maxima = maximum_filter(scores, size=3, mode=("wrap", "nearest", "wrap"))
    indices = sorted(np.argwhere(scores == maxima), key=lambda idx: scores[tuple(idx)], reverse=True)
    selected = []
    separation = np.deg2rad(separation_deg)
    for idx in indices:
        angles = [axis[i] for axis, i in zip(axes, idx)]
        rotation = Rotation.from_euler("ZYZ", angles)
        if exclude_identity and rotation.magnitude() < separation:
            continue
        if any((previous.inv() * rotation).magnitude() < separation for _, previous in selected):
            continue
        selected.append((tuple(idx), rotation))
        if len(selected) == n_peaks:
            break
    return selected
