import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.special import spherical_jn
from s2fft.precompute_transforms import construct, spherical


def dirichlet_boundary_conditions(radius: float, l_max: int, n_radial: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Returns wavenumbers and squared norms indexed by degree and radial mode

    Radius is in angstroms. 
    Wavenumbers are in inverse angstroms.
    Squared norms are in cubic angstroms. 
    Column zero is the first positive mode.
    """
    if not np.isfinite(radius) or radius <= 0: raise ValueError("radius must be finite and positive.")
    if isinstance(l_max, (bool, np.bool_)) or not isinstance(l_max, (int, np.integer)) or l_max < 0: raise ValueError("l_max must be a nonnegative integer.")
    if isinstance(n_radial, (bool, np.bool_)) or not isinstance(n_radial, (int, np.integer)) or n_radial < 1: raise ValueError("n_radial must be a positive integer.")

    l_max, n_radial = int(l_max), int(n_radial)
    roots = np.empty((l_max + 1, n_radial), dtype=np.float64)
    degree_roots = np.pi * np.arange(1, n_radial + l_max + 1)
    roots[0] = degree_roots[:n_radial]
    for degree in range(1, l_max + 1):
        degree_roots = np.array([
            # there is a property where we can find the root in the interval of toots of previous degree
            # finding root of the spherical Bessel function of the given degree between two consecutive roots of the previous degree
            brentq(lambda x: spherical_jn(degree, x), lower, upper) for lower, upper in zip(degree_roots[:-1], degree_roots[1:])
        ])
        roots[degree] = degree_roots[:n_radial]

    next_degrees = np.arange(1, l_max + 2)[:, None]
    squared_norms = (radius**3 / 2) * spherical_jn(next_degrees, roots)**2
    return roots / radius, squared_norms


def evaluate_radial_basis(radii: NDArray[np.float64], wavenumbers: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate j_l(k_ln r), indexed by radius, degree, and radial.

    Radii are a one-dimensional array in angstroms. 
    Wavenumbers are indexed by degree and radial mode. 
    The returned values use the unscaled radial basis.
    """
    if radii.ndim != 1 or not np.isfinite(radii).all() or np.any(radii < 0): raise ValueError("radii must be a one-dimensional array of finite nonnegative values.")
    if wavenumbers.ndim != 2 or not wavenumbers.size: raise ValueError("wavenumbers must be a nonempty array indexed by degree and radial mode.")
    if not np.isfinite(wavenumbers).all() or np.any(wavenumbers <= 0): raise ValueError("wavenumbers must be finite and positive.")

    degrees = np.arange(wavenumbers.shape[0])[:, None]
    arguments = radii[:, None, None] * wavenumbers

    return spherical_jn(degrees, arguments)

def project_shells_to_spherical_harmonics(
    shell_samples: NDArray[np.float64], bandlimit: int,
) -> jax.Array:
    """Project each shell onto spherical harmonics.

    A[q,l,m] = integral rho(r_q, theta, phi) conj(Y_lm(theta, phi)) dOmega,
    where dOmega = sin(theta) dtheta dphi. The order axis is centered.
    """
    if shell_samples.ndim != 3 or not shell_samples.shape[0] or shell_samples.shape[1:] != (bandlimit, 2 * bandlimit - 1):
        raise ValueError("Expected nonempty Gauss-Legendre shell samples at the requested bandlimit.")
    if not np.isrealobj(shell_samples) or not np.isfinite(shell_samples).all():
        raise ValueError("Shell samples must be real and finite.")

    kernel = construct.spin_spherical_kernel_jax(bandlimit, spin=0, sampling="gl", reality=True)
    return jax.vmap(lambda shell: spherical.forward(
        shell, bandlimit, spin=0, kernel=kernel, sampling="gl", reality=True, method="jax",
    ))(jnp.asarray(shell_samples))


def project_shells_to_fourier_bessel_basis(
    shell_samples: NDArray[np.float64],
    radii: NDArray[np.float64],
    radial_weights: NDArray[np.float64],
    wavenumbers: NDArray[np.float64],
    squared_norms: NDArray[np.float64],
) -> jax.Array:
    """Project real GL shell samples to orthogonal basis (Bessel functions).

    Shell samples are indexed by radius, theta, and phi (from sample_density_on_shells).
    Radial weights integrate dr and are paired with radii (from gl_radial_quadrature).
    Wavenumbers and squared norms are indexed by degree and radial mode (from dirichlet_boundary_conditions).

    The complex result is indexed by degree, centered angular order and radial mode. 
    """
    radial_basis = evaluate_radial_basis(radii, wavenumbers)
    bandlimit = wavenumbers.shape[0]
    shell_shape = (radii.size, bandlimit, 2 * bandlimit - 1)
    if not radii.size or shell_samples.shape != shell_shape: raise ValueError(f"Expected nonempty GL shell samples with shape {shell_shape}.")
    if radial_weights.shape != radii.shape or not np.isfinite(radial_weights).all() or np.any(radial_weights <= 0): raise ValueError("Expected finite positive radial weights paired with the radii.")
    if squared_norms.shape != wavenumbers.shape or not np.isfinite(squared_norms).all() or np.any(squared_norms <= 0): raise ValueError("Expected finite positive squared norms paired with the wavenumbers.")

    angular = project_shells_to_spherical_harmonics(shell_samples, bandlimit)

    radial_factors = (radial_weights * radii**2)[:, None, None] * radial_basis / squared_norms
    return jnp.einsum("qlm,qln->lmn", angular, radial_factors)


# def reconstruct_shells_from_fourier_bessel_basis(
#     coefficients: jax.Array,
#     radii: NDArray[np.float64],
#     wavenumbers: NDArray[np.float64],
# ) -> jax.Array:
#     """Reconstruct real density on GL shells.
# 
#     Pass real-density coefficients in the layout returned by projection (from the project_shells_to_fourier_bessel_basis).
#     The result is indexed by radius, polar angle, and azimuth.
#     """
#     radial_basis = evaluate_radial_basis(radii, wavenumbers)
#     bandlimit, n_radial = wavenumbers.shape
#     coefficient_shape = (bandlimit, 2 * bandlimit - 1, n_radial)
# 
#     if coefficients.shape != coefficient_shape or not np.isfinite(coefficients).all(): raise ValueError(f"Expected finite coefficients with shape {coefficient_shape}.")
#     if not radii.size: raise ValueError("Expected at least one radius.")
# 
#     angular = jnp.einsum("lmn,qln->qlm", coefficients, radial_basis)
#     kernel = construct.spin_spherical_kernel_jax(
#         bandlimit, spin=0, sampling="gl", reality=True, forward=False,
#     )
#     return jax.vmap(lambda shell: spherical.inverse(
#         shell, bandlimit, spin=0, kernel=kernel, sampling="gl", reality=True, method="jax",
#     ))(angular)
