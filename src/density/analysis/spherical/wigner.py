from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from s2fft.recursions.risbo_jax import compute_full


@partial(jax.jit, static_argnums=(0,))
def reduced_wigner_matrices(bandlimit: int, beta: float) -> jax.Array:
    """Keep beta dynamic so new BFGS angles reuse the compiled S2FFT recurrence."""
    plane = jnp.zeros((2 * bandlimit - 1, 2 * bandlimit - 1), dtype=jnp.float64)
    planes = []
    for degree in range(bandlimit):
        plane = compute_full(plane, beta, bandlimit, degree)
        planes.append(plane)
    return jnp.stack(planes)


def conjugate_wigner_matrices(
    bandlimit: int, zyz_angles: tuple[float, float, float],
) -> jax.Array:
    """Return conjugated Wigner matrices"""

    if bandlimit < 1: raise ValueError("Expected a positive bandlimit.")
    if np.shape(zyz_angles) != (3,) or not np.isfinite(zyz_angles).all(): raise ValueError("Expected three finite ZYZ angles in radians.")
    
    alpha, beta, gamma = map(float, zyz_angles)
    small_d = reduced_wigner_matrices(bandlimit, beta)
    orders = jnp.arange(1 - bandlimit, bandlimit)
    
    return small_d * jnp.exp(1j * alpha * orders[:, None]) * jnp.exp(1j * gamma * orders)


def derivatives_of_conjugate_wigner(bandlimit: int) -> NDArray[np.complex128]:
    """Return the x, y, z derivatives of conjugated Wigner matrices"""
    width = 2 * bandlimit - 1
    generators = np.zeros((3, bandlimit, width, width), dtype=np.complex128)
    for degree in range(bandlimit):
        orders = np.arange(-degree, degree + 1)
        coupling = np.sqrt((degree - orders[:-1]) * (degree + orders[:-1] + 1)) / 2
        upper = np.diag(coupling, 1)
        lower = upper.T
        start = bandlimit - 1 - degree
        block = slice(start, start + orders.size)
        generators[:, degree, block, block] = (1j * (upper + lower), upper - lower, 1j * np.diag(orders))

    return generators
