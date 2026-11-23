from collections.abc import Mapping
from math import cos, exp, fsum, lgamma, sin
import warnings

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation


def wigner_small_d(degree: int, beta: float) -> NDArray[np.float64]:
    """Return d^l(beta) |R \\in m*k."""
    orders = range(-degree, degree + 1)
    matrix = np.empty((len(orders), len(orders)))
    cosine, sine = cos(beta / 2), sin(beta / 2)
    log_factorial = [lgamma(n + 1) for n in range(2 * degree + 1)]
    for row, m in enumerate(orders):
        for col, k in enumerate(orders):
            log_prefactor = 0.5 * sum(log_factorial[n] for n in (degree + m, degree - m, degree + k, degree - k))
            terms = []
            for s in range(max(0, k - m), min(degree + k, degree - m) + 1):
                log_denominator = sum(log_factorial[n] for n in (degree + k - s, s, m - k + s, degree - m - s))
                sign = -1 if (m - k + s) % 2 else 1
                terms.append(sign * exp(log_prefactor - log_denominator) * cosine ** (2 * degree + k - m - 2 * s) * sine ** (m - k + 2 * s))
            matrix[row, col] = fsum(terms)
    return matrix


def rotate_shell_coefficients(coefficients: Mapping[tuple[int, int], complex], rotation: Rotation) -> dict[tuple[int, int], complex]:
    """Rotate one shell's harmonic coefficients about its center.

    Pass single Cartesian rotation and all orders for each included degree. 
    convention: for f rotation is f(R^-1 x).
    """
    if not rotation.single: raise ValueError("Expected a single rotation.")
    
    alpha, beta, gamma = rotation.as_euler("ZYZ")

    rotated = {}
    for degree in sorted({degree for degree, _ in coefficients}):
        orders = np.arange(-degree, degree + 1, dtype=np.float64)
        keys = [(degree, order) for order in range(-degree, degree + 1)]

        if any(key not in coefficients for key in keys): raise ValueError(f"Incomplete harmonic orders for degree {degree}.")

        block = np.array([coefficients[key] for key in keys], dtype=np.complex128)

        phase_alpha = np.exp(-1j * orders * alpha)
        phase_gamma = np.exp(-1j * orders * gamma)
        D = phase_alpha[:, None] * wigner_small_d(degree, beta) * phase_gamma[None, :]
        rotated.update(zip(keys, map(complex, D @ block))) # update after rotation

    return rotated


def shell_rotational_correlation(
    reference: Mapping[tuple[int, int], complex],
    moving: Mapping[tuple[int, int], complex],
    rotation: Rotation,
) -> float:
    """Return normalized overlap after rotating the moving shell.

    Coefficients must cover matching degrees and orders on comparable shells.
    The degree-zero term is included. 
    """
    if reference.keys() != moving.keys(): raise ValueError("Shell coefficients must have matching degrees and orders.")

    rotated = rotate_shell_coefficients(moving, rotation)
    a = np.array(list(reference.values()), dtype=np.complex128)
    b = np.array([rotated[key] for key in reference], dtype=np.complex128)

    if not np.isfinite(a).all() or not np.isfinite(b).all(): raise ValueError("Shell coefficients must be finite.")

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0: return float("nan")
    return float(np.clip(np.vdot(a, b).real / denominator, -1.0, 1.0))

