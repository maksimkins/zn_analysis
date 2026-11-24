from collections.abc import Mapping
from math import comb, factorial

import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import Legendre
from numpy.typing import NDArray
from scipy.special import jacobi


def geometric_moments(
    points: NDArray[np.float64], 
    density: NDArray[np.float64], 
    volume_deltas: NDArray[np.float64], 
    n_max: int) -> dict[tuple[int, int, int], float]:
    """Integrate sampled density times Cartesian monomials over the unit ball."""

    if isinstance(n_max, (bool, np.bool_)) or not isinstance(n_max, (int, np.integer)) or n_max < 0: raise ValueError("n_max must be a nonnegative integer.")
    if density.ndim != 1 or density.size == 0 or points.shape != (density.size, 3) or volume_deltas.shape != density.shape: raise ValueError("Expected (N, 3) points and matching nonempty density and volume delta arrays.")
    if not all(np.isfinite(values).all() for values in (points, density, volume_deltas)): raise ValueError("Samples and volume deltas must be finite.")
    if np.any(np.linalg.norm(points, axis=1) > 1 + 1e-12) or np.any(volume_deltas < 0): raise ValueError("Expected unit-ball points and nonnegative volume deltas.")
    
    x, y, z = points.T
    weighted_density = density * volume_deltas
    return {
        (i, j, k): float(np.sum(weighted_density * x**i * y**j * z**k))
        for i in range(n_max + 1)
        for j in range(n_max - i + 1)
        for k in range(n_max - i - j + 1)
    }


def zernike_moments(geom_moments: Mapping[tuple[int, int, int], float], n_max: int) -> dict[tuple[int, int, int], complex]:
    """Contract geometric moments through n_max with the orthonormal Zernike basis."""

    if isinstance(n_max, (bool, np.bool_)) or not isinstance(n_max, (int, np.integer)) or n_max < 0: raise ValueError("n_max must be a nonnegative integer.")
    
    moments = {}
    for n in range(n_max + 1):
        for l in range(n % 2, n + 1, 2):
            for m in range(l + 1):
                radial = Polynomial(jacobi((n - l) // 2, 0, l + 0.5).c[::-1])(Polynomial([-1, 2]))
                legendre = Legendre.basis(l).convert(kind=Polynomial).deriv(m)
                scale = (-1)**m * np.sqrt((2*n + 3) * (2*l + 1) * (factorial(l-m) / factorial(l+m)) / (4*np.pi))
                result = 0j
                for z_power, angular_factor in enumerate(legendre.coef):
                    if angular_factor == 0: continue
                    for t, radial_factor in enumerate(radial.coef):
                        power = (l - m - z_power) // 2 + t
                        for b in range(m + 1):
                            phase = comb(m, b) * (-1j)**b
                            for i in range(power + 1):
                                for j in range(power - i + 1):
                                    k = power - i - j
                                    multinomial = comb(power, i) * comb(power - i, j)
                                    result += angular_factor * radial_factor * phase * multinomial * geom_moments[
                                        m - b + 2*i, b + 2*j, z_power + 2*k
                                    ]
                value = complex(scale * result)
                moments[n, l, m] = value
                if m: moments[n, l, -m] = (-1)**m * value.conjugate()

    return moments


def zernike_descriptors(moments: Mapping[tuple[int, int, int], complex]) -> dict[tuple[int, int], float]:
    """Return Zernike Descriptors (rotation-invariant norm over m for each complete (n, l) block)."""
    
    descriptors = {}
    for n, l in sorted({(n, l) for n, l, _ in moments}):
        keys = [(n, l, m) for m in range(-l, l + 1)]
        if any(key not in moments for key in keys): raise ValueError(f"Incomplete harmonic orders for (n, l) = ({n}, {l}).")
        descriptors[n, l] = float(np.linalg.norm([moments[key] for key in keys]))

    return descriptors

