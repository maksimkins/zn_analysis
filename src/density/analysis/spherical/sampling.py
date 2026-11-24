import gemmi
import numpy as np
from numpy.typing import NDArray
from scipy.special import roots_legendre

from ..sampling import sample_density_at_position


def spherical_quadrature(n_polar: int, n_azimuth: int) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return flattened polar angles, azimuths and solid-angle deltas.

    Angles are in radians and deltas are in steradians. 
    Polar integration uses Gauss-Legendre nodes in cos(theta). 
    Azimuth samples are evenly spaced.
    """
    for count in (n_polar, n_azimuth):
        if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError("Angular sample counts must be positive integers.")

    # u = cos(theta), the solid-angle integral uses du dphi.
    cos_theta, polar_deltas = roots_legendre(n_polar)
    delta_phi = 2 * np.pi / n_azimuth
    theta = np.repeat(np.arccos(cos_theta), n_azimuth)
    phi = np.tile(delta_phi * np.arange(n_azimuth), n_polar)
    solid_angle_deltas = np.repeat(polar_deltas * delta_phi, n_azimuth)

    return theta, phi, solid_angle_deltas


def sample_density_on_shell(
    grid: gemmi.FloatGrid | gemmi.Ccp4Map,
    center: gemmi.Position,
    radius: float,
    theta: NDArray[np.float64],
    phi: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return real-space map values in the input direction order.

    Center and radius are in angstroms. 
    The angle arrays give one polar angle and azimuth per sample in radians. 
    Samples outside a nonperiodic map return NaN through the shared map interpolator.
    """
    if not np.isfinite(radius) or radius <= 0: raise ValueError("Shell radius must be finite and positive.")

    theta = np.asarray(theta, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)

    if theta.ndim != 1 or theta.size == 0 or theta.shape != phi.shape: raise ValueError("Angles must be nonempty one-dimensional arrays of matching shape.")
    if not np.isfinite(theta).all() or not np.isfinite(phi).all(): raise ValueError("Shell angles must be finite.")

    # position = center + radius * (sin(theta) cos(phi), sin(theta) sin(phi), cos(theta))
    sin_theta = np.sin(theta)
    x = center.x + radius * sin_theta * np.cos(phi)
    y = center.y + radius * sin_theta * np.sin(phi)
    z = center.z + radius * np.cos(theta)

    return np.fromiter(
        (sample_density_at_position(grid, gemmi.Position(a, b, c)) for a, b, c in zip(x, y, z)),
        dtype=np.float64,
        count=theta.size,
    )


def sample_density_in_ball(
    grid: gemmi.FloatGrid | gemmi.Ccp4Map,
    center: gemmi.Position,
    radius: float,
    *,
    n_radial: int,
    n_polar: int,
    n_azimuth: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return unit-ball XYZ points, map density values, and unit-ball volume deltas."""
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Ball radius must be finite and positive.")
    if isinstance(n_radial, (bool, np.bool_)) or not isinstance(n_radial, (int, np.integer)) or n_radial < 1:
        raise ValueError("n_radial must be a positive integer.")

    thetas, phis, solid_angle_deltas = spherical_quadrature(n_polar, n_azimuth)
    # u = r / radius; dV = u^2 du dOmega on the unit ball.
    nodes, deltas = roots_legendre(n_radial)
    u = (nodes + 1) / 2
    x = u[:, None] * (np.sin(thetas) * np.cos(phis))
    y = u[:, None] * (np.sin(thetas) * np.sin(phis))
    z = u[:, None] * np.cos(thetas)
    density = np.stack([
        sample_density_on_shell(grid, center, radius * node, thetas, phis) for node in u
    ])
    points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    volume_deltas = (deltas * u**2 / 2)[:, None] * solid_angle_deltas
    return points, density.ravel(), volume_deltas.ravel()
