import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from ..analysis.spherical.correlation import rotational_correlation, rotational_correlation_gradient
from ..analysis.spherical.wigner import conjugate_wigner_matrices, derivatives_of_conjugate_wigner


def _bfgs_negative_correlation_and_gradient(radial_matrices: NDArray, rotation: Rotation, generators: NDArray
) -> tuple[float, NDArray[np.float64]]:
    """Helper function for BFGS optimization, aggregating the negative correlation and its gradient."""
    angles = rotation.as_euler("ZYZ")
    wigner = np.asarray(conjugate_wigner_matrices(radial_matrices.shape[0], tuple(angles)))
    value = rotational_correlation(radial_matrices, wigner)
    gradient = rotational_correlation_gradient(radial_matrices, wigner, generators)
    return -float(value), -gradient


def _bfgs_trust_region_step(
    gradient: NDArray, inverse_hessian: NDArray, radius: float,
) -> tuple[NDArray, float]:
    """Minimize the quadratic model inside the trust region."""
    step = -inverse_hessian @ gradient
    if np.linalg.norm(step) > radius:
        eigenval, eigenvec = np.linalg.eigh(inverse_hessian)
        inv_eigenval = 1 / eigenval
        proj_grad = eigenvec.T @ gradient
        def boundary(shift: float) -> float:
            return float(np.linalg.norm(proj_grad / (inv_eigenval + shift)) - radius)
        upper = np.linalg.norm(gradient) / radius
        shift = brentq(boundary, 0, upper)
        step = -eigenvec @ (proj_grad / (inv_eigenval + shift))
    
    predicted = -gradient @ step - 0.5 * step @ np.linalg.solve(inverse_hessian, step)
    
    return step, float(predicted)


def _bfgs_update_inverse_hessian(
    inverse_hessian: NDArray, gradient: NDArray, trial_gradient: NDArray, step: NDArray,
) -> NDArray:
    """Transport the gradient and apply the inverse BFGS update."""
    transport_back = Rotation.from_rotvec(step / 2).as_matrix()
    difference = transport_back @ trial_gradient - gradient
    curvature = difference @ step
    if curvature > np.finfo(float).eps * np.linalg.norm(step) * np.linalg.norm(difference):
        correction = np.eye(3) - np.outer(step, difference) / curvature
        inverse_hessian = correction @ inverse_hessian @ correction.T + np.outer(step, step) / curvature
    transported = transport_back.T @ inverse_hessian @ transport_back
    return (transported + transported.T) / 2


def bfgs_rotation_refinement(
    radial_matrices: NDArray,
    initial_rotation: Rotation,
    initial_radius: float = 0.25,
    gradient_tolerance: float = 1e-6,
    max_iterations: int = 100,
) -> tuple[Rotation, float, int, bool]:
    """Return a refined rotation, raw overlap, trial count and convergence flag.

    The initial rotation is a single SciPy Rotation in the scorer's ZYZ convention.
    The trust radius is in radians. 
    The gradient tolerance uses the Frobenius norm.
    """
    radial_matrices = np.asarray(radial_matrices)
    if radial_matrices.ndim != 3 or not radial_matrices.shape[0]: raise ValueError("Expected nonempty radial correlation matrices.")
    
    bandlimit = radial_matrices.shape[0]
    width = 2 * bandlimit - 1
    
    if radial_matrices.shape[1:] != (width, width) or not np.isfinite(radial_matrices).all(): raise ValueError("Expected finite radial correlation matrices with shape (L, 2L-1, 2L-1).")
    if not isinstance(initial_rotation, Rotation) or not initial_rotation.single: raise ValueError("Expected a single SciPy Rotation.")
    if not np.isfinite(initial_radius) or not 0 < initial_radius <= np.pi: raise ValueError("Expected a trust radius in (0, pi].")
    if not np.isfinite(gradient_tolerance) or gradient_tolerance <= 0: raise ValueError("Expected a finite positive gradient tolerance.")
    if isinstance(max_iterations, (bool, np.bool_)) or not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1: raise ValueError("Expected a positive integer iteration limit.")

    generators = derivatives_of_conjugate_wigner(bandlimit)
    rotation = initial_rotation
    value, gradient = _bfgs_negative_correlation_and_gradient(radial_matrices, rotation, generators)
    inverse_hessian = np.eye(3)
    radius = initial_radius
    iterations = 0

    while iterations < max_iterations and np.sqrt(2) * np.linalg.norm(gradient) >= gradient_tolerance:
        
        step, predicted = _bfgs_trust_region_step(gradient, inverse_hessian, radius)
        if predicted <= 0 or np.linalg.norm(step) <= np.finfo(float).eps: break

        trial = rotation * Rotation.from_rotvec(step)
        trial_value, trial_gradient = _bfgs_negative_correlation_and_gradient(radial_matrices, trial, generators)
        ratio = (value - trial_value) / predicted
        iterations += 1
        if ratio < 0.25:
            radius *= 0.25
        elif ratio > 0.75 and np.linalg.norm(step) >= 0.99 * radius:
            radius = min(2 * radius, np.pi)
        if ratio > 0.1:
            inverse_hessian = _bfgs_update_inverse_hessian(inverse_hessian, gradient, trial_gradient, step)
            rotation, value, gradient = trial, trial_value, trial_gradient

    converged = np.sqrt(2) * np.linalg.norm(gradient) < gradient_tolerance
    return rotation, -value, iterations, bool(converged)
