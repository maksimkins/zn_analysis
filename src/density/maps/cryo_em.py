from copy import deepcopy

import gemmi
import numpy as np
import numpy.typing as npt
from scipy import fft

from ..analysis.local.correlation import calculate_voxel_sigmas, compute_fisher_z_field


def cryo_em_map_geometry(density_map: gemmi.Ccp4Map) -> tuple[np.ndarray, np.ndarray]:
    shape = np.asarray(density_map.grid.array.shape)
    origin = np.array([density_map.header_float(word) for word in (50, 51, 52)])
    cell = density_map.grid.unit_cell
    spacing = np.array((cell.a, cell.b, cell.c)) / shape
    return origin, spacing


def _map_from_array(values: np.ndarray, reference_map: gemmi.Ccp4Map) -> gemmi.Ccp4Map:
    result = gemmi.Ccp4Map()
    result.grid = gemmi.FloatGrid(values.astype(np.float32))
    result.grid.set_unit_cell(reference_map.grid.unit_cell)
    result.grid.spacegroup = gemmi.find_spacegroup_by_name("P 1")
    result.update_ccp4_header()
    for word in (50, 51, 52):
        result.set_header_float(word, reference_map.header_float(word))
    return result


def read_cryo_em_map(path: str) -> gemmi.Ccp4Map:
    ccp4 = gemmi.read_ccp4_map(path, setup=False)
    shape = tuple(ccp4.header_i32(word) for word in (1, 2, 3))
    starts = tuple(ccp4.header_i32(word) for word in (5, 6, 7))
    sampling = tuple(ccp4.header_i32(word) for word in (8, 9, 10))
    axes = tuple(ccp4.header_i32(word) for word in (17, 18, 19))
    cell = ccp4.grid.unit_cell

    if axes != (1, 2, 3) or starts != (0, 0, 0) or shape != sampling:
        raise ValueError("Cryo-EM map needs XYZ and a complete box with zero grid starts, cropped or reordered coordinate are not supported")
    cell_parameters = (cell.a, cell.b, cell.c, cell.alpha, cell.beta, cell.gamma)
    if (
        any(size <= 1 for size in shape)
        or not np.isfinite(cell_parameters).all()
        or any(abs(angle - 90.0) > 1e-3 for angle in cell_parameters[3:])
        or ccp4.has_skew_transformation()
    ):
        raise ValueError("Cryo-EM map needs a valid orthogonal box")

    origin, spacing = cryo_em_map_geometry(ccp4)
    if not np.isfinite(ccp4.grid.array).all() or not np.isfinite(origin).all() or not np.isfinite(spacing).all():
        raise ValueError("Cryo-EM map has non-finite values or coordinates")
    if any(step <= 0 for step in spacing):
        raise ValueError("Cryo-EM map spacing must be positive")
    return ccp4


def check_matching_cryo_em_maps(reference: gemmi.Ccp4Map, other: gemmi.Ccp4Map) -> None:
    reference_origin, reference_spacing = cryo_em_map_geometry(reference)
    other_origin, other_spacing = cryo_em_map_geometry(other)
    if reference.grid.array.shape != other.grid.array.shape or not np.allclose(
        np.concatenate((reference_origin, reference_spacing)),
        np.concatenate((other_origin, other_spacing)),
        rtol=0,
        atol=1e-4,
    ): raise ValueError("Cryo-EM maps have different grids or coordinate frames")


def calculate_cryo_em_density(model: gemmi.Model, reference_map: gemmi.Ccp4Map, resolution: float,
) -> gemmi.Ccp4Map:
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("Cryo-EM resolution must be positive and finite")
    origin, spacing = cryo_em_map_geometry(reference_map)
    if any(step > resolution / 2 for step in spacing):
        raise ValueError("Cryo-EM map grid is too coarse for the stated resolution")

    shape = reference_map.grid.array.shape
    upper = origin + (np.asarray(shape) - 1) * spacing
    shifted_model = deepcopy(model)
    padding = np.ceil(2 * resolution / spacing).astype(int)
    padded_origin = origin - padding * spacing

    atom_count = 0
    for cra in shifted_model.all():
        position = np.array((cra.atom.pos.x, cra.atom.pos.y, cra.atom.pos.z))
        if np.any(position < origin) or np.any(position > upper):
            raise ValueError("Model atom lies outside the cryo-EM map box; check its coordinate frame")
        shifted = position - padded_origin
        cra.atom.pos = gemmi.Position(*map(float, shifted))
        atom_count += 1
    if atom_count == 0: raise ValueError("Model contains no atoms")

    padded_shape = tuple(int(n + 2 * p) for n, p in zip(shape, padding))
    calculator = gemmi.DensityCalculatorE()
    calculator.d_min = resolution
    calculator.grid.set_size(*padded_shape)
    calculator.grid.set_unit_cell(gemmi.UnitCell(*(np.asarray(padded_shape) * spacing), 90, 90, 90))
    calculator.grid.spacegroup = gemmi.find_spacegroup_by_name("P 1")
    calculator.grid.fill(0.0)
    calculator.add_model_density_to_grid(shifted_model)

    spectrum = fft.rfftn(np.asarray(calculator.grid.array))
    frequencies = [fft.fftfreq(n, d=step) for n, step in zip(padded_shape[:2], spacing[:2])]
    frequencies.append(fft.rfftfreq(padded_shape[2], d=spacing[2]))
    squared_frequency = (frequencies[0][:, None, None] ** 2
        + frequencies[1][None, :, None] ** 2
        + frequencies[2][None, None, :] ** 2
    )
    spectrum[squared_frequency > 1 / resolution**2] = 0
    filtered = fft.irfftn(spectrum, s=padded_shape)
    slices = tuple(slice(int(p), int(p + n)) for p, n in zip(padding, shape))
    return _map_from_array(filtered[slices], reference_map)


def calculate_cryo_em_correlations(model: gemmi.Model, full_map: gemmi.Ccp4Map, resolution: float,
    half_maps: tuple[gemmi.Ccp4Map, gemmi.Ccp4Map] | None = None,
) -> tuple[gemmi.Ccp4Map, dict[str, gemmi.Ccp4Map], dict[str, dict[str, npt.NDArray[np.float32]]]]:
    model_map = calculate_cryo_em_density(model, full_map, resolution)
    _, spacing = cryo_em_map_geometry(full_map)
    sigmas_voxels = calculate_voxel_sigmas(resolution, spacing)
    maps = {"full": full_map}
    if half_maps is not None:
        for half_map in half_maps:
            check_matching_cryo_em_maps(full_map, half_map)
        maps.update({"half_1": half_maps[0], "half_2": half_maps[1]})

    fields: dict[str, gemmi.Ccp4Map] = {}
    diagnostics: dict[str, dict[str, npt.NDArray[np.float32]]] = {}
    for name, experimental_map in maps.items():
        field, moments = compute_fisher_z_field(
            model_map.grid.array,
            experimental_map.grid.array,
            sigmas_voxels,
            boundary="nonperiodic",
        )
        fields[name] = _map_from_array(field, full_map)
        diagnostics[name] = moments

    if half_maps is not None:
        agreement, _ = compute_fisher_z_field(
            half_maps[0].grid.array,
            half_maps[1].grid.array,
            sigmas_voxels,
            boundary="nonperiodic",
        )
        fields["half_map_agreement"] = _map_from_array(agreement, full_map)

    return model_map, fields, diagnostics
