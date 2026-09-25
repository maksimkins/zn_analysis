from typing import Any

import gemmi
import numpy as np
import numpy.typing as npt


def read_mtz_map(path: str, amplitude_column: str = "FWT", phase_column: str = "PHWT",sample_rate: float = 3.0,
) -> tuple[gemmi.Mtz, gemmi.FloatGrid]:
    mtz = gemmi.read_mtz_file(path)
    grid = mtz.transform_f_phi_to_map(amplitude_column, phase_column, sample_rate=sample_rate,)

    return mtz, grid


def calculate_xray_density(model: gemmi.Model, reference_grid: gemmi.FloatGrid, resolution: float) -> gemmi.FloatGrid:
    density_calculator = gemmi.DensityCalculatorX()
    density_calculator.d_min = resolution
    density_calculator.grid.set_size(reference_grid.nu, reference_grid.nv, reference_grid.nw)
    density_calculator.grid.set_unit_cell(reference_grid.unit_cell)
    density_calculator.grid.spacegroup = reference_grid.spacegroup
    density_calculator.grid.fill(0.0)
    density_calculator.add_model_density_to_grid(model)
    density_calculator.grid.symmetrize_sum()

    return density_calculator.grid


def calculate_xray_model_mask(model: gemmi.Model, reference_grid: gemmi.FloatGrid) -> npt.NDArray[np.floating[Any]]:
    solvent_grid = gemmi.FloatGrid(reference_grid.nu, reference_grid.nv, reference_grid.nw)
    solvent_grid.set_unit_cell(reference_grid.unit_cell)
    solvent_grid.spacegroup = reference_grid.spacegroup

    masker = gemmi.SolventMasker(gemmi.AtomicRadiiSet.Refmac)
    masker.put_mask_on_float_grid(solvent_grid, model)
    solvent_grid.symmetrize_max()

    model_mask = np.array(solvent_grid, copy=False)
    model_mask[:] = 1.0 - model_mask

    return model_mask


def create_grid_from_array(field: npt.NDArray[np.floating[Any]], reference_grid: gemmi.FloatGrid) -> gemmi.FloatGrid:
    grid = gemmi.FloatGrid(reference_grid.nu, reference_grid.nv, reference_grid.nw)
    grid.set_unit_cell(reference_grid.unit_cell)
    grid.spacegroup = reference_grid.spacegroup
    grid_array = np.array(grid, copy=False)
    grid_array[:] = field
    return grid


def write_ccp4_map(grid: gemmi.FloatGrid, path: str) -> None:
    ccp4_map = gemmi.Ccp4Map()
    ccp4_map.grid = grid
    ccp4_map.update_ccp4_header()
    ccp4_map.write_ccp4_map(path)
