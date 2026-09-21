from __future__ import annotations

from typing import Any

import gemmi
import numpy as np
import numpy.typing as npt


DensityMask = npt.NDArray[np.floating[Any]]


def calculate_xray_density(
    model: gemmi.Model,
    reference_grid: gemmi.FloatGrid,
    resolution: float,
) -> gemmi.FloatGrid:
    density_calculator = gemmi.DensityCalculatorX()
    density_calculator.d_min = resolution
    density_calculator.grid.set_size(
        reference_grid.nu,
        reference_grid.nv,
        reference_grid.nw,
    )
    density_calculator.grid.set_unit_cell(reference_grid.unit_cell)
    density_calculator.grid.spacegroup = reference_grid.spacegroup
    density_calculator.grid.fill(0.0)
    density_calculator.add_model_density_to_grid(model)
    density_calculator.grid.symmetrize_sum()
    return density_calculator.grid


def calculate_xray_model_mask(
    structure: gemmi.Structure,
    reference_grid: gemmi.FloatGrid,
) -> DensityMask:
    solvent_grid = gemmi.FloatGrid(
        reference_grid.nu,
        reference_grid.nv,
        reference_grid.nw,
    )
    solvent_grid.set_unit_cell(reference_grid.unit_cell)
    solvent_grid.spacegroup = reference_grid.spacegroup

    masker = gemmi.SolventMasker(gemmi.AtomicRadiiSet.Refmac)
    masker.put_mask_on_float_grid(solvent_grid, structure[0])
    solvent_grid.symmetrize_max()

    model_mask = np.array(solvent_grid, copy=False)
    model_mask[:] = 1.0 - model_mask
    return model_mask
