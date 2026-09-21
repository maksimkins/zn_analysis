from __future__ import annotations

import gemmi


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
