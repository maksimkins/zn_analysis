from __future__ import annotations

import gemmi


def read_mtz_map(
    path: str,
    amplitude_column: str = "FWT",
    phase_column: str = "PHWT",
    sample_rate: float = 3.0,
) -> tuple[gemmi.Mtz, gemmi.FloatGrid]:
    mtz = gemmi.read_mtz_file(path)
    grid = mtz.transform_f_phi_to_map(
        amplitude_column,
        phase_column,
        sample_rate=sample_rate,
    )
    return mtz, grid


def write_ccp4_map(grid: gemmi.FloatGrid, path: str) -> None:
    ccp4_map = gemmi.Ccp4Map()
    ccp4_map.grid = grid
    ccp4_map.update_ccp4_header()
    ccp4_map.write_ccp4_map(path)
