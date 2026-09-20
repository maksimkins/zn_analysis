import gemmi


def read_mtz_map(
    path,
    amplitude_column="FWT",
    phase_column="PHWT",
    sample_rate=3.0,
):
    mtz = gemmi.read_mtz_file(path)
    grid = mtz.transform_f_phi_to_map(
        amplitude_column,
        phase_column,
        sample_rate=sample_rate,
    )
    return mtz, grid


def write_ccp4_map(grid, path):
    ccp4_map = gemmi.Ccp4Map()
    ccp4_map.grid = grid
    ccp4_map.update_ccp4_header()
    ccp4_map.write_ccp4_map(path)
