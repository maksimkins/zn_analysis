# 6JQX model comparison

This comparison uses the original Zn PDB with its original MTZ, and each model with its matching refined MTZ. Maps use FWT/PHWT only. Therefore, differences describe each model's agreement with its associated refined map; they do not isolate the effect of changing only the atomic model.

The target sites are original chain A ZN 402, Ca site D:CA 1, and Mg site E:MG 1. These corrected sites correspond to the original chain-A region.

Local analysis includes every non-hydrogen atom within 4 A, including waters and ligands. Zeta reference statistics remain polymer-only and are calculated independently inside each model.

Because each zeta value has its own model-specific reference mean and standard deviation, zeta deltas are descriptive diagnostics, not an absolute cross-model rank. Raw map amplitudes may also have different scales between the separately refined MTZ files.

DELFWT/PHDELWT maps are analysed separately from correlation and zetta. At every map point, local mean and population variance are calculated with equal voxel weights inside a spherical window whose radius is 1.5 times the resolution. Atom values come from the closest grid point, as proposed by Martin. Raw values and values normalized by the full-map mean and standard deviation are saved. They are diagnostics only and do not change ranking.
