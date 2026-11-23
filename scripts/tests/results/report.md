# Zn-analysis X-ray density-correlation workflow

`zn_analysis` is a research notebook workspace for testing whether an atomic model, especially a Zn atom and its local environment, is supported by experimental density. The current work is exploratory: it builds experimental and calculated maps, computes local map correlation, samples that correlation at atom positions, and expresses each atom's result relative to a protein baseline.

## Overview 
The `zn_analysis` workspace tests whether atomic models—specifically Zinc atoms and their immediate physical environments—are supported by experimental X-ray density. The current exploratory phase focuses strictly on X-ray data (MTZ files), validating local correlation, and calculating relative zeta scores within a single model. It deliberately excludes MetalCoord integration or structural production design to focus purely on numeric validation. 

## Math
The diagnostic workflow executes across three primary stages:
*   **Map Generation:** It transforms experimental map coefficients (`FWT/PHWT`) into real-space grids and calculates a corresponding theoretical density map directly from the atomic coordinates.
*   **Local Correlation:** It calculates the local Pearson correlation field ($\rho$) by applying a truncated Gaussian smoothing kernel ($M$) to the experimental ($\rho_e$) and calculated ($\rho_c$) density maps. The raw correlation is computed as:
    $$\rho=\frac{M(\rho_e\rho_c)-M(\rho_e)M(\rho_c)}{\sqrt{M(\rho_e^2)-M(\rho_e)^2}\sqrt{M(\rho_c^2)-M(\rho_c)^2}}$$
    To stabilize statistical variance, this raw correlation is then converted using the Fisher $z$-transformation:
    $$z_F=\operatorname{atanh}(\rho)$$
*   **Zeta Scoring:** It establishes a "healthy" protein baseline by filtering out Hydrogen atoms and highly disordered atoms using an Interquartile Range (IQR) threshold. Target atoms are then scored against this baseline to isolate severe outliers:
    $$\zeta_i=\frac{z_{F,i}-\mu_{reference}}{s_{reference}}$$

## Open Problems for Discussion
Although the pipeline flags poorly fitted atoms as severe outliers ($\zeta < -3.0$), the scores are not hitting the extreme $-5.0$ values originally anticipated for such errors. 
*   **The Zeta Score Ceiling:** What is preventing the outliers from reaching the expected $-5.0$ threshold? 
*   **Threshold Calibration:** To establish strict pass/fail criteria, we need to confirm if running controlled coordinate perturbations is the correct immediate next step to measure exactly how the zeta score responds to quantified physical errors.
*   **Additional things to check:** Calculated theoretical maps have not been definitively proven to match the exact effective resolution bandwidth, sharpening, b-factor/s treatment of the experimental maps.