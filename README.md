# Relativistic Keldysh–Newns–Anderson Theory of Chemisorption & QED-Corrected Superheavy Surface Adsorption (Paper X)

**Author:** Peyton Randolph Barrett (`p@eftc.us`, *Independent Theoretical Physics Research*)  
**Manuscript:** [Paper10_Relativistic_Keldysh_Catalysis_Superheavy_Surface.pdf](paper/Paper10_Relativistic_Keldysh_Catalysis_Superheavy_Surface.pdf)

Self-contained Python codebase, 14-digit finite-nucleus Dirac–Kohn–Sham + radiative QED atomic solver, gauge-invariant non-orthogonal Spin–Orbit Keldysh–Newns–Anderson (SO-KNA) retarded Green's function engine, vector PDF figures, REVTeX 4.2 manuscript, and 14-test verification suite for **Paper X**.

## Headline Results
1. **Exact Non-Orthogonal SO-KNA Retarded Green's Function (`experiments/01`):**
   - Wick-rotated imaginary-axis contour integral matches direct $N=320$ generalized-eigenvalue diagonalization ($\mathbf{H}\psi = \omega\mathbf{S}\psi$) to **`4.65e-4 eV`** on Au(111), obeys Kramers–Kronig causality (`mean err = 2.0e-3 eV`) with **`0.0` upper-half-plane poles**.
   - Microscopically derives the geometry-universal `(CN, h_d)` Sabatier law across **20 unseen SUNCAT RPBE `(111)+(211)` surfaces** (`k=3` vs. `k=5` empirical): **`RMS = 0.2284 eV`**, **`LOSO = 0.2648 eV`**, **`LOMO = 0.3126 eV`** (12 unseen metals), **`dBIC = +14.68`** vs. classical (`95.7%` bootstrap win over scalar KNA), proving from first principles why closed-$d^{10}$ **`Ag->Au` is step-edge immune (`-0.002 eV`)** while open-$d$ `Ru->Os` (`-0.352 eV`) and `Rh->Ir` (`-0.207 eV`) quench on `(211)` steps.
2. **36 Single-Atom Alloys & Sabatier Scaling-Wall Theorems (`experiments/02`):**
   - Reproduces the universal pure-metal `*OH`/`*OOH` scaling wall (`3.271 ± 0.073 eV` across 13 pure metals).
   - **Theorem A (Same-Symmetry `*OH`/`*OOH` Bound):** Even full $5d$ spin–orbit Fano doublet fission (`R_SO = 1.13` in `Pt@Ag`, `1.39` in `Au@Ag`) shifts `dG_OOH - dG_OH` by at most `0.140 eV` (single-site floor `>= 3.209 eV`), proving quantitatively that dual-site host distal-O coupling is required (`Pd@Cu(111)`: `3.019 eV`, **`eta_ORR = 0.357 V`** vs. `Pt(111) 0.450 V`).
   - **Theorem B (Asymmetric `*CO`/`*OH` Decoupling):** Breaks linear scaling by **`0.83–0.92 eV`** across finite-bandwidth SAAs (`Co@Ag`, `Ni@Au`, `Ni@Ag`, `Fe@Ag`).
3. **14-Digit Finite-Nucleus DKS+QED & 100% Blind Superheavy `Au(111)`/`SiO2` Adsorption (`experiments/03` & `04`):**
   - Exact Gauss–Laguerre Uehling VP + Flambaum–Ginges electric & magnetic self-energy benchmarked to **`0.2%–3.3%`** against exact `U^91+` and `Au^78+` QED literature (Yerokhin & Shabaev 2015).
   - Coupled with SO-KNA + exact $2\times 2$ axial-field spin–orbit Clebsch–Gordan matrix + Lifshitz dispersion, calibrated strictly on **Period 6 (`Hg–Rn`, 2 chemisorption parameters, `RMS = 16.9 kJ/mol`)**, predicts all 7 **Period 7 superheavies (`Cn–Og`) 100% blindly (`RMS = 37.2 kJ/mol`, `MAE = 29.4 kJ/mol`)**:
     - `Pb -> Fl` collapse: **`253.0 -> 31.2 kJ/mol`** (Yakushev+22 `34 +54/-11 kJ/mol`; omitting `Delta_SO(7p)` fails by `+304.8 kJ/mol`!).
     - `Fl -> Mc` rebound: **`31.2 -> 213.8 kJ/mol`**; `Nh = 162.0 kJ/mol` (`155` lit); `Rn -> Og` surge: **`29.0 -> 40.1 kJ/mol`**.
   - **Honest QED Detectability Bound:** Radiative QED shifts on `Cn–Og` `Au(111)` adsorption (`<= 0.39 kJ/mol`, `<= 1.7 K`) remain below current `~15 K` GSI/TASCA cryodetector resolution, pinning superheavy QED tests to atomic optical/X-ray spectroscopy.

## Quick Verification
```bash
./scripts/run.sh --test     # Run all 14 automated verification tests (~0.05 s)
./scripts/run.sh --figures  # Regenerate all 3 vector PDF figures
./scripts/run.sh --all      # Re-run all 4 experiments + figures + 14 tests
```
