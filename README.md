# When error bars appear to rule out the right theory

Companion code for *When error bars appear to rule out the right theory: an example with General and Entangled Relativity*, by Jianqing Yuan and Olivier Minazzoli. [中文说明](README.zh-CN.md)

Run one Python file to reproduce the paper's two figures, two tables and numerical results for the weak-field orbit W046 and the strong-field case 53. Both sets of mock positions were generated in Entangled Relativity (ER). The charged black hole used for the General Relativity fit is Reissner–Nordström (RN).

## Run the paper

Download and extract the repository. Open a terminal in the folder containing `reproduce.py`. Use Python 3.12. To set up an isolated environment, run `python -m venv .venv` and activate it with `.venv\Scripts\activate.bat` in Windows Command Prompt or `source .venv/bin/activate` in macOS/Linux.

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The calculation took about 2–3 minutes on the machine used to verify this release, mostly for the weak-field RN profile. Run time depends on the computer. Open **`output/index.html`** when all five stages finish. On Windows, after installation, double-clicking **`run_windows.cmd`** runs the same calculation and opens the results. After the initial installation the calculation runs offline.

| What the reader sees | Where to find it |
|---|---|
| Figure 1. Absolute ER and RN advances at the W046 generating parameters, beside the RN precession profile | `output/figures/figure_1.pdf` and `.png` |
| Figure 2. The same two fits to case 53, with x in the left column and y in the right. The upper panels show positions and the lower panels show normalized residuals. | `output/figures/figure_2.pdf` and `.png` |
| Table I. Generating parameters, observing times and 2PN versus full-integral differences | `output/tables/table1_orbits.csv` |
| Table II. Local Pearson correlation matrix of the six W046 RN parameters | `output/tables/table2_pearson.csv` |
| Fitted orbital elements, fixed-parameter comparisons, profile half-widths, apparent charge limit, residual statistics and software versions | `output/values.json` |
| Fixed-angle fits, threshold crossings and diagnostics for each orbit | `output/profiles/W046/` and `output/profiles/case53/` |

For W046, at the RN-fitted parameters the 2PN difference is **2.69627** times the larger RN profile half-width. Varying only the charge gives an apparent upper bound **q ≲ 0.660789** for an orbit generated with q = 0.9. For case 53, evaluating both full geodesic integrals at the RN-fitted parameters gives a difference of **about 444** half-widths. Each theory's own fit to the same 202 measured coordinates gives **χ² = 197.549 in ER and 197.196 in RN**, each with 196 degrees of freedom. Across all 202 coordinates, the two fits' predictions differ by at most **0.050236 σ**, in y.

## What goes into a run

* **Measurements and fits.** Each `data/<case>/rn_fit.json` contains the exact 101 observation times, the 101 pairs of noisy x and y coordinates, the common per-coordinate noise standard deviation, the six-parameter RN fit, bounds and numerical settings. The files include the archived starts for the profile calculation. `orbit.json` identifies the generating orbit and the full-precision RN fit used in the paper's fixed-parameter substitutions. Case 53 is the noise realization `q07_p04_s04_r05`, indexed in the manuscript as (k, ℓ, m) = (53, 4, 5). W046 and case 53 have the same noise standard deviation. The actual data arrays preserve each realization.
* **Profiles and correlation.** The script calls the bundled `periapsis-profile` code to refine the free RN centre and refit at fixed trial advances. It obtains both crossings at Δχ² = 1 and uses the larger half-width. It calls `fit-correlation` to differentiate all 202 normalized W046 residuals at the archived unconstrained RN fit and compute the local parameter correlation matrix. The source fit and the freely refined profile centre can differ in their last digits.
* **Pericentre advances.** The 2PN formula and full geodesic integral are evaluated for each metric. Table I and the left panel of Figure 1 use the **generating** mass, charge and areal turning radii. The paper's apparent exclusions use the **same RN-fitted** mass, charge and orbital elements in both metrics. For case 53 this distinction gives about 446 half-widths at the generating parameters and about 444 at the fitted parameters.
* **Position comparison.** `data/case53/positions.csv` supplies each fit's predictions at the 101 observation times, together with the measured x and y. `dense_tracks.csv` supplies intermediate points of the integrated trajectories for the smooth curves. The script draws both columns of Figure 2 from these archived tracks and recomputes the residuals, both χ² values and the maximum separation using the measurements and fitted predictions.

The original six-parameter searches supply the starting points. The default run recomputes the profiles and quantities above, and checks representative results against the paper. Values quoted from the literature, such as the Planck and GW150914 examples, retain their original sources. Floating-point details can vary with platform; the supplied dependency versions were used for verification.

## Optional independent fits

The [B4 v9.4 fitting program (ZIP)](https://github.com/JianqingYuan/Yuan2026_10_14/releases/download/v9.4-B4/Yuan2026_11_07_general_spherical_v9_4_B4.zip) can perform new six-parameter searches on the supplied data. That is a separate calculation from `reproduce.py`. Its distribution includes the B4 fitting guide. The original paper's distribution remains available in the [earlier companion repository](https://github.com/JianqingYuan/Yuan2026_10_14).

Three ready-to-use B4 inputs are supplied: `data/W046/b4_rn_case.json`, `data/case53/b4_rn_case.json` and `data/case53/b4_er_case.json`. From the extracted B4 program directory, substitute the actual path to this repository for `<companion>`:

```sh
python general_nextgen_main.py prepare --case-json "<companion>/data/W046/b4_rn_case.json" --workers 3 --output "W046_RN_plan"
python general_nextgen_main.py run --plan "W046_RN_plan/plan.json"
```

For either case 53 fit, substitute its input file and give the plan a new directory. W046 uses the original global-search configuration; the published best fit also received local refinement. The two case 53 files start new B4 searches on the archived measurements using their original bounds and integration tolerances. The historical case 53 fits used an earlier search procedure.
