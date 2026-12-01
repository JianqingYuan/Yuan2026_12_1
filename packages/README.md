# Numerical packages used in the paper

The reproduction script imports the bundled source directly. Both packages retain the Python modules and package metadata of their release.

| Package | Version | Use here |
|---|---|---|
| `periapsis-profile` | 0.1.1 | From the archived RN fit and 202 weighted position coordinates, reoptimize at fixed trial advances and determine the two crossings of the profile threshold. |
| `fit-correlation` | 0.1.0 | Differentiate the 202 normalized RN residuals with respect to the six fit parameters at the original W046 unconstrained optimum, then normalize the covariance to obtain Table II. |

For general usage see the README in each package. Standalone installation from this directory is possible with `python -m pip install ./periapsis-profile ./fit-correlation`. The paper examples are in the top-level `data/` directory. The complete [earlier orbital-code release](https://github.com/JianqingYuan/Yuan2026_10_14/releases) supplies the B4 search code and the standalone distribution of the profile package with additional examples.
