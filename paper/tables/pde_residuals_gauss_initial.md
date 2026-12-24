# Gauss quadrature estimates and upper bounds for the PDE residual norms

| Equation | $(d,L,w)$ | Grid | $\sqrt{Q_{\mathcal P}^{\mathrm G}(R_{\mathfrak p}(Bf))}$ | $\mathcal U_{\mathcal P}^{\mathrm G}(R_{\mathfrak p}(Bf))$ |
|:--|:--|:--:|--:|--:|
| Heat | $(1,2,128)$ | $52\times 104$ | 9.9470e-04 | 9.9632e-04 |
| Heat | $(2,3,128)$ | 551,338 (graded) | 1.0056e-03 | 1.0179e-03 |
| Heat | $(3,4,128)$ | 72,622,963 (graded) | 1.0011e-03 | 1.7928e-03 |
| Wave | $(1,2,256)$ | $56\times 112$ | 6.3938e-03 | 6.4332e-03 |
| Wave | $(2,3,256)$ | 1,041,878 (graded) | 6.6852e-03 | 6.9487e-03 |
| Wave | $(3,3,256)$ | 23,579,761 (graded) | 3.0057e-03 | 9.8312e-03 |

For graded grids, the grid column gives the total number of space–time cells. The 1D grids list space × time.
Upper bounds are rounded up to five significant digits. The calculations used FP32, not directed rounding.

[Full results and timings](../../data/artifacts/pde/gauss-initial/comparison.csv) · [TeX input](pde_residuals_gauss_initial.tex) · [Method and reproduction](../gauss-initial.md)
