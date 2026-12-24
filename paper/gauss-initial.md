# Gauss quadrature for the PDE residuals: initial revision

[Table](tables/pde_residuals_gauss_initial.md) · [LaTeX input](tables/pde_residuals_gauss_initial.tex) · [Unrounded results and times](../data/artifacts/pde/gauss-initial/comparison.csv) · [Code](../src/netbounds/gauss/)

**All six complete space–time evaluations gave a smaller upper bound than the
corresponding original Table 4 entry.** For each network the target is
`moment_cross_l2` in the [original Q1 result](../data/artifacts/pde/q1/), not
`l2_bound` or the displayed decimal. No weights were retrained. The original
five tables, including the energy estimate, still use the original results.

## Check the data and use the table

From the checkout, after [installation](../README.md):

```sh
netbounds-paper verify
netbounds-paper tables --check
netbounds-paper tables          # regenerate the tables, including both Gauss formats
```

These commands do not run a GPU calculation. For checks and table generation
alone, `python -m pip install --no-deps -e .` suffices. Copy the generated
`.tex` file into the manuscript's `tables/` directory, then use:

```tex
\input{tables/pde_residuals_gauss_initial}
```

The file contains the entire float. Its label is `tab:pde-residuals-gauss-initial`;
LaTeX assigns its number. It uses `booktabs`, `graphicx`, `siunitx` and `amsfonts`.
The 1D grids list spatial and temporal subdivisions. A graded grid has no
single tensor shape, so the table reports its total cell count. Both formats
round estimates to nearest and upper bounds up to five significant digits.

## Time to meet the original bounds

Times in seconds on one NVIDIA A10 per run. A dash means no same-card Q1 retiming.

| Equation | Gauss evaluation | Gauss through first hit | Q1 evaluation on the same A10 |
|:--|--:|--:|--:|
| Heat 1D | 0.0060835 | 0.046139 | 7.1216 |
| Heat 2D | 2.1051 | 2.4731 | — |
| Heat 3D | 808.22 | 815.2 | — |
| Wave 1D | 0.013981 | 0.044497 | 21.075 |
| Wave 2D | 9.5586 | 10.366 | — |
| Wave 3D | 447.15 | 454.5 | — |

- **Evaluation** is the median of three complete passing evaluations in 1D and
  2D and the single complete evaluation in 3D. Synchronized timing includes mesh
  decoding, kernels, transfers, checks, reductions, roots and 3D progress writes.
  It excludes setup, compilation, warm-up, qualification and final file export.
- **Through first hit** includes grid design, any failed full passes and the
  first passing evaluation. The first is not necessarily the median. These are
  measured times for the grids tried, not lower bounds on the time needed.
- **Q1 controls** use the original 1D cells and grids, three passes and FP32
  reductions. The CSV's `same_a10_ratio` compares median evaluation times of
  the two implementations, not searches. Separately, `q1_worker_s` sums the
  original workers' reported times. Those runs used FP64 accumulation and, in
  higher dimensions, multiple GPUs of different types. The sums are **not**
  wall times or same-hardware speedups. We did not retime Q1 in 2D or 3D.

## What is integrated

Time is the last coordinate. For $s=d+1$, integrate over $[0,1]^s$, with
$v(x,t)=f(x,t)\prod_{j=1}^d x_j(1-x_j)$. Use $\phi=v_t-0.1\Delta_xv$ for heat
and $\phi=v_{tt}-\Delta_xv$ for waves. The mask and Laplacian involve space
only; the cell radii and Gauss nodes include time.

Write a cell as $y+\varepsilon\odot z$ with $z\in[-1,1]^s$. For each physical
$\partial_{ii}\phi$, [the reference implementation](../src/netbounds/gauss/jets.py)
propagates a signed affine model $H_i+\sum_j a_{ij}z_j$ with remainder radius
$\rho_i$. It differentiates the complete masked trial function, using tangents
for tanh and its first three derivatives and a forward secant for its fourth
derivative. The [CUDA implementation](../src/netbounds/gauss/transport.cu)
uses the same model with a stable divided difference.

At $z=\sigma/\sqrt{3}$ for each sign vector $\sigma$, let $F_\sigma$ be the
signed residual. Write $q=\operatorname{mean}_\sigma F_\sigma^2$ and
$m_i=\operatorname{mean}_\sigma(\sigma_i F_\sigma)$. The [cell rule](../src/netbounds/gauss/rule.py)
keeps the sign of the cross term:

$$
Q_C/|C|=q+\sum_i\left[\frac{4\sqrt{3}}{135}\varepsilon_i^2 a_{ii}m_i+
\frac{\varepsilon_i^4}{45}\left(H_i^2+\frac{1}{3}\sum_{j\ne i}a_{ij}^2+\frac{11}{189}a_{ii}^2\right)\right].
$$

With $r_C=\sum_i\varepsilon_i^2\rho_i/\sqrt{45}$, the two reported columns are

$$
\sqrt{Q_{\mathcal P}^{\mathrm G}}=\sqrt{\sum_C Q_C},\qquad
\mathcal U_{\mathcal P}^{\mathrm G}=\sqrt{\sum_C |C|\left(\sqrt{Q_C/|C|}+r_C\right)^2}.
$$

The upper contribution is squared **on each cell**, before summation. The
measurements use FP32, including the reductions, with TF32 off. They do not
use outward-rounded interval arithmetic. Display rounding does not account
for floating-point error.

## Grids and saved results

For 1D the search tries $n\times 2n$ with $n=40,48,52,56,60,64$ until the
first hit. For 2D and 3D, [grid selection](../src/netbounds/gauss/design.py)
uses scrambled Sobol samples on $4^d$ spatial regions per time slab. It chooses
local grids by balancing cell count against sampled squared-norm allowance,
then screens with independent samples. The original Q1 estimate only sets a
provisional budget. The final pass evaluates **every cell from scratch**.

The [result directory](../data/artifacts/pde/gauss-initial/) contains one
complete first passing evaluation per case (`heat1.json` through `wave3.json`).
The CSV's `chosen_pass` is the original trial filename. In regional `plan`s,
`ends` are right time endpoints in units of 1/256; `grids` are ordered first
by slab, then lexicographically by spatial region, with time last in each shape.
Each tile stores the masses `[lower², Q, upper², allowance, volume]`. The
**top-level `Q` is already the square root** of the second total (`sqrt_Q`
in the CSV). `measurements.json` records hashes of the inputs, complete passes,
CUDA source and compiled kernels, plus grid choices, rejected trials and timings.
Verification checks the saved masses, coverage,
targets and timings against the CSV and reconstructs both table formats.

## Recompute on CUDA

The measured configuration was Linux, Python 3.11.13, PyTorch 2.12.0+cu130,
`cuda-bindings` 13.3.1, NVRTC 13.0.88, driver 610.57.04 and an A10 (SM 8.6).
Use a dedicated GPU, with `CUDA_VISIBLE_DEVICES` set to its full UUID from
`nvidia-smi -L`. From an activated virtual environment at the checkout root:

```sh
python -m pip install -e '.[test,gauss]'
: "${CUDA_VISIBLE_DEVICES:?set one idle A10 UUID}"
export CUDA_VISIBLE_DEVICES NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
netbounds-paper reproduce --case heat1-pde-gauss --device cuda --allow-full-pde --check
```

Replace `heat1` with `heat2`, `heat3`, `wave1`, `wave2` or `wave3` as needed.
The default evaluates the saved grid once, in batches of 4096. `--check`
requires the same mesh and FP32 results down to every tile, not the same
runtime. `same_cuda_binary` separately reports whether the compiled kernel
matches the recorded binary. Other environments may differ in the last bits. To repeat grid
selection and timing instead, or to run both original 1D controls, use new
output directories:

```sh
netbounds-paper reproduce --case heat1-pde-gauss --device cuda --allow-full-pde --gauss-search heat1-search --check
python -m netbounds.gauss.control q1-controls --allow-full-pde
```
