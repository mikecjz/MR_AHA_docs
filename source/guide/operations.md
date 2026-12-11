# The operations

The library offers its operations at two levels:

* **Packaged operation.** `create_op` builds the complete $A^H A$ operator once, and the object
  it returns is then applied as often as needed. It computes the kernel, keeps the sensitivity
  maps and every working buffer, and can be multi-GPU. Use it for reconstructions.
* **Standalone operations.** `calc_toep`, `AhA_Toeplitz` and `calc_mask` are the individual
  steps the packaged operator is built from, each available on its own. They are stateless and
  single-GPU: every call takes all its inputs and allocates its own buffers. They are for users
  who prefer granular control: inspecting or saving the kernel, reusing it across sessions, or
  building a pipeline of their own.

## Packaged operation: `create_op` and apply

::::{tab-set}

:::{tab-item} Python
:sync: python

```python
op = mr_aha.create_op(cfg, SEs, phi2, traj, ...)
AhAx = op(x)
```

:::

:::{tab-item} MATLAB
:sync: matlab

```matlab
op = mr_aha.create_op(SEs, phi2, traj, config, ...);
AhAx = op * x;
```

:::

:::{tab-item} C/C++
:sync: c

```c
mr_op_create(&cfg, &inputs, &options, &op);
mr_op_execute(op, d_x, d_AhAx);
```

:::

::::

`create_op` builds the one stateful object of the library: the complete operator
$x \mapsto A^H A x$. It is built once from the Gram blocks, the trajectory and the sensitivity
maps. Applying it then takes only $x$, as often as an iterative reconstruction needs. Two methods
evaluate the same operator:

* `method = 'toeplitz'` (default). The kernel `phi2_toep` is computed at creation
  ([`calc_toep`](#calc_toep--one-off-pre-computation)), and every application is the Toeplitz
  pipeline of [`AhA_Toeplitz`](#aha_toeplitz--the-hot-loop). This is the fast method. The kernel
  is its largest array.
* `method = 'nufft'`. Every application runs, per coil, a type-2 NUFFT, the Gram multiplication on
  the samples and a type-1 NUFFT (cufinufft, inside the library). It needs no kernel, so far less
  memory, and takes longer per application. It is the baseline the Toeplitz method is compared
  against.

Repeated applications of one Toeplitz operator give bitwise-identical results, because the kernel
is computed only once. Two operators built from the same inputs differ slightly, and the NUFFT method
differs slightly on every application; see [Reproducibility](#reproducibility).

By default the operator runs on the current GPU, at the same cost as the standalone operations
below. `devices` makes it multi-GPU on one node, with the coils split over the GPUs; see
[Multi-GPU](multi-gpu.md).

## Standalone operations

These are for users who prefer granular control over each step. You decide when the kernel is
computed, where it is stored and how it is applied. Each operation runs once, on the current GPU,
and keeps nothing between calls. They call the same C functions as `create_op` and compute the
same operator.

### `calc_toep` — one-off pre-computation

::::{tab-set}

:::{tab-item} Python
:sync: python

```python
phi2_toep = mr_aha.calc_toep(cfg, phi2, traj)          # unmasked
phi2_toep = mr_aha.calc_toep(cfg, phi2, traj, mask)    # masked
```

:::

:::{tab-item} MATLAB
:sync: matlab

```matlab
phi2_toep = calc_toep(phi2, traj, config);
```

:::

:::{tab-item} C/C++
:sync: c

```c
mr_calc_toep(&cfg, d_phi2, d_traj, Ntrajs, Nkx, d_mask, d_phi2_toep);
```

:::

::::

`calc_toep` turns the non-Cartesian Gram blocks $\Phi_2 = \Phi\Phi^H$ into the Cartesian
block-diagonal multiplier used by the operator. There is one $L \times L$ Gram block per
trajectory (`Phi_rt(:,idx) * Phi_rt(:,idx)'`, see
[Gram blocks](conventions.md#gram-blocks)). The steps are:

1. pack each block into a triangle;
2. type-1 cufinufft onto the upsampled grid;
3. centered inverse FFT;
4. optional mask gather.

Two calls of `calc_toep` with the same inputs return kernels that differ at the single-precision
rounding level (about $10^{-7}$ relative to the peak). Compute the kernel once and reuse it when you
need bitwise-identical results; see [Reproducibility](#reproducibility).

The packaged Toeplitz operator calls `calc_toep` internally. A multi-GPU operator spreads the $(L^2+L)/2$ independent triangular components over the
GPUs; see [Multi-GPU](multi-gpu.md).

### `AhA_Toeplitz` — the hot loop

::::{tab-set}

:::{tab-item} Python
:sync: python

```python
AhAx = mr_aha.aha_toeplitz(cfg, x, SEs, phi2_toep)
AhAx = mr_aha.aha_toeplitz(cfg, x, SEs, phi2_toep, mask)
```

:::

:::{tab-item} MATLAB
:sync: matlab

```matlab
AhAx = AhA_Toeplitz(x, SEs, phi2_toep, config);
AhAx = AhA_Toeplitz(x, SEs, phi2_toep, config, mask);
```

:::

:::{tab-item} C/C++
:sync: c

```c
mr_aha_toeplitz(&cfg, d_x, d_SEs, d_phi2_toep, d_mask, d_AhAx);   /* d_mask = NULL when unmasked */
```

:::

::::

For every coil:

1. multiply by the sensitivity map;
2. zero-pad onto the upsampled grid;
3. FFT;
4. at each k-space location, multiply the rank coefficients, as a row vector from the right, by
   that location's Hermitian $L \times L$ block ($v \leftarrow v\,B$);
5. inverse FFT;
6. crop;
7. multiply by the adjoint sensitivity map and accumulate.

No NUFFT is evaluated here, which is the whole point of the Toeplitz embedding. The packaged
operator applies the same pipeline, with its buffers kept between applications.

### `calc_mask` — automatic mask for the masked operator

::::{tab-set}

:::{tab-item} Python
:sync: python

```python
mask = mr_aha.calc_mask(cfg, traj)
```

:::

:::{tab-item} MATLAB
:sync: matlab

```matlab
mask = calc_mask(traj, config);
```

:::

:::{tab-item} C/C++
:sync: c

```c
mr_calc_mask(&cfg, d_traj, Ntrajs, Nkx, d_mask, &num_masked);
```

:::

::::

`calc_mask` derives the upsampled k-space locations worth keeping from the trajectory alone: it
keeps every grid location within `config.mask_radius` (default 2) cells of a sample. A masked
operator from MATLAB's `mr_aha.create_op` calls it when no mask is given; in Python and C, pass
its result to `create_op`. See [Masking](masking.md).

### `aha_nufft_plan` — reference without Toeplitz

::::{tab-set}

:::{tab-item} Python
:sync: python

```python
plan = mr_aha.aha_nufft_plan(cfg, traj)        # once per trajectory
AhAx = plan.apply(x, SEs, phi2)                # every application; plan.execute is an alias
```

:::

:::{tab-item} MATLAB
:sync: matlab

```matlab
plan = aha_nufft_plan(traj, config);            % once per trajectory
AhAx = plan.apply(x, SEs, phi2);                % every application; plan.execute is an alias
delete(plan);                                   % frees the cufinufft plans
```

:::

::::

`aha_nufft_plan` has the same name and the same two steps in both languages: create a plan
object for the trajectory, then apply it. For a single application, `mr_aha.aha_nufft` (Python)
and `AhA_cufinufft` (MATLAB) build a plan, apply it once and release it.

This is the same operator evaluated without the Toeplitz embedding, coil by coil: type-2
cufinufft, one $L\times L$ block per readout, type-1 cufinufft. It is pure MATLAB / CuPy on top of
finufft's own interfaces and uses no MR_AHA C code. That makes it the **independent reference**
the tests validate both methods of the operator against (`method = 'nufft'` runs the same
algorithm inside the library). All three agree to $\sim 10^{-6}$.

**Why a plan.** A NUFFT spends part of its time on set-up that depends only on the trajectory:
cufinufft sorts the non-uniform points into bins on its fine grid, chooses the spreading
parameters for the requested `eps`, and allocates its work arrays. The plan does this once, for
one type-2 and one type-1 transform, and every application then only spreads, transforms and
interpolates. The one-shot functions repeat the set-up on every call, so inside an iterative
reconstruction build the plan once and reuse it. The Toeplitz path needs no plan per application, because
`calc_toep` uses the trajectory once and the result, `phi2_toep`, lives on a Cartesian grid.

## Reproducibility

The type-1 NUFFT is not bitwise reproducible. cufinufft spreads the non-uniform points onto the
grid with atomic adds, so the order of the floating-point additions changes from run to run. Two
runs with identical inputs therefore differ at the single-precision rounding level, about
$2 \times 10^{-7}$ relative to the peak, well below the default tolerance `eps = 1e-6`. This holds
for every cufinufft `gpu_method`, so choosing a method in `nufft_opts` does not remove it. In double
precision the same differences are about $10^{-15}$.

The type-1 NUFFT runs in different places for the two methods:

| what you repeat | bitwise identical? |
|---|---|
| `aha_toeplitz` / `AhA_Toeplitz` with the same kernel `phi2_toep` | yes |
| applying the same Toeplitz operator from `create_op` | yes, the kernel is computed once at creation |
| `calc_toep` | no, every call evaluates a type-1 NUFFT |
| `create_op` with `method = 'toeplitz'`, a new operator each time | no, every operator computes its own kernel |
| applying an operator with `method = 'nufft'`, or `aha_nufft_plan` | no, every application evaluates a type-1 NUFFT |

An iterative reconstruction such as CG amplifies these last-bit differences over its iterations, so
two reconstructions of the same data can differ by more than $10^{-7}$. This is expected
floating-point behavior, not an error in the operator.

These results were measured on one GPU (a TITAN RTX).

**Bitwise-identical results.** Compute the Toeplitz kernel once, save it if the results must be
reproducible across sessions, and apply it with the standalone Toeplitz operation:

::::{tab-set}

:::{tab-item} Python
:sync: python

```python
phi2_toep = mr_aha.calc_toep(cfg, phi2, traj)       # once; save it to reuse it later
AhAx = mr_aha.aha_toeplitz(cfg, x, SEs, phi2_toep)  # bitwise identical on every call
```

:::

:::{tab-item} MATLAB
:sync: matlab

```matlab
phi2_toep = calc_toep(phi2, traj, config);          % once; save it to reuse it later
AhAx = AhA_Toeplitz(x, SEs, phi2_toep, config);     % bitwise identical on every call
```

:::

:::{tab-item} C/C++
:sync: c

```c
mr_calc_toep(&cfg, d_phi2, d_traj, Ntrajs, Nkx, d_mask, d_phi2_toep);   /* once */
mr_aha_toeplitz(&cfg, d_x, d_SEs, d_phi2_toep, d_mask, d_AhAx);         /* bitwise identical */
```

:::

::::

Within one session, keeping one operator from `create_op` and applying it repeatedly gives the
same guarantee. The NUFFT method has no such workaround: a deterministic spreader would need changes
inside cufinufft and would be slower.
