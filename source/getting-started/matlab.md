# MATLAB

Put both `matlab/` and `build/matlab/` on the MATLAB path. Then create the operator once and
apply it as often as needed:

```matlab
config = mr_default_config('stack', [320 320 56], 16);

op = mr_aha.create_op(SEs, phi2, traj, config);   % once: kernel computed here
for it = 1:n_iter
    AhAx = op * x;                                   % inside the CG loop (or op.apply(x))
end
delete(op);                                          % frees the GPU memory
```

`create_op` takes name-value options (see `help mr_aha`):

| Option | Values |
|---|---|
| `'method'` | `'toeplitz'` (default) or `'nufft'` |
| `'devices'` | `[]` (the current GPU), `'all'`, or 1-based `gpuDevice` indices; see [Multi-GPU](../guide/multi-gpu.md) |
| `'mask'` | the mask of a masked operator |
| `'toep_dist'`, `'share_primary'` | multi-GPU options; see [Multi-GPU](../guide/multi-gpu.md) |
| `'nufft_opts'` | options of the NUFFT method |

## Masked operator

The mask is derived from the trajectory:

```matlab
config = mr_default_config('stack', [320 320 56], 16, 'is_masked', true);
mask   = calc_mask(traj, config);                    % 1-based int64 gpuArray
op     = mr_aha.create_op(SEs, phi2, traj, config, 'mask', mask);
```

## Low-level primitives

The stateless single-GPU primitives are `Om = calc_toep(phi2, traj, config)` and
`AhAx = AhA_Toeplitz(x, SEs, Om, config[, mask])`.

## NUFFT reference

The reference needs `-DMR_AHA_BUILD_CUFINUFFT_MATLAB=ON` and `build/finufft/matlab` on the path,
or any other cufinufft MATLAB installation:

```matlab
plan = aha_nufft_plan(traj, config);            % once: plans + point sorting
AhAx = plan.apply(x, SEs, phi2);                % or plan.execute(x, SEs, phi2)
delete(plan);
```

## Devices (CUDA)

gpuArrays, and the outputs the MEX files create, always live on MATLAB's current `gpuDevice`, so
the library runs there too. Two errors refuse a call that would run on another GPU:

| Error | Raised by | When |
|---|---|---|
| `MR_AHA:<function>:wrongDevice` | `calc_toep`, `calc_mask`, `AhA_Toeplitz` | `config.gpu_device_id` is not `-1` and not the current GPU's CUDA ordinal, `gpuDevice().Index - 1` |
| `MR_AHA:<function>:deviceChanged` | `calc_toep`, `calc_mask`, `AhA_Toeplitz`, `mr_aha.create_op` | a gpuArray argument was created before `gpuDevice(k)` selected another GPU or before `reset(gpuDevice)` |

`<function>` is the function that raised it, and `mr_aha` for `mr_aha.create_op`. Both are raised
before anything runs, and the current GPU is unchanged. To run on another GPU, select it with
`gpuDevice(k)`, create the arrays again there, and leave `config.gpu_device_id` at `-1` (the
default of `mr_default_config`):

```matlab
gpuDevice(3);                                   % CUDA device 2
phi2 = gpuArray(phi2_host); traj = gpuArray(traj_host);
Om   = calc_toep(phi2, traj, config);           % config.gpu_device_id = -1 (or 2)
```

An operator created with `mr_aha.create_op` raises `MR_AHA:mr_aha:deviceChanged` or
`MR_AHA:mr_aha:deviceReset` from `apply` instead (see [Multi-GPU](../guide/multi-gpu.md)), and
`aha_nufft_plan` raises `MR_AHA:nufft:*` (see
[Operations](../guide/operations.md#aha-nufft-plan-reference-without-toeplitz)). On Apple silicon
there is one GPU and nothing is checked.

## What the wrappers do

The `.m` wrappers:

* move host arrays to the GPU and cast them to complex `single`;
* derive `n_coils` from `size(SEs)`;
* convert the 1-based mask to the 0-based `int64` mask the gateway expects.

Call `AhA_Toeplitz_mex` / `calc_toep_mex` directly only if you want to skip that.

```{note}
MATLAB must have initialized its GPU before the first MEX call. Running `gpuDevice(1)`, or
creating any `gpuArray`, is enough. The wrappers do this implicitly by moving their inputs.
```

## Apple silicon

On Apple silicon the same functions take ordinary MATLAB arrays, and no Parallel Computing
Toolbox is needed. `calc_toep`, `mr_aha.create_op` and `aha_nufft_plan` run their NUFFTs through
MATLAB's Python interface. See [Apple silicon](../guide/apple-silicon.md).
