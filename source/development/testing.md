# Testing

The tests are scripts in `tests/` of MR_AHA. They run against whatever library the Python
package or the MATLAB path loads (`MR_AHA_LIBRARY` selects a specific build) and work on both
backends: arrays are CuPy arrays on CUDA and NumPy arrays on Metal.

## Reference checks

```bash
MR_AHA_LIBRARY=build/lib/libmr_aha_c.so python tests/check_reference.py
python tests/check_reference.py --stages aha --cases 2d_50x40_L3_c3
matlab -batch "run('tests/run_matlab_tests.m')"
```

`tests/check_reference.py` re-runs every public function on stored inputs and compares the
outputs with stored CUDA results. The stages can be checked separately, which is how a new
backend is validated piece by piece:

| Stage | What is compared |
|---|---|
| `aha` | `aha_toeplitz` with each stored kernel (lower/upper, unmasked and masked) |
| `toep` | `calc_toep` on the stored Gram blocks and trajectory |
| `mask` | `calc_mask` (the mask must match exactly) |
| `nufft` | the NUFFT reference operator `aha_nufft_plan` |
| `op` | `create_op` with both methods |

`tests/check_reference_matlab.m` does the same through the MATLAB interface;
`tests/run_matlab_tests.m` puts the library on the path and runs it together with
`check_op_matlab`.

The reference files (`data/ref_mlx/*.npz`) are written by `tests/make_reference.py` from the
CUDA backend: small synthetic cases covering the three trajectory types, odd and even sizes,
odd upsampled sizes, and `L` in {1, 3, 4}, plus one case on real 2D radial data.
`tests/export_reference_mat.py` converts them to `.mat` files for MATLAB. The data files are
not part of the repository; generate them on a CUDA machine:

```bash
python tests/make_reference.py            # generate and verify
python tests/export_reference_mat.py      # for the MATLAB checks
```

## The operator object

```bash
CUDA_VISIBLE_DEVICES=1 python tests/check_op.py            # one GPU
python tests/check_op.py --devices 0 1 2 3 [--quick]       # multi-GPU
```

`tests/check_op.py` (CUDA) checks `create_op` against the stateless primitives and the
independent NUFFT reference on random 2D, stack and 3D problems.

On one GPU:

* a Toeplitz operator with an injected kernel is bit-identical to `aha_toeplitz`;
* with its own kernel it matches `calc_toep` and `aha_toeplitz` to cufinufft's run-to-run noise;
* the NUFFT method matches `aha_nufft_plan` to `1e-5`.

Multi-GPU, it checks every `toep_dist`, the remainder split by rank, the kernel copies on
every GPU, memory leaks, and a forced allocation failure on another GPU.

Before the multi-GPU checks, `array_device` keeps the first of `--devices` current and puts the
arrays on the second. It checks that:

* `calc_mask`, `calc_toep`, `aha_toeplitz` and `create_op` (both methods) raise `ValueError`
  naming both devices;
* a raw `mr_aha_toeplitz` call through ctypes, which skips the Python checks, raises `MRError`
  from the library's own check;
* with `gpu_device_id` set to the second device, the outputs of `calc_mask`, `calc_toep` and
  `aha_toeplitz` are allocated there and match the same calls made with that device current;
* an operator created with that `gpu_device_id` runs there, and refuses `x` or `out` from the
  current device;
* the current device is unchanged.

After the multi-GPU checks, `nufft_plan_device` selects a device other than CUDA device 0 and
checks that `aha_nufft_plan`:

* allocates only on that device (found from a probe allocation in `nvidia-smi`, so the check
  does not depend on device ordering);
* reports it as `plan.device`;
* matches `create_op(..., method="nufft")` to `TOL_REF`;
* raises `RuntimeError` from `apply` with another device current, and `ValueError` for an array
  from another device.

```matlab
check_op_matlab                                  % multi-GPU checks if several GPUs are visible
check_op_matlab('multi', true, 'primary', 3, 'device_sets', {[3 4]})
```

`tests/check_op_matlab.m` is the MATLAB counterpart. By default (`'multi'`, `'auto'`) it runs
its multi-GPU checks only when more than one GPU is visible. `'primary'` selects the
`gpuDevice` the single-GPU checks run on, and `'device_sets'` the GPU sets of the multi-GPU
checks. When cufinufft's MATLAB interface is on the path, the multi-GPU checks also select a
GPU other than CUDA device 0 and check that `aha_nufft_plan`:

* allocates only on that GPU (found from a probe allocation in `nvidia-smi`, so the check does
  not depend on device ordering);
* reports it as `plan.device`;
* gives the same result through `AhA_cufinufft` as `create_op(..., 'method', 'nufft')`, to
  `1e-5`;
* raises `MR_AHA:nufft:deviceChanged` and `MR_AHA:nufft:deviceReset`.

With `'device_change'` on (the default), the multi-GPU checks also check the
[device errors](../getting-started/matlab.md#devices-cuda):

* `calc_mask`, `calc_toep` and `AhA_Toeplitz` raise `MR_AHA:<function>:wrongDevice` for a
  `config.gpu_device_id` of another GPU, and the current GPU is unchanged;
* with `config.gpu_device_id` set to the current GPU, they give the same results as with `-1`;
* after `gpuDevice(k)` selects another GPU, `calc_mask`, `calc_toep`, `AhA_Toeplitz` and
  `mr_aha.create_op` raise `MR_AHA:<function>:deviceChanged` for the old gpuArrays.

## C tests

```bash
cmake -S . -B build -DMR_AHA_BUILD_TESTS=ON && cmake --build build -j
cd build && ctest --output-on-failure
CUDA_VISIBLE_DEVICES=3,6 ctest --output-on-failure      # choose the two GPUs
```

`MR_AHA_BUILD_TESTS` (CUDA only, default `OFF`) builds the C tests, which `ctest` runs from the
build directory. `tests/check_device.cu` (`check_device`) checks the
[array-location rules](../getting-started/c.md#which-gpu-the-arrays-live-on-cuda) of the C API on
CUDA devices 0 and 1, with device 0 current. It needs two visible GPUs and is reported as skipped
with fewer. It checks that:

* every entry point that takes arrays returns `MR_ERR_INVALID_ARG` for an input or output on the
  other GPU, with both devices in `mr_last_error`, and leaves the current device unchanged. This
  holds with `gpu_device_id = -1` and with `gpu_device_id = 1`;
* the same calls succeed with `gpu_device_id = 1` and all arrays on device 1;
* a plan created with `-1` while device 1 is current stays bound to device 1, and refuses arrays
  of device 0 and pageable host memory;
* an operator runs on its primary device, and `mr_op_execute` refuses `x` or the output from
  another device, and pageable host memory;
* both devices report no error after the refused calls, since nothing was launched.

## Block-diagonal kernels

```bash
python tests/check_bd_kernels.py
```

Both backends use block-diagonal kernels specialized on `L`. For larger ranks the CUDA backend
uses tiled kernels (31 to 512) and the Metal backend falls back to generic kernels. This test
applies the operator with the optimized and the generic kernels on random inputs for many ranks
(up to 130 on CUDA), both triangulations, unmasked and masked, with several coil-group sizes,
and checks that they agree to single-precision rounding. On CUDA it also forces the tiled
kernels at every rank, with coil batches of 1, 2 and 4.
