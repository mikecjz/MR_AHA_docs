# C / C++

```c
#include "mr_aha/mr_aha.h"

mr_config cfg;
mr_config_defaults(&cfg, MR_TRAJ_STACK);
cfg.n_dim[0] = 320; cfg.n_dim[1] = 320; cfg.n_dim[2] = 56;
cfg.phi2_dim[0] = 640; cfg.phi2_dim[1] = 640; cfg.phi2_dim[2] = 56;
cfg.L = 16; cfg.n_coils = 12;

mr_op_inputs in = {0};
in.d_SEs = d_SEs; in.d_phi2 = d_phi2; in.d_traj = d_traj;
in.Ntrajs = Ntrajs; in.Nkx = Nkx;               /* d_mask when masked */
mr_op_options opt;
mr_op_options_defaults(&opt);                   /* Toeplitz, current GPU */
/* opt.method = MR_OP_NUFFT; opt.devices = devs; opt.n_devices = 4; */

mr_op op;
mr_op_create(&cfg, &in, &opt, &op);             /* kernel computed here */
for (int it = 0; it < n_iter; ++it)
    mr_op_execute(op, d_x, d_AhAx);
mr_op_destroy(op);
```

* **Errors.** Every entry point returns `MR_SUCCESS` (0) or a negative `mr_status`.
  `mr_status_string` gives the category and `mr_last_error` the detailed, thread-local
  diagnostic.
* **Devices (CUDA).** Every array argument must live on the GPU the call runs on. See
  [Which GPU the arrays live on](#which-gpu-the-arrays-live-on-cuda) below.
* **Primitives.** The stateless single-GPU primitives `mr_calc_toep`, `mr_aha_plan_*` and
  `mr_aha_toeplitz` are available next to the operator object.
* **Linking.** Link against `mr_aha`, or use `target_link_libraries(your_target mr_aha)` after
  `add_subdirectory(MR_AHA)`.

[`examples/example_aha.cu`](https://github.com/mikecjz/MR_AHA/blob/main/examples/example_aha.cu) is a complete, self-contained program that
builds a synthetic stack-of-stars problem, checks the operator's Hermitian symmetry and compares
the two methods.

## Which GPU the arrays live on (CUDA)

Every call runs on one GPU, and every array argument must live there:

| Call | GPU it runs on |
|---|---|
| `mr_calc_mask`, `mr_calc_toep`, `mr_calc_toep_from_psf`, `mr_aha_toeplitz` | `cfg.gpu_device_id`, or the current device when it is `-1` |
| `mr_aha_plan_execute` | the plan's device, fixed by `mr_aha_plan_create`. With `-1` it is the device that was current then, and it stays so when another device is made current later. |
| `mr_op_create`, `mr_op_execute` | the operator's primary device: `cfg.gpu_device_id`, or the current device when it is `-1` |

Before it launches anything, each call asks the driver where every array lives
(`cudaPointerGetAttributes`). This is a host-side query of under a microsecond that does not
synchronize. An array on another GPU, or host memory the GPU cannot access, is refused:

* the call returns `MR_ERR_INVALID_ARG`;
* nothing is launched, and the caller's current device is unchanged;
* `mr_last_error` names the function, the array and both devices:

  ```text
  mr_op_execute: d_x is on CUDA device 0, but this call runs on device 1; allocate it there, or run on device 0
  ```

Managed memory (`cudaMallocManaged`) and page-locked host memory are accepted, and so is pageable
host memory on systems where the GPU can access it (HMM or ATS). The Metal backend has one GPU and
does not check.

```{note}
Before MR_AHA [#16](https://github.com/mikecjz/MR_AHA/pull/16), these calls did not check the
arrays. Arrays of another GPU made the kernels read invalid addresses, and the process aborted
with an illegal-address error that also corrupted the CUDA context.
```
