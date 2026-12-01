# The block-diagonal kernels of the CUDA $A^H A$ operator

This report explains the two kernel families that run the block-diagonal stage of MR_AHA's CUDA
operator:

- the **kernels specialized on $L$**, `mr_k_bd_dense_t<L, PAIR>` and `mr_k_bd_masked_t<L, PAIR>`
  in `src/cuda/mr_kernels_bd.cu`;
- the **tiled kernel**, `mr_k_bdt<NC, OPT, MASKED>` in `src/cuda/mr_kernels_bdt.cu`.

It walks through both kernels step by step, following the source. The companion slide deck,
[`block-diagonal-kernels-slides.html`](block-diagonal-kernels-slides.html), shows the same steps
as illustrations. Open it in a browser and use the arrow keys.

The report describes the code at `mikecjz/MR_AHA` `main`, commit `7afc8f7` (merge of PR #14,
"Lower specialized block-diagonal limits to L = 16 (CUDA) and L = 5 (Metal)"). File paths are
relative to the code repository.

**Contents**

1. [Summary](#1-summary)
2. [The bottleneck in plain language](#2-the-bottleneck-in-plain-language)
3. [What the stage computes](#3-what-the-stage-computes)
4. [Which kernel runs](#4-which-kernel-runs)
5. [The kernels specialized on L, step by step](#5-the-kernels-specialized-on-l-step-by-step)
6. [The tiled kernel, step by step](#6-the-tiled-kernel-step-by-step)
7. [Side by side](#7-side-by-side)
8. [The Metal backend](#8-the-metal-backend)
9. [Verification and tuning knobs](#9-verification-and-tuning-knobs)
10. [Source map](#10-source-map)
11. [Notes for the maintainers](#11-notes-for-the-maintainers)

---

## 1. Summary

The block-diagonal stage multiplies, at every point of the upsampled k-space grid, a short
vector of $L$ numbers by a small $L \times L$ matrix. The matrices are stored in `phi2_toep`, the
largest array of the operator. The stage does little arithmetic for every byte it reads, so its
speed is set by how many bytes it moves from GPU memory, not by how fast the GPU computes.

Both kernel families follow the same three rules:

1. **Read each stored matrix element once per pass.** The matrix is Hermitian, so only one
   triangle is stored. One load of $A_{rc}$ feeds two outputs, $y_c$ directly and $y_r$ through
   the complex conjugate.
2. **Keep the per-location vectors close to the arithmetic.** The specialized kernels keep them
   in registers. The tiled kernel keeps them in shared memory and the running sums in
   registers.
3. **Serve several coils with one read of `phi2_toep`.** The specialized kernels process two
   coils per pass over the triangle. The tiled kernel processes up to four.

They differ in how they organize the work:

| | Specialized on $L$ | Tiled |
|---|---|---|
| Used for | $1 \le L \le 16$ | $17 \le L \le 512$ |
| Work of one thread | one grid location, all $L$ outputs | one grid location, every $G$-th output |
| Vectors live in | registers | shared memory |
| `phi2_toep` path | DRAM → registers, element by element | DRAM → shared memory, panel by panel |
| Coils per pass | 2 (coil pairs) | 1, 2 or 4 (coil batch) |
| Compile-time parameters | $L$, `PAIR` | `NC`, `OPT`, `MASKED` |

On the `2d72` problem ($L = 72$, 12 coils, 320² image), replacing the generic kernels by the tiled
kernel takes one $A^H A$ on an H100 from 335 ms to 36 ms unmasked and from 166 ms to 33 ms masked
(file comment of `mr_kernels_bdt.cu`).

---

## 2. The bottleneck in plain language

This section needs no GPU background. Terms are defined as they come up, and the glossary at the
end of the section collects them.

### 2.1 The job

Think of the operator as a kitchen that has to prepare millions of small dishes. Each dish is
one point of the k-space grid. For each dish the cook takes $L$ ingredients (the data vector of
that point) and combines them following a recipe card that is specific to that point (its
$L \times L$ matrix). The result is $L$ new values that replace the old ones.

The combining itself is quick: a few multiplications and additions. What takes time is
**fetching the recipe cards.** They are kept in a warehouse down the hall, the GPU's main memory
(**DRAM**). The warehouse is large, but every trip to it is slow compared with the cooking.

### 2.2 Why the recipe cards dominate

A recipe card is much larger than the ingredients it applies to:

| Rank $L$ | Data values per point (in + out) | Matrix values stored per point |
|---:|---:|---:|
| 12 | 12 + 12 = 24 | 78 |
| 72 | 72 + 72 = 144 | 2628 |

The matrix of one point stores $(L^2 + L)/2$ numbers (only half of it is kept, see §3). For the
stack-of-stars benchmark problem at $L = 12$, all the cards together, the array `phi2_toep`, take
14.3 GB. Every application of the operator has to read through them.

So the GPU spends most of the stage **waiting for data, not computing**. A task like this is
called **memory-bound**: making the arithmetic faster changes nothing, only moving fewer bytes
helps.

### 2.3 What the original (generic) kernels did wrong

The library first had one general-purpose kernel for every $L$. It wasted trips to the warehouse
in three ways:

1. **Every card was fetched twice.** The matrix is symmetric in a specific sense (Hermitian):
   the entry at row $r$, column $c$ determines the one at row $c$, column $r$. Only half is
   stored. The generic kernel computed one output at a time and rebuilt a full column each time,
   so it fetched almost every stored entry twice.
2. **One coil at a time.** An MRI scan has several receive coils, typically 8 to 32, and each
   coil's data uses the *same* recipe cards. The generic kernel handled one coil per pass, so
   the whole 14 GB card collection was read once per coil.
3. **Too few cooks at once.** A GPU hides the warehouse delay by having many cooks
   (**threads**) waiting for deliveries at the same time. In the generic kernel each cook needed
   a private patch of counter space (**shared memory**) for its $L$ ingredients. At large $L$,
   few cooks fit at the counter, so few requests were in flight and the delivery capacity of the
   memory (**bandwidth**) sat partly unused.

### 2.4 How the kernels specialized on $L$ fix it

For small $L$, a cook can hold all the ingredients in hand. In GPU terms, the vectors fit in
**registers**, the tiny and very fast storage that belongs to each thread.

- **A cook per dish, ingredients in hand.** The code is compiled separately for every
  $L = 1, \ldots, 16$. Because the compiler knows $L$, it can give each value its own register.
  No counter space is needed, so many cooks work at once.
- **Each card read once, used twice.** The cook reads the stored half of the card entry by
  entry. Each entry is applied right away to both places where it belongs: once as is and once
  mirrored.
- **Two coils per read.** The cook holds the ingredients of two coils at once and applies each
  card entry to both. Two coils cost one trip. Cards just fetched for one pair are still in the
  nearby cache (**L2 cache**, a small fast memory between the warehouse and the cooks) when the
  same cook does the next pair.

This stops working above about $L = 16$: the hands are full, and the compiler starts putting
values back into slow memory (**spilling**).

### 2.5 How the tiled kernel fixes it

For large $L$, a team approach works better. A **thread block** of 256 cooks shares a section of
counter space and works on a **tile** of 16 neighboring dishes together.

- **Bulk deliveries.** Instead of each cook fetching cards for its own dish, the team fetches a
  whole **panel** of card entries (several columns of the stored triangle) for all 16 dishes in
  one go, and lays it out on the shared counter. Neighboring dishes have neighboring cards in the
  warehouse, so the delivery is one efficient run, not scattered trips (a **coalesced** access).
- **Split the outputs.** Each cook is responsible for one dish and a few of its $L$ outputs.
  It reads what it needs from the counter and keeps only its running sums in hand.
- **Up to four coils per delivery.** The ingredients of up to four coils sit on the counter, and
  every panel is used for all of them before the next panel is fetched.
- **Each card entry still fetched once.** Every stored entry is delivered once per batch of
  coils and read from the counter by the (at most) two cooks whose outputs it feeds.

### 2.6 Glossary

| Term | Meaning here |
|---|---|
| DRAM, global memory | The GPU's main memory: large (tens of GB), slow to reach. |
| L2 cache | A smaller, faster memory that keeps recently read data close to the processors. |
| Shared memory | A small fast memory (tens to a couple hundred KB) shared by the threads of one block. |
| Register | The fastest storage, private to one thread; a few hundred per thread at most. |
| Thread | One worker; runs the kernel code for its own piece of the data. |
| Warp | A group of 32 threads that execute in lockstep. |
| Thread block | A group of threads (256 here) that share shared memory and can wait for each other. |
| Bandwidth | How many bytes per second memory can deliver. |
| Memory-bound | Limited by bandwidth, not by arithmetic speed. |
| Coalesced access | Neighboring threads read neighboring addresses, so the hardware merges them into few large transfers. |
| Spilling | The compiler runs out of registers and moves values to (slow) local memory. |
| Occupancy | How many threads are resident on a processor at once; more means more memory requests in flight. |

---

## 3. What the stage computes

The operator applies, per coil $c$,

```
pad × S_c  →  forward FFT  →  block-diagonal multiply  →  inverse FFT  →  crop × conj(S_c)
```

With the generic kernels the block-diagonal multiply took 45 % of the GPU time on a TITAN RTX
(stack-of-stars problem; see `source/background/performance.md` §1 in the docs repo).

**The product.** At every location of the upsampled $M_x \times M_y \times M_z$ grid, the length-$L$
row vector $v$ (one value per rank, for one coil) is multiplied from the right by the Hermitian
$L \times L$ block $A$ of that location:

$$
y_o = \sum_{r=0}^{L-1} v_r \, A_{ro}, \qquad A_{or} = \overline{A_{ro}} .
$$

The result $y$ overwrites $v$ in place.

**Packed triangle.** Only one triangle of $A$, with the diagonal, is stored, column by column.
`mr_tri_offset` (`src/cuda/mr_internal.cuh`) gives the packed offset $t$ of element $(r, c)$:

| Triangle (`dims.tri_upper`) | Column $c$ holds rows | Offset of $(r, c)$ |
|---|---|---|
| upper (1) | $0 \ldots c$ | $c(c+1)/2 + r$ |
| lower (0) | $c \ldots L-1$ | $cL - c(c-1)/2 + (r - c)$ |

For $L = 4$, upper, the ten stored elements in packed order are:

```
          c=0   c=1   c=2   c=3
   r=0  [ t0    t1    t3    t6 ]
   r=1  [  ·    t2    t4    t7 ]
   r=2  [  ·     ·    t5    t8 ]
   r=3  [  ·     ·     ·    t9 ]      · = conjugate of the mirrored element
```

**Memory layout.**

- `d_pad`, the working grids: `[Mx, My, Mz, L, ncoil]`, natural (FFT) order, location fastest.
  Rank `l` of coil `s` at location `i` is at `d_pad[i + vstride * (l + L * s)]`
  (`mr_bd_range`, `src/cuda/mr_kernels.cuh`).
- `phi2_toep`, dense: `[Mx, My, Mz, (L²+L)/2]`, **centered** order, location fastest. Packed
  component $t$ of location $k$ is at `phi2_toep[k + t * pad_size]`.
- `phi2_toep`, masked: `[num_masked, (L²+L)/2]`, one column per retained location.

Because the location index runs fastest in both arrays, threads that handle consecutive
locations read consecutive addresses for the same rank or packed component. Both kernel
families are built around that fact.

**Natural vs centered order.** The grids are in FFT order, `phi2_toep` is centered. A kernel
converts the natural index `j` of each axis with `mr_nat2cent(j, M, c)`, which returns
`j + c`, wrapped modulo `M` (`c` = `dims.c_m[d]`). For the masked layout, `mr_k_mask_inverse`
builds an `int32` map `d_inv[Mx, My, Mz]` once per plan: the mask column of each grid location,
or $-1$ outside the mask.

---

## 4. Which kernel runs

`mr_aha_plan_create` (`src/cuda/mr_aha.cu`) picks the family once per plan through
`mr_bd_lookup(L)` (`src/cuda/mr_kernels_bd.cu`):

| Condition | Kernels |
|---|---|
| $1 \le L \le 16$ (`MR_BD_MAX_L`) | specialized, coil pairs (`MR_BD_PAIR_MAX_L` = 16) |
| $17 \le L \le 512$ (`MR_BDT_MAX_L`), or any $L \le 512$ with `MR_AHA_CUDA_TILED_BD=1` | tiled |
| $L > 512$, a mask of more than $2^{31} - 1$ locations, or `MR_AHA_CUDA_GENERIC_BD=1` | generic (`mr_k_blockdiag_dense` / `_masked`, `src/cuda/mr_kernels.cu`) |

The specialized limit of 16 comes from the MRAHA-15 sweep (whole $A^H A$, $L = 1 \ldots 32$, 2D
384²/8 coils and 256²/16 coils, masked and unmasked). The tiled kernel is faster from $L = 9$–$11$ on
TITAN RTX, RTX 5090 and L40S, from $L = 17$–$18$ on A100 and H100, and on every GPU above
$L = 17$, by 1.7–2.7× at $L = 30$. A limit of 16 is within 18 % of the best choice on all of them
(comment on `MR_BD_MAX_L`, `src/cuda/mr_kernels.cuh`).

Both families share one contract and two launchers, `mr_bd_launch_dense` and
`mr_bd_launch_masked` (`src/cuda/mr_kernels_bdt.cu`):

- in place on the padded grids;
- a whole **coil group** per launch (default 4 coils, `MR_AHA_CUDA_COIL_GROUP`; the grids of a
  group sit side by side and share one batched cuFFT);
- masked mode through `d_inv`, without the compact buffer, memset and scatter pass of the
  generic path;
- an optional location range `mr_bd_range{loc0, nloc, vstride}`, which the multi-GPU operator
  uses to apply the stage to its slab of k-space.

---

## 5. The kernels specialized on L, step by step

Source: `mr_k_bd_dense_t<L, PAIR>`, `mr_k_bd_masked_t<L, PAIR>` and the device helper
`mr_block_apply<L, NC>`, all in `src/cuda/mr_kernels_bd.cu`. They are ports of the Metal kernels
`mr_k_bd_dense<L>` / `mr_k_bd_masked<L>`.

### 5.1 Compile time: one kernel per rank

`mr_bd_lookup` contains a `switch` with `MR_BD_CASE(1)` … `MR_BD_CASE(16)`. Each case takes the
address of `mr_k_bd_dense_t<L, MR_BD_PAIR(L)>` and its masked twin, which makes `nvcc` compile
32 kernels. Because $L$ is a template parameter:

- the arrays `v[NC][L]` and `y[NC][L]` have constant sizes;
- every loop over ranks and over the triangle is fully unrolled (`#pragma unroll`);
- after unrolling, every array index is a constant, so each array element becomes a register.

A run-time index would force the arrays into local memory, which lives in DRAM. That is why the
walk in §5.4 is written so that every index is a constant.

### 5.2 Launch: one thread per grid location

The launcher uses `grid = ceil(nloc / threads)` blocks of `threads` threads
(`MR_BD_THREADS` = 256 by default, `MR_AHA_CUDA_BD_THREADS` between 32 and 256 to tune), no shared
memory. Thread `tid` handles location `loc = rg.loc0 + tid`.

### 5.3 Step 1: find this location's block

Dense kernel: split `loc` into `(j0, j1, j2)`, convert each with `mr_nat2cent`, and form the
centered linear index `pc`. The block starts at `base = d_phi2_toep + pc`, and its packed
component $t$ is at `base[t * pad_size]`.

Masked kernel: `m = d_inv[rg.loc0 + tid]`. If `m < 0`, the location is outside the mask: the
thread writes zeros to all $L$ ranks of all coils and returns. This replaces the memset of the
generic path. Otherwise `base = d_phi2_toep + m`, with stride `num_masked`.

### 5.4 Step 2: load the vectors of a coil pair

With `PAIR` set (every specialized rank today), the thread processes the coils of the group two at
a time. For coils `s` and `s + 1` it loads

```
v[0][l] = g[padn * l]           (coil s,     rank l)
v[1][l] = g[slot + padn * l]    (coil s + 1, rank l)
```

with `padn = rg.vstride` and `slot = padn * L`. For a fixed rank, consecutive threads read
consecutive addresses, so these loads are coalesced.

### 5.5 Step 3: walk the stored triangle once

`mr_block_apply<L, NC>` zeroes `y`, then visits the stored elements in packed order with a
pointer `bp` that advances by `stride` after each load. For element $(r, c)$ (macro
`MR_BD_ELEMENT`):

$$
a = A_{rc}; \qquad
y_c \mathrel{+}= a\, v_r; \qquad
y_r \mathrel{+}= \overline{a}\, v_c \quad \text{(only if } r \ne c\text{)}
$$

for each of the `NC` coils. The test `r != c` is resolved at compile time. Both triangle
orientations are compiled in and selected by `dims.tri_upper`, which is the same for all threads,
so the branch never diverges.

Worked example, $L = 3$, upper, one coil (six loads):

| Load | Element | Adds to $y_0$ | Adds to $y_1$ | Adds to $y_2$ |
|---|---|---|---|---|
| t0 | $(0,0)$ | $A_{00} v_0$ | | |
| t1 | $(0,1)$ | $\overline{A_{01}} v_1$ | $A_{01} v_0$ | |
| t2 | $(1,1)$ | | $A_{11} v_1$ | |
| t3 | $(0,2)$ | $\overline{A_{02}} v_2$ | | $A_{02} v_0$ |
| t4 | $(1,2)$ | | $\overline{A_{12}} v_2$ | $A_{12} v_1$ |
| t5 | $(2,2)$ | | | $A_{22} v_2$ |

After six loads, every output has all three terms of $y_o = \sum_r v_r A_{ro}$. The generic kernel
needs nine loads for the same result. With two coils, each load feeds four updates.

**Register pressure.** Fully unrolled, the walk is a straight line of $(L^2+L)/2$ loads. Left
alone, the compiler issues many loads far ahead of their use and spills from $L = 11$ on (sm_75).
An empty `asm volatile("" ::: "memory")` at the start of every column stops loads from moving
across columns, while loads within a column still overlap. With `-Xptxas -v` this gives no spills
for coil pairs up to $L = 16$ on sm_75 and sm_90, except $L = 14$ dense on sm_75 (84 bytes).
Two coils' input and output vectors take $8L$ 32-bit registers, which is why pairs stop at
`MR_BD_PAIR_MAX_L`.

### 5.6 Step 4: write back, then the next pair

The thread stores `y[0][l]` and `y[1][l]` over the inputs. This is safe in place, because no
other thread touches this location. It then moves to the next pair. The elements it reads again
were loaded for the previous pair moments earlier and mostly come from the L2 cache, so
`phi2_toep` is read from DRAM about **once per coil group**. A leftover coil of an odd-sized group
goes through the same walk with `NC = 1`.

Measured effect of coil pairs alone, stack-of-stars problem on a TITAN RTX: groups of 2 take the
block-diagonal stage from 408 ms (specialized kernels, one coil at a time) to 243 ms, about
570 GB/s of the card's 672 GB/s peak (`source/background/performance.md` §2.4).

---

## 6. The tiled kernel, step by step

Source: `mr_k_bdt<NC, OPT, MASKED>`, the helpers `mr_bdt_colstart`, `mr_bdt_collen`,
`mr_bdt_panel` and `mr_bdt_fetch`, and the host-side `mr_bdt_pick` / `mr_bdt_launch`, all in
`src/cuda/mr_kernels_bdt.cu`.

### 6.1 Geometry of a block

| Symbol | Meaning | Value |
|---|---|---|
| $T$ | threads per block (`MR_BDT_THREADS`) | 256 |
| $P$ | grid locations per tile | 16 by default; 8 when $L > 256$ |
| $G = T/P$ | output groups | 16 (or 32) |
| `OPT` | outputs per thread and coil, $\lceil L/G \rceil$ rounded up to even | template parameter, 2…16 |
| `NC` | coils per batch | template parameter, 1, 2 or 4 |
| $E$ | panel capacity (stored elements) | from the shared-memory budget, $\ge L$ |

Thread `threadIdx.x` has two roles:

```
p = threadIdx.x % P      the tile location it computes for
g = threadIdx.x / P      its output group: outputs o = g, g + G, g + 2G, ...
```

Consecutive threads therefore sit on consecutive locations, which keeps every access to a
location-fastest array contiguous.

Example, $L = 72$, $P = 16$: $G = 16$, $\lceil 72/16 \rceil = 5$, so `OPT` = 6. Thread
$(g = 3, p)$ owns outputs 3, 19, 35, 51 and 67 of location $p$. Its sixth slot is never used.

Shared memory of a block, in order (`mr_bdt_smem`):

```
kidx[P]          long long   block offset of each tile location in phi2_toep (-1 = no work)
v[NC][L][P]      complex     staged inputs, location fastest
tile[E][P]       complex     the current panel, location fastest
```

### 6.2 Step 0: resolve the tile's blocks

The first $P$ threads each compute, for one location of the tile, where its block lives:
`d_inv[loc]` (masked) or the centered linear index (dense, as in §5.3). Locations past the end of
the range get $-1$. A `__syncthreads()` publishes `kidx` to the block.

No thread returns early, even one with nothing to compute: every thread must reach every barrier
below, and every thread helps to stage inputs and panels.

### 6.3 Step 1: stage the inputs of a coil batch

For each batch of `NC` coils (`nb` ≤ `NC` in the last one), the block copies the inputs of its
$P$ locations into `v`. The loop is strided over the whole block, with
`idx = pp + P * (l + L * k)`. Coils beyond `nb` and inactive locations are staged as zeros, so the
arithmetic later needs no guards. A barrier before the copy makes sure the previous batch is done
reading `v`.

The per-thread accumulators `y[NC][OPT]` are set to zero. They stay in registers for the whole
batch.

### 6.4 Step 2: fetch a panel of whole columns

The stored triangle is consumed in **panels**. `mr_bdt_panel(c0, …)` adds whole stored columns
$c_0, c_0+1, \ldots$ while they fit in $E$ elements. Every thread computes the same boundaries,
so no communication is needed. Because the packing is column by column, a panel is a contiguous
range of packed offsets $[t_0, t_0 + \text{cnt})$, with $t_0$ = `mr_bdt_colstart(c0)`.

`mr_bdt_fetch` copies the panel for all $P$ locations into `tile[e][p]`. Consecutive threads load
consecutive locations of one packed offset, which are neighbors in `phi2_toep`, so the loads are
coalesced. On compute capability 8.0 and newer, `__pipeline_memcpy_async` compiles to `cp.async`,
which moves data from L2 to shared memory without passing through registers. A thread can then
keep all of its loads for the panel in flight. Ordinary loads were 25–35 % slower on the whole
operator (H100 45 vs 34 ms, L40S 101 vs 86 ms, `2d72` masked). Older GPUs fall back to ordinary
loads.

Two barriers frame each fetch: the first makes sure everyone is done with the previous panel, the
second that the new panel has fully landed.

Example, $L = 72$ upper with $E = 615$: the triangle of 2628 elements splits into five panels,
columns $[0, 34)$, $[34, 48)$, $[48, 59)$, $[59, 68)$ and $[68, 72)$. Later panels hold fewer
columns because upper columns grow longer. (615 is what the formula of §6.7 gives for two blocks
per SM with 228 KB of shared memory per SM, as on an H100.)

### 6.5 Step 3: accumulate the panel's contributions

For each of its outputs $o$, a thread adds every term of $y_o = \sum_r v_r A_{ro}$ that the panel
holds. There are two kinds:

- **(a) Column $o$ itself**, when $c_0 \le o < c_1$: $A_{ro} v_r$ for every stored row $r$ of
  column $o$ ($0 \ldots o$ upper, $o \ldots L-1$ lower). The column is contiguous in `tile`.
- **(b) Row $o$ of the panel's other columns**: $\overline{A_{oc}} \, v_c$ for every panel column
  $c$ that stores row $o$ ($c > o$ upper, $c < o$ lower). These are the mirrored half of column
  $o$. Walking along row $o$, the next element is `c + 1` (upper) or `L - c - 1` (lower) entries
  further on.

Over all panels, (a) and (b) visit $A_{ro}$ for every $r$ exactly once; the diagonal comes only
through (a). Inputs come from `v`, panel elements from `tile`, both in shared memory, and every
term is applied to all `NC` coils.

Worked example, $L = 4$ upper, output $o = 1$:

```
          c=0    c=1    c=2    c=3
   r=0  [  ·    A01     ·      ·  ]   (a) column 1:  A01·v0 + A11·v1
   r=1  [  ·    A11    A12    A13 ]   (b) row 1:     conj(A12)·v2 + conj(A13)·v3
   r=2  [  ·     ·      ·      ·  ]
   r=3  [  ·     ·      ·      ·  ]
```

If the panel holds columns 0–1 only, it supplies (a). The next panel, columns 2–3, supplies (b).

Each stored element is read from DRAM once per coil batch, and from shared memory by at most two
threads: the owner of output $c$ through (a), and the owner of output $r$ through (b).

### 6.6 Step 4: write back

After the last panel, each thread writes its `OPT` outputs for each coil of the batch straight from
registers into `d_pad`, or zeros for an in-range location outside the mask. No barrier is
needed: the inputs were already consumed from shared memory, and each (location, output, coil)
has a single writer. For a fixed output, the $P$ threads of a group store consecutive addresses.

The block then moves to the next coil batch (back to step 1). The whole triangle is streamed
once per batch, which is why a larger `NC` cuts DRAM traffic.

### 6.7 Choosing the configuration: `mr_bdt_pick`

`mr_bdt_launch` calls `mr_bdt_pick` at every launch, because the answer depends on the current
device and on the group size:

1. **$P$.** 16 (or `MR_AHA_CUDA_BDT_P` = 8 or 32), halved while a thread would need more than
   `MR_BDT_MAX_OPT` = 16 outputs. This gives $P = 16$ up to $L = 256$, $P = 8$ up to $L = 512$.
2. **`OPT`** = $\lceil L/G \rceil$, rounded up to even.
3. **`NC`.** The smallest of 1, 2, 4 that covers the group (or `MR_AHA_CUDA_BDT_NC`), halved only
   when nothing fits.
4. **Blocks per SM.** Two if both the registers of the instance and the shared memory allow it
   with a panel of at least $2L$ elements (or the whole triangle); else one
   (`MR_AHA_CUDA_BDT_BLOCKS` is tried first).
5. **$E$.** Whatever the shared-memory budget leaves after `kidx` and `v`, capped at the whole
   triangle. The budget per block is the SM's shared memory divided by the blocks per SM, minus
   the 1 KB the driver reserves, capped by the opt-in per-block limit.

The kernel instance is then chosen from 48 (`NC` ∈ {1, 2, 4} × even `OPT` 2…16 × dense/masked)
by `mr_bdt_select`. `NC` and `OPT` have to be template parameters so that `y[NC][OPT]` stays in
registers.

Measured on `2d72` masked, H100: 4 coils per batch 34 ms vs 2 coils 49 ms; two blocks per SM
34 ms vs one 43 ms. On the L40S two blocks would leave a small panel and measured slower
(89 vs 86 ms), which is where the $2L$ rule comes from.

### 6.8 Result

One $A^H A$ on `2d72` (320² image, 640² grid, $L = 72$, 12 coils), generic vs tiled
(`source/background/performance.md` §2.3):

| GPU | unmasked | masked |
|---|---|---|
| H100 | 335 → 36 ms (9.3×) | 166 → 33 ms (5.0×) |
| L40S | 309 → 90 ms (3.4×) | 288 → 86 ms (3.4×) |
| TITAN RTX | 663 → 224 ms (3.0×) | 575 → 198 ms (2.9×) |

On the H100 the masked block-diagonal stage drops from about 150 ms to 22 ms and is no longer
limited by DRAM bandwidth.

---

## 7. Side by side

| Aspect | Specialized on $L$ | Tiled |
|---|---|---|
| File | `mr_kernels_bd.cu` | `mr_kernels_bdt.cu` |
| Ranks | 1…16 | 17…512 (any $L \le 512$ when forced) |
| Threads per location | 1 | $G$ (16 or 32) |
| Locations per block | 256 (one per thread) | $P$ (16 or 8) |
| Input vectors | registers, `v[NC][L]` | shared memory, `v[NC][L][P]` |
| Accumulators | registers, `y[NC][L]` | registers, `y[NC][OPT]` |
| Matrix elements | loaded one by one into registers | copied panel by panel into shared memory (`cp.async` on sm_80+) |
| Coils per triangle walk | 2 | up to 4 |
| Shared memory | none | `kidx` + `v` + panel; tens of KB to the opt-in limit |
| Barriers | none | 2 per panel, 1 per coil batch, 1 after `kidx` |
| Masked mode | in place via `d_inv`; early return outside the mask | in place via `d_inv`; zero written back outside the mask |
| Main limit | register file ($8L$ registers for two coils) | shared memory per block |

What makes each one fast is the same: one read of each stored element per pass, vectors next to
the arithmetic, several coils per read.

---

## 8. The Metal backend

The Metal backend (`src/metal/mr_kernels.metal`, `src/metal/mr_aha_metal.cpp`) has the same two
families:

- `mr_k_bd_dense<L>` / `mr_k_bd_masked<L>`, specialized for $L \le 5$ (`MR_METAL_BD_MAX_L`);
- `mr_k_bdt<NC, OPT, MASKED>`, a port of the CUDA tiled kernel, above that.

Differences in the tiled kernel: Apple GPUs have no `cp.async`, so each thread issues four
independent ordinary loads before its stores to threadgroup memory; the 32 KB threadgroup
memory limit sets the sizes ($P$ = 16, 8 or 4; at $L = 72$ with groups of 4 coils: `NC` = 4,
$P$ = 8, a panel of 220 elements); and a masked tile with no location in the mask writes its zeros
and exits at once.

---

## 9. Verification and tuning knobs

`tests/check_bd_kernels.py` applies the operator with every kernel family on random inputs and
compares against the generic kernels (one coil at a time) to a relative 2-norm difference below
$10^{-5}$. It covers many ranks (the tiled kernel up to $L = 130$ with 32 and 16 locations per
tile), both triangles, masked and unmasked, coil groups of 1, 2 and 4 with 5 coils, and coil
batches of 1, 2 and 4.

Environment variables (CUDA):

| Variable | Read | Effect |
|---|---|---|
| `MR_AHA_CUDA_GENERIC_BD=1` | plan creation | generic kernels for every $L$ |
| `MR_AHA_CUDA_TILED_BD=1` | plan creation | tiled kernel for every $L \le 512$ |
| `MR_AHA_CUDA_COIL_GROUP=n` | plan creation | requested coil group size (default 4) |
| `MR_AHA_CUDA_BD_THREADS=n` | plan creation | threads per block of the specialized kernels (32…256) |
| `MR_AHA_CUDA_BDT_NC`, `_BDT_P`, `_BDT_BLOCKS` | every launch | tiled: coils per batch, locations per tile, blocks per SM |
| `MR_AHA_CUDA_PROFILE=1` | every application | GPU time of each stage on `stderr` |

---

## 10. Source map

| What | Where |
|---|---|
| Family selection, `MR_BD_CASE` table | `src/cuda/mr_kernels_bd.cu`, `mr_bd_lookup` |
| Limits `MR_BD_MAX_L`, `MR_BD_PAIR_MAX_L`, `MR_BDT_MAX_L` | `src/cuda/mr_kernels.cuh` |
| Triangle walk of the specialized kernels | `src/cuda/mr_kernels_bd.cu`, `mr_block_apply` |
| Specialized kernels | `src/cuda/mr_kernels_bd.cu`, `mr_k_bd_dense_t`, `mr_k_bd_masked_t` |
| Tiled kernel | `src/cuda/mr_kernels_bdt.cu`, `mr_k_bdt` |
| Panel helpers | `src/cuda/mr_kernels_bdt.cu`, `mr_bdt_colstart`, `mr_bdt_collen`, `mr_bdt_panel`, `mr_bdt_fetch` |
| Tiled launch configuration | `src/cuda/mr_kernels_bdt.cu`, `mr_bdt_pick`, `mr_bdt_select`, `mr_bdt_launch` |
| Shared launchers | `src/cuda/mr_kernels_bdt.cu`, `mr_bd_launch_dense`, `mr_bd_launch_masked` |
| Generic fallback | `src/cuda/mr_kernels.cu`, `mr_k_blockdiag_dense`, `mr_k_blockdiag_masked`, `mr_apply_block_row` |
| Packed offset, index remap | `src/cuda/mr_internal.cuh`, `mr_tri_offset`, `mr_nat2cent` |
| Plan creation, coil groups | `src/cuda/mr_aha.cu`, `mr_aha_plan_create`, `mr_aha_plan_build_group` |
| Metal ports | `src/metal/mr_kernels.metal`, `src/metal/mr_aha_metal.cpp` |
| Tests | `tests/check_bd_kernels.py` |

---

## 11. Notes for the maintainers

Found while reading the source for this report:

- **Specialized limit in the published docs.** `source/background/implementation.md` and
  `source/background/performance.md` (§2.2, §2.3 and its heading and anchor, linked from
  `vs-bart.md` and `vs-mrisubspacerecon.md`) still say the specialized kernels cover
  $L \le 30$. Since PR #14 (`4af19a5`), `MR_BD_MAX_L` is 16 on CUDA and `MR_METAL_BD_MAX_L` is 5
  on Metal. The docs submodule `third_party/MR_AHA` on `main` is pinned at `da3e148`, before that
  change. The branch `bd-dispatch-limits` of this repo updates those pages and the submodule.
- **Tile width in the file comment.** The file comment of `mr_kernels_bdt.cu` says a tile has
  "32 for $L \le 128$" locations, while `mr_bdt_pick` and the same comment's "Launch
  configuration" paragraph use 16 by default. This report follows the code (16).
