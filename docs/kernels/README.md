# Block-diagonal kernels

A report and a slide deck on the two kernel families of the CUDA block-diagonal stage:
the kernels specialized on $L$ (`src/cuda/mr_kernels_bd.cu`) and the tiled kernel
(`src/cuda/mr_kernels_bdt.cu`).

| File | What |
|---|---|
| [`block-diagonal-kernels.md`](block-diagonal-kernels.md) | The report: the bottleneck in plain language, then both kernels step by step |
| [`block-diagonal-kernels-slides.html`](block-diagonal-kernels-slides.html) | The slide deck (single HTML file). Open it in a browser; arrow keys or space step through each build, E toggles text editing |
