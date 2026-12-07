# Notice

Collision Rendering is built on [SVRaster](https://github.com/NVlabs/svraster).
This repository contains code under the following licenses.

## SVRaster and 3D Gaussian Splatting

The SVRaster code (`src/`, `cuda/`, `train.py`, `render.py`, `viz.py`,
`extract_mesh.py`, and other files carrying an NVIDIA copyright header) is
Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES and licensed under the
NVIDIA Source Code License for SVRaster ([`LICENSE`](LICENSE)). Parts of it come
from 3D Gaussian Splatting, Copyright (C) 2023 Inria, under the Gaussian-Splatting
License ([`LICENSE_inria.md`](LICENSE_inria.md)).

## Collision Rendering

All other code in this repository, including `path_planning/`,
`robot_collision/`, `baseline_comparison/`, `baseline_scripts/`, `script/`,
`run_planner.py`, `run_antipodal_svr.py`, `visualize_antipodal_runs.py`,
`robot_arm_gt_plan.py`, `eval_conservativeness*.py`, and our modifications to
the SVRaster files, is Copyright (c) 2026 the Collision Rendering authors.

It is a derivative work of SVRaster and is distributed under the same NVIDIA
Source Code License ([`LICENSE`](LICENSE)), including its use limitation
(Section 3.3): it may be used only non-commercially, meaning for research or
evaluation purposes only.

## Baseline scripts

`baseline_scripts/splatnav/splatnav.patch` and
`baseline_scripts/catnips/catnips.patch` modify files of
[Splat-Nav](https://github.com/chengine/splatnav) and
[CATNIPS](https://github.com/chengine/catnips), which are Copyright (c) 2025
chengine under the MIT License
([`baseline_scripts/LICENSE-splatnav.txt`](baseline_scripts/LICENSE-splatnav.txt),
[`baseline_scripts/LICENSE-catnips.txt`](baseline_scripts/LICENSE-catnips.txt)).

## Datasets and trained models

The scenes and trained models linked from the README are distributed
separately. Each scene folder has its own `LICENSE.txt` (CC BY 4.0, crediting
the original 3D model), and the trained models are subject to the SVRaster
license above.
