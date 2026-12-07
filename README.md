<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
    <img src="assets/logo.png" alt="Collision Rendering" width="600">
  </picture>
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2611.31658"><img src="https://img.shields.io/badge/arXiv-2611.31658-b31b1b.svg" alt="arXiv"></a>
  <a href="https://purduelamm.github.io/CollisionRendering_page/"><img src="https://img.shields.io/badge/Project-Page-blue.svg" alt="Project Page"></a>
</p>



## Install
1. Create conda env
    ```bash
    conda create -n 3dgs_un python=3.12
    ```
2. install cuda 
    ```bash
    conda install cuda -c nvidia/label/cuda-12.8.0
    ```
3. install PyTorch for CUDA 12.8
    ```bash
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    ```
4. install the robot-arm packages from conda-forge
    ```bash
    conda install -c conda-forge pinocchio hpp-fcl pybullet
    ```
5. `pip install -r requirements.txt` for other packages.
6. `pip install -e cuda/` for sparse voxel CUDA rasterizer and some utilities.

## Create COLMAP files from mesh

```bash
python script/generate_data_mesh.py --mesh-path <mesh path> --scale <scale down/up original mesh> --camera-radius-scale <camera trajectory radius ratio with respect to input mesh>
```

## Train Scene
```bash
python train.py --eval --source_path $DATA_PATH --model_path $OUTPUT_PATH
```

## Run Planner

Plan a collision-free path for a spherical robot through a trained scene, checking
collisions by rendering the scene around the robot. Run from the repository root,
since a model's dataset path may be relative to it:

```bash
python run_planner.py cfg/planning/<scene_name>.yaml
```

The planner loads the trained model, plans through the waypoints, optionally
optimizes the trajectory, and shows the result in an Open3D window.

### Configuration

Each scene has a YAML in [`cfg/planning/`](cfg/planning). To add one, copy an existing
file, e.g. [`forest.yaml`](cfg/planning/forest.yaml), and change at least:

| Key | Meaning |
|---|---|
| `model.model_path` | Trained model directory, relative to the YAML file |
| `planning.waypoints` | Two or more `[x, y, z]` points in scene coordinates: start, optional via points, goal |
| `planning.robot_radius` | Robot radius in scene units |
| `voxel.crop_min`, `voxel.crop_max` | Bounds of the voxels used for planning |

Other common options:

| Key | Values |
|---|---|
| `planning.planner` | `astar`, or `rrt` / `rrt_star` (require OMPL) |
| `planning.step` | A* grid spacing, or RRT extension range |
| `planning.astar_connectivity` | `6`, `10` (8 horizontal moves + up/down), `18`, or `26` |
| `spherical_render.alpha_threshold` | Rendered alpha above which the robot collides |
| `spherical_render.width`, `spherical_render.height` | Resolution of the rendered sphere |
| `trajectory_optimization.enabled` | Optimize the planned path |
| `trajectory_optimization.representation` | `waypoints` or `bspline` |
| `visualization.mode` | `voxel`, `mesh`, or `voxel+mesh`; mesh modes load the dataset's `scene_mesh.ply` unless `visualization.mesh_path` is set |

`collision.mode` must be `spherical_render`, the default. Every option and its default
is listed in
[`robot_collision/planning_config.py`](robot_collision/planning_config.py).

### Command-line options

| Option | Effect |
|---|---|
| `--waypoint X Y Z` | Override the YAML waypoints; repeat at least twice |
| `--no-visualize` | Skip the final Open3D window |
| `--visualize-on-failure` | Show the scene and collision queries if planning fails |
| `--run-result-json PATH` | Save the trajectory, run status, and timings as JSON |
| `--collision-timing-csv PATH` | Save one row per collision check |
| `--bspline-fit-without-optimization` | With optimization disabled, return a B-spline fitted to the path (not collision-checked) |
| `--no-path-mesh-export` | Do not write the mesh set by `visualization.path_mesh_output` |

For example, plan between two custom points without the Open3D window and save the
result:

```bash
python run_planner.py cfg/planning/forest.yaml \
  --waypoint 4.0 0.5 0.0 \
  --waypoint -4.0 0.5 0.0 \
  --no-visualize \
  --run-result-json results/forest.json
```

In the result JSON, `status` is `success` or `planning_failed`, `final_trajectory` is
the list of path points, and `final_trajectory_source` is `planner`, `optimized`, or
`bspline_fit`. To overlay the path on the trained scene:

```bash
python viz.py --run-result-json results/forest.json
```

## Result reproduction
### Datasets and trained models
Download the scenes and our trained SVRaster models from
[OneDrive](https://purdue0-my.sharepoint.com/:f:/g/personal/yoon358_purdue_edu/IgBF6rf_ohBpQaqccf_jArgEAeqZ5VW0lw5t_H8DBJeeF7A?e=ldrfaO).
The shared folder has two parts:

- `colmap/<scene>/`: training data (`images/`, COLMAP model, `scene_mesh.ply`
  ground-truth mesh, `LICENSE.txt`)
- `trained_scene/<group>/<scene>/`: trained model (`checkpoints/`, `config.yaml`,
  `mesh/` extracted mesh for the mesh baseline)

Place them next to this repository, where the YAMLs in [`cfg/`](cfg) expect them:

| Scene | Download `colmap/...` to | Download `trained_scene/...` to | Config |
|---|---|---|---|
| forest | `../dataset/forest` | `output/planning/forest` | `cfg/planning/forest.yaml` |
| pavilion | `../dataset/pavilion` | `output/planning/pavilion` | `cfg/planning/pavilion.yaml` |
| stonehenge | `../dataset/stonehenge` | `output/planning/stonehenge` | `cfg/planning/stonehenge.yaml` |
| sim_box | `../dataset/sim_box` | `output/planning/sim_box` | `cfg/planning/simbox.yaml` |
| arm shelf | `../dataset/arm/arm_shelf` | `output/arm/arm_shelf` | `cfg/arm/robot_arm_shelf.yaml` |
| real world (Nov 1) | `../dataset/realworld/Nov1_refine` | `output/realworld/nov1` | `cfg/planning/realworld_test.yaml` |

For example, for forest:
```
<parent>/
├── dataset/forest/            # = colmap/forest
│   ├── images/  sparse/  colmap/
│   ├── scene_mesh.ply
│   └── LICENSE.txt
└── svraster_path/             # this repository
    └── output/planning/forest/   # = trained_scene/planning/forest
        ├── checkpoints/  mesh/
        └── config.yaml        # data.source_path: ../dataset/forest/
```
Then plan with the trained model directly, e.g.
`python run_planner.py cfg/planning/forest.yaml`, or retrain it with `train.py`.

**Statues** is not included: it is a real-world capture by the
[Splat-Nav](https://github.com/chengine/splatnav) authors. Download its images and
COLMAP model from their data link into `../dataset/statues`, and train it yourself.

**Licenses.** Forest, pavilion and stonehenge are derived from Sketchfab models under
CC BY 4.0; each scene's `LICENSE.txt` credits the original author. The trained models
are subject to the SVRaster license (non-commercial research and evaluation use only).

### Run conservativeness test code
```bash
python eval_conservativeness.py cfg/planning/simbox.yaml --sphere-radius 0.1 --grid-resolution 0.2 --output-prefix results/simbox
```

Sweep `spherical_render.alpha_threshold` to get the FNR–FPR curve on a fixed grid
(`--thresholds` overrides the default 50 values in [0, 1]):
```bash
python eval_conservativeness_curve.py cfg/planning/simbox.yaml --sphere-radius 0.1 --grid-resolution 0.2 --output-prefix results/simbox_curve
```

The baselines take the same arguments:
```bash
# octomap: single test, and FNR–FPR curve over voxel.alpha_min
python baseline_comparison/eval_conservativeness_octomap.py cfg/planning/simbox.yaml --sphere-radius 0.1 --grid-resolution 0.2 --output-prefix results/simbox_octomap
python baseline_comparison/eval_conservativeness_octomap_curve.py cfg/planning/simbox.yaml --sphere-radius 0.1 --grid-resolution 0.2 --output-prefix results/simbox_octomap_curve

# mesh: single test, and curve over the collision distance (--mesh / --gt-mesh override the meshes)
python baseline_comparison/eval_conservativeness_mesh.py cfg/planning/simbox.yaml --sphere-radius 0.1 --grid-resolution 0.2 --output-prefix results/simbox_mesh
python baseline_comparison/eval_conservativeness_mesh_curve.py cfg/planning/simbox.yaml --sphere-radius 0.1 --grid-resolution 0.2 --output-prefix results/simbox_mesh_curve
```

The external baselines have their own conservativeness tests, installed with the
benchmark runners (see [Set up the external baselines](#set-up-the-external-baselines)).
Run them from the baseline repository in its conda environment; each script's
docstring has an example and `--help` lists its options.

| Baseline | Single test | Curve (swept parameter) | Run from (env) |
|---|---|---|---|
| SplatPlan | `test_conservativeness.py` | `test_conservativeness_curve.py` (Gaussian extent) | `Baseline/splatnav` (`splatnav`) |
| NeRFNav | `test_conservativeness_nerfnav.py` | `test_conservativeness_nerfnav_curve.py` (density cutoff) | `Baseline/splatnav` (`splatnav`) |
| CATNIPS | `test_conservativeness.py` | `test_conservativeness_curve.py` (confidence sigma) | `Baseline/catnips/catnips` (`catnips`) |

### Run multiple test 
```bash
# run test
python run_antipodal_svr.py cfg/planning/forest.yaml     --shape circle --center 0 0.3 0 --normal 0 1 0 --radius 2.5 --iterations 20

# visualize test
python visualize_antipodal_runs.py <run folder>
```

### Run all baselines
`run_antipodal_baselines.py` runs ours on every scene (forest, pavilion, statues,
stonehenge), then replays its start/goal pairs with each baseline. The methods are
set by `METHODS` at the top of the script (ours, octree, mesh, splatnav, nerfnav, catnips).
```bash
python baseline_comparison/run_antipodal_baselines.py --dry-run   # check paths, print commands
python baseline_comparison/run_antipodal_baselines.py
```

Expected layout (paths relative to the folder that contains this repository):
```
svraster_path/                         # this repository (conda env: 3dgs_un)
├── cfg/planning/<scene>.yaml          # scene YAML; model.model_path -> trained model
└── output/planning/<scene>/           # trained SVRaster model
    ├── config.yaml                    # data.source_path -> dataset
    ├── checkpoints/
    └── mesh/latest/<one>.ply          # extracted mesh (mesh baseline)
dataset/<scene>/                       # SVRaster training data
├── images/ ...
└── scene_mesh.ply                     # ground-truth mesh for the collision audit
Baseline/
├── splatnav/                          # conda env: splatnav
│   ├── run_antipodal_splatplan.py
│   ├── run_antipodal_nerfnav.py
│   └── outputs/<scene>/{splatfacto,nerfacto}/<timestamp>/
│       ├── config.yml
│       └── dataparser_transforms.json
└── catnips/catnips/                   # conda env: catnips
    ├── run_antipodal_catnips.py
    └── outputs/<scene>/nerfacto/<timestamp>/{config.yml,dataparser_transforms.json}
```
- The splatnav / nerfnav / catnips model timestamps are pinned in `MODEL_STAMPS`, and
  the sampling circle of each scene in `SAMPLING`.
- The conda environments `3dgs_un`, `splatnav` and `catnips` must all exist (checked
  even when only ours runs).
- Results go to `baseline_runs/<timestamp>/<scene>/<method>/` (logs in `logs/`);
  `--output-dir` must be empty.

#### Set up the external baselines
Our benchmark runners and conservativeness tests for SplatPlan, NeRFNav and CATNIPS are in
[`baseline_scripts/`](baseline_scripts). Each folder mirrors the root of its baseline
repository: copy it over a checkout of the tested commit, then apply the patch for
the upstream files we modified.
```bash
cd ..                                   # the folder that contains this repository
mkdir -p Baseline && cd Baseline

# SplatPlan and NeRFNav
git clone https://github.com/chengine/splatnav.git
git -C splatnav checkout e996e229daca4e25703a13243541371290a6f7f8
cp -r ../svraster_path/baseline_scripts/splatnav/. splatnav/
git -C splatnav apply splatnav.patch    # initialization/grid_utils.py, splat/splat_utils.py

# CATNIPS
git clone https://github.com/chengine/catnips.git
git -C catnips checkout 5b570e2c821f2caaac9741f63684bb4ce0852a65
cp -r ../svraster_path/baseline_scripts/catnips/. catnips/
git -C catnips apply catnips.patch      # catnips/nerf/nerf.py, catnips/purr/purr_utils.py

# the trained baseline models read their data from ../dataset/<scene>
ln -s ../dataset dataset                # Baseline/dataset -> the shared dataset/ folder
ln -s ../dataset catnips/dataset        # Baseline/catnips/dataset -> Baseline/dataset
```
Then install each baseline as its own README describes, in conda environments named
`splatnav` and `catnips`, and train its models into `outputs/<scene>/` (see the
layout above). The runners find this repository as `../svraster_path` from
`Baseline/` (override with `--reference-root`). Both baselines are MIT-licensed
by their authors.

The patches change upstream files that our scripts call into. Without
`catnips.patch`, CATNIPS cannot load its checkpoints; with both patches, the
baselines run the same code we used for our comparisons.

| Patch | File | Change | Why |
|---|---|---|---|
| `splatnav.patch` | `initialization/grid_utils.py` | `unfolded[0]` instead of `unfolded.squeeze()` in `PointCloudVoxel` / `GSplatVoxel` | `squeeze()` also drops the kernel dimension when the robot mask is a single voxel, which breaks the occupancy dilation used by A* |
| | | `indexing='ij'` in `torch.meshgrid`, `torch.as_tensor(..., dtype=torch.int64)` | same behavior; removes PyTorch deprecation warnings |
| | `splat/splat_utils.py` | `load_gsplat_checkpoint()`, used only when the device is CPU | Nerfstudio's Splatfacto pipeline allocates CUDA tensors; this reads the Gaussians directly from the checkpoint (`torch.load(weights_only=False)`, so load only checkpoints you trained). Not used on GPU |
| `catnips.patch` | `catnips/nerf/nerf.py` | `migrate_legacy_config()` passed to `eval_setup`; `torch.serialization.add_safe_globals` for NumPy scalar / dtype | current Nerfstudio expects `camera_optimizer` in the model config, and PyTorch's weights-only loader rejects the NumPy metadata in the checkpoints. Weights-only loading stays on |
| | `catnips/purr/purr_utils.py` | `native_cell_intensity()` replaces the 8×8 matrix inverse in `generate_purr` | the original formula equals cell volume × upper-corner density, but evaluating it through `inverse(features)` in float32 cancels to negative intensities; computing it directly keeps the same formula without the cancellation |

## Real world scene generation
1. place marker jig for world frame and scale
2. capture scene with Splatcatcher then export in COLMAP formap
3. run refiner
    ```bash
    python3 -m script.refine_splatcatcher --input ../dataset/test/realworld_test/ --output ../dataset/test/realworld_test_refine
    ```
4. train scene
    ```bash
    python3 train.py --white_background --source_path ../dataset/test/realworld_test_refine/ --model_path output/test/realworld_test --cfg_files cfg/train/stonehenge.yaml 
    ```
5. Fit trajectory for crazyflie
    ```bash
    python script/crazyflie/export_crazyflie_trajectory.py ../dataset/test/realworld_test_refine/planning_result.json --single-piece --duration 4 
    ```

## simulation with CrazySim
```bash
cd CrazySim/crazyflie-firmware
bash tools/crazyflie-simulation/simulator_files/mujoco/scenes/apriltag_square/launch.sh
```
```bash
python3 script/crazyflie/motion_commander_demo.py
```

## Visualize trained scene with path
```bash
python3 viz.py output/test/realworld_test/ --run-result-json antipodal_runs/forest_octree_20261019_150719_472200/run_0000/result.json
```

## Robot arm planning
Plan a URDF arm in joint space with OMPL, checking collisions by rendering its planning spheres against the trained scene, and re-check the path on the ground-truth meshes (FCL and PyBullet).
```bash
python robot_arm_gt_plan.py cfg/arm/robot_arm_shelf.yaml --target-noise 0.1 --seed 1 --trials 1 --sim gui --show
```
- `--target-noise`: Gaussian noise (rad) on the start and goal joints; `--seed` makes it reproducible
- `--trials N`: repeat N times and write a trials report
- `--sim gui`: replay in PyBullet; `--show`: view the plan in Open3D

Results are saved to `<model_path>/render_plan/` (`render_plan.npz`, `render_plan_report.json`).

### Create an arm scene
Build a box scene around the arm in a Viser editor, then export it as a training dataset and planning config.
```bash
python script/interactive_arm_scene.py --output-dir script/interactive_scene
```
Open http://localhost:7007, then:
1. Add boxes, a table (Table preset) or a PLY mesh (`--ply` at start)
2. Set the arm joint by joint and confirm each configuration (start, optional poses, goal); from the second one on, optionally auto-generate a blocking obstacle on the straight joint path. Each leg is checked for solvability with the GT planner
3. Optionally paint random textures, then "Finish & export"

The output directory has `scene_mesh.ply`, rendered images and a COLMAP model (skip with `--skip-render`), `arm_scene.yaml`, and `robot_arm_scene.yaml`, an arm config with the confirmed targets. Train on the output directory, set `model.model_path` in `robot_arm_scene.yaml` to the trained model, and plan with `python robot_arm_gt_plan.py <output_dir>/robot_arm_scene.yaml`.
- `--arm-config <yaml>`: arm config (default `cfg/arm/robot_arm_shelf.yaml`)

<!-- TODO (draft, not published yet): planning spheres for a new arm

### Planning spheres
The render checker only sees the spheres in the URDF's `<planning_collision_spheres>` block (`sphere_model.source: urdf`); PyBullet and the GT re-check still collide the real link meshes.

1. Spherize the arm's URDF in Bubblify and export it (e.g. `ur10e_spherized.urdf`).
2. Copy the Bubblify spheres into the original URDF's planning block, keeping its real collision meshes. This also reports how much of each link's surface the spheres cover:
```bash
python script/import_collision_spheres.py ur10e_spherized.urdf --base ur10e.urdf
```
   Writes `ur10e_spherized_planning.urdf` next to the base URDF.
3. (Optional, recommended if step 2 reports gaps) Keep the spheres and add more until every link surface is covered:
```bash
python script/cover_planning_spheres.py ur10e_spherized_planning.urdf
```
   Writes `ur10e_spherized_planning_covered.urdf`.
4. Set `arm.urdf_path` in the arm YAML to the output URDF.
-->

## License
This project is built on [SVRaster](https://github.com/NVlabs/svraster) and is
released under the NVIDIA Source Code License for SVRaster ([`LICENSE`](LICENSE)),
for non-commercial research and evaluation use only. It includes code from 3D Gaussian
Splatting ([`LICENSE_inria.md`](LICENSE_inria.md)), and the baseline patches modify
MIT-licensed Splat-Nav and CATNIPS code. See [`NOTICE.md`](NOTICE.md) for details, and
each scene's `LICENSE.txt` for the datasets.
