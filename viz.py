# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import os
import json
import time
import threading
from pathlib import Path
import numpy as np
import imageio.v3 as iio
from scipy.spatial.transform import Rotation

import torch

from src.config import cfg, update_argparser, update_config

from src.dataloader.data_pack import DataPack
from src.sparse_voxel_model import SparseVoxelModel
from src.utils.image_utils import im_tensor2np, viz_tensordepth
from src.cameras import MiniCam
from src.utils.path_visualization import (PATH_COLORS, TrajectoryOverlay, WorldFrameOverlay,
                                         find_trajectory_files, load_trajectories, vertical_fov)

import viser
import viser.transforms as tf


def matrix2wxyz(R):
    return Rotation.from_matrix(R).as_quat()[[3,0,1,2]]

def wxyz2matrix(wxyz):
    return Rotation.from_quat(wxyz[[1,2,3,0]]).as_matrix()


class SVRasterViewer:
    def __init__(self, cfg, model_path, iteration=-1, trajectories=(), failed_marks=()):
        self.render_lock = threading.Lock()

        # Load cameras
        data_pack = DataPack(
            source_path=cfg.data.source_path,
            image_dir_name=cfg.data.image_dir_name,
            res_downscale=cfg.data.res_downscale,
            res_width=cfg.data.res_width,
            skip_blend_alpha=cfg.data.skip_blend_alpha,
            alpha_is_white=cfg.model.white_background,
            data_device=cfg.data.data_device,
            use_test=cfg.data.eval,
            test_every=cfg.data.test_every,
            camera_params_only=True,
        )
        self.tr_cam_lst = data_pack.get_train_cameras()
        self.te_cam_lst = data_pack.get_test_cameras()

        # Load model
        self.voxel_model = SparseVoxelModel(
            n_samp_per_vox=cfg.model.n_samp_per_vox,
            sh_degree=cfg.model.sh_degree,
            ss=cfg.model.ss,
            white_background=cfg.model.white_background,
            black_background=cfg.model.black_background,
        )
        self.voxel_model.load_iteration(model_path, iteration)
        self.voxel_model.freeze_vox_geo()

        # Create viser server
        self.server = viser.ViserServer(port=cfg.port)
        self.is_connected = False
        self.world_frame = WorldFrameOverlay(self.server)

        self.server.gui.set_panel_label("SVRaster viser")
        self.server.gui.add_markdown('''
        View control:
        - Mouse drag + scroll
        - WASD + QE keys
        ''')
        self.fps = self.server.gui.add_text("Rending FPS", initial_value="-1", disabled=True)

        # Create gui for setup viewer
        self.active_sh_degree_slider = self.server.gui.add_slider(
            "active_sh_degree",
            min=0,
            max=self.voxel_model.max_sh_degree,
            step=1,
            initial_value=self.voxel_model.active_sh_degree,
        )

        self.ss_slider = self.server.gui.add_slider(
            "ss",
            min=0.5,
            max=2.0,
            step=0.05,
            initial_value=self.voxel_model.ss,
        )

        self.width_slider = self.server.gui.add_slider(
            "width",
            min=64,
            max=2048,
            step=8,
            initial_value=1024,
        )

        self.fovx_slider = self.server.gui.add_slider(
            "fovx",
            min=10,
            max=150,
            step=1,
            initial_value=70,
        )

        self.near_slider = self.server.gui.add_slider(
            "near",
            min=0.02,
            max=10,
            step=0.01,
            initial_value=0.02,
        )

        self.render_dropdown = self.server.gui.add_dropdown(
            "render mod",
            options=["all", "rgb only", "depth only", "normal only"],
            initial_value="all",
        )

        self.output_dropdown = self.server.gui.add_dropdown(
            "output",
            options=["rgb", "alpha", "dmean", "dmed", "dmean2n", "dmed2n", "n"],
            initial_value="rgb",
        )

        self.path_overlays = []
        # Straight start-goal paths are drawn thinner so detours stand out.
        def path_width(trajectory):
            return 6. if trajectory.is_straight() else 12.
        if len(trajectories) == 1:
            self.path_overlays.append(TrajectoryOverlay(
                self.server, trajectories[0], line_width=path_width(trajectories[0])))
        else:
            # Collapsed per-path folders keep the panel usable with many paths.
            for i, trajectory in enumerate(trajectories):
                label = f"[{i}] {trajectory.filename.parent.name}/{trajectory.filename.name}"
                if trajectory.source.startswith("crazyflie"):
                    label += f" ({trajectory.source.split(',')[0]})"
                self.path_overlays.append(TrajectoryOverlay(
                    self.server, trajectory, name=f"trajectory_{i:03d}",
                    color=PATH_COLORS[i % len(PATH_COLORS)], label=label, expand=False,
                    line_width=path_width(trajectory)))

        if len(failed_marks):
            # A horizontal "x" (two crossing segments) at each failed goal.
            half = .02  # fits the 1-degree (4.4 cm) goal spacing
            marks = np.asarray(failed_marks, dtype=np.float32)
            arms = np.array([[[-half, -half, 0.], [half, half, 0.]],
                             [[-half, half, 0.], [half, -half, 0.]]], dtype=np.float32)
            segments = (marks[:, None, None, :] + arms[None]).reshape(-1, 2, 3)
            failed_handle = self.server.scene.add_line_segments(
                "/failed_goals", points=segments, colors=(255, 40, 40), line_width=4.)
            with self.server.gui.add_folder("Failed goals"):
                show_failed = self.server.gui.add_checkbox(
                    f"Show x at failed goals ({len(marks)})", initial_value=True)
            show_failed.on_update(lambda _: setattr(failed_handle, "visible", show_failed.value))

        # Add camera frustrum
        self.tr_frust = []
        self.te_frust = []

        def add_frustum(name, cam, color):
            c2w = cam.c2w.cpu().numpy()
            frame = self.server.scene.add_camera_frustum(
                name,
                fov=cam.fovy,
                aspect=cam.image_width / cam.image_height,
                scale=0.10,
                wxyz=matrix2wxyz(c2w[:3, :3]),
                position=c2w[:3, 3],
                color=color,
                visible=False,
            )
            @frame.on_click
            def _(event: viser.SceneNodePointerEvent):
                print('Select', name)
                target = event.target
                client = event.client
                with client.atomic():
                    client.camera.wxyz = target.wxyz
                    client.camera.position = target.position
            return frame

        for i, cam in enumerate(self.tr_cam_lst):
            self.tr_frust.append(add_frustum(f"/frustum/train/{i:04d}", cam, [0.,1.,0.]))
        for i, cam in enumerate(self.te_cam_lst):
            self.te_frust.append(add_frustum(f"/frustum/test/{i:04d}", cam, [1.,0.,0.]))
        
        self.show_cam_dropdown = self.server.gui.add_dropdown(
            "show cameras",
            options=["none", "train", "test", "all"],
            initial_value="none",
        )
        @self.show_cam_dropdown.on_update
        def _(_):
            for frame in self.tr_frust:
                frame.visible = self.show_cam_dropdown.value in ["train", "all"]
            for frame in self.te_frust:
                frame.visible = self.show_cam_dropdown.value in ["test", "all"]

        # Server listening
        @self.server.on_client_connect
        def _(client: viser.ClientHandle):

            # Init camera
            with client.atomic():
                init_c2w = self.tr_cam_lst[0].c2w.cpu().numpy()
                client.camera.wxyz = matrix2wxyz(init_c2w[:3, :3])
                client.camera.position = init_c2w[:3, 3]

            @client.camera.on_update
            def _(_):
                pass

            # Everyting ready to go
            self.is_connected = True

        # Download current view
        self.download_button = self.server.gui.add_button("Download view")
        @self.download_button.on_click
        def _(event: viser.GuiEvent):
            client = event.client
            assert client is not None

            im, eps = self.render_viser_camera(client.camera)
            if self.path_overlays or self.world_frame.show.value or self.world_frame.show_grid.value:
                client.scene.set_background_image(im, format="jpeg")
                # Browser-side capture includes native Viser path geometry.
                capture_width = min(im.shape[1], client.camera.image_width)
                capture_height = min(round(capture_width/client.camera.aspect), client.camera.image_height)
                im = client.camera.get_render(height=capture_height, width=capture_width)

            client.send_file_download(
                "svraster_viser.png",
                iio.imwrite("<bytes>", im, extension=".png"),
            )

    @torch.no_grad()
    def render_viser_camera(self, camera: viser.CameraHandle):
        with self.render_lock:
            return self._render_viser_camera(camera)

    def _render_viser_camera(self, camera):
        width = self.width_slider.value
        height = max(1, round(width / camera.aspect))
        fovx_deg = self.fovx_slider.value
        fovy = vertical_fov(np.deg2rad(fovx_deg), camera.aspect)
        if not np.isclose(camera.fov, fovy, atol=1e-7):
            camera.fov = fovy
        near = self.near_slider.value
        if camera.near != near:
            camera.near = near

        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = wxyz2matrix(camera.wxyz)
        c2w[:3, 3] = camera.position

        minicam = MiniCam(
            c2w,
            fovx=2*np.arctan(np.tan(fovy/2)*width/height),
            fovy=fovy,
            width=width,
            height=height,
            near=near,
        )

        self.voxel_model.active_sh_degree = int(self.active_sh_degree_slider.value)

        render_opt = {
            'ss': self.ss_slider.value,
            'output_T': True,
            'output_depth': True,
            'output_normal': True,
        }
        if self.render_dropdown.value == "rgb only":
            render_opt['output_depth'] = False
            render_opt['output_normal'] = False
        elif self.render_dropdown.value == "depth only":
            render_opt['color_mode'] = "dontcare"
            render_opt['output_normal'] = False
        elif self.render_dropdown.value == "normal only":
            render_opt['color_mode'] = "dontcare"
            render_opt['output_depth'] = False

        output = self.output_dropdown.value
        # Always produce the selected output, regardless of render mode.
        render_opt["output_depth"] |= output in ("dmean", "dmed", "dmean2n", "dmed2n")
        render_opt["output_normal"] |= output == "n"
        if output == "rgb":
            render_opt.pop("color_mode", None)

        start = time.time()
        render_pkg = self.voxel_model.render(minicam, **render_opt)
        torch.cuda.synchronize()
        end = time.time()
        eps = end - start

        if self.output_dropdown.value == "dmean":
            im = viz_tensordepth(render_pkg['depth'][0])
        elif self.output_dropdown.value == "dmed":
            im = viz_tensordepth(render_pkg['depth'][2])
        elif self.output_dropdown.value == "dmean2n":
            depth2normal = minicam.depth2normal(render_pkg['depth'][0])
            im = im_tensor2np(depth2normal * 0.5 + 0.5)
        elif self.output_dropdown.value == "dmed2n":
            depth_med2normal = minicam.depth2normal(render_pkg['depth'][2])
            im = im_tensor2np(depth_med2normal * 0.5 + 0.5)
        elif self.output_dropdown.value == "n":
            im = im_tensor2np(render_pkg['normal'] * 0.5 + 0.5)
        elif self.output_dropdown.value == "alpha":
            im = im_tensor2np(1 - render_pkg["T"].repeat(3, 1, 1))
        else:
            im = im_tensor2np(render_pkg["color"])
        del render_pkg

        return im, eps

    def update(self):
        if not self.is_connected:
            return

        times = []
        for client in self.server.get_clients().values():
            im, eps = self.render_viser_camera(client.camera)
            times.append(eps)
            client.scene.set_background_image(im, format="jpeg")

        if len(times):
            fps = 1 / np.mean(times)
            self.fps.value = f"{round(fps):4d}"



if __name__ == "__main__":
    # Parse arguments
    import argparse
    parser = argparse.ArgumentParser(description="Sparse voxels raster visualizer.")
    parser.add_argument('model_path', nargs='?', help='SVR model directory; defaults to run-result context')
    parser.add_argument('--run-result-json', type=Path, nargs='+', default=[],
                        help='Overlay final_trajectory from run_planner.py, or a '
                             'crazyflie_trajectory.json export (several files allowed)')
    parser.add_argument('--run-result-dir', type=Path, action='append', default=[],
                        help='Overlay every trajectory JSON in this folder (repeatable)')
    parser.add_argument('--recursive', action='store_true',
                        help='Also search subfolders of --run-result-dir')
    parser.add_argument('--circle-sweep', type=float, nargs=4, metavar=('CX', 'CY', 'CZ', 'R'),
                        help='Runs <n>.json in --run-result-dir are a circle sweep: goal at '
                             'angle n-1 deg on radius R around (CX, CY, CZ). Failed runs '
                             'numbered between the first and last successful run are '
                             'marked with an x at their goal.')
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--port", default=7007, type=int)
    args = parser.parse_args()
    trajectories = []
    try:
        for filename in args.run_result_json:
            trajectories.extend(load_trajectories(filename))
        for folder in args.run_result_dir:
            found, skipped = find_trajectory_files(folder, args.recursive)
            for filename, reason in skipped:
                print(f'[Path] Skipping {filename}: {reason}')
            if not found:
                parser.error(f'No trajectory JSON found in {folder}')
            trajectories.extend(found)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    failed_marks = []
    if args.circle_sweep:
        cx, cy, cz, radius = args.circle_sweep
        numbered = {}
        for folder in args.run_result_dir:
            for filename in Path(folder).expanduser().glob('*.json'):
                if filename.stem.isdigit():
                    try:
                        status = json.loads(filename.read_text()).get('status')
                    except (OSError, ValueError):
                        continue
                    numbered[int(filename.stem)] = status
        succeeded = [n for n, status in numbered.items() if status == 'success']
        if succeeded:
            between = sorted(n for n, status in numbered.items()
                             if status != 'success' and min(succeeded) < n < max(succeeded))
            failed_marks = [(cx + radius*np.cos(np.radians(n - 1)),
                             cy + radius*np.sin(np.radians(n - 1)), cz) for n in between]
            print(f'[Path] Failed runs between successes, marked x: {between}')
    for i, trajectory in enumerate(trajectories):
        print(f'[Path] [{i}] {trajectory.filename} ({trajectory.source}, '
              f'{len(trajectory.points)} points, {trajectory.length:.3f} m)')
    recorded = [t.model_path for t in trajectories if t.model_path]
    args.model_path = args.model_path or (str(recorded[0]) if recorded else None)
    if args.model_path is None:
        parser.error('provide model_path or a run-result JSON with context.model_path')
    args.model_path = str(Path(args.model_path).expanduser().resolve())
    if not (Path(args.model_path) / 'config.yaml').is_file():
        parser.error(f'Model config not found: {args.model_path}/config.yaml')
    for other in sorted({str(m) for m in recorded if m != Path(args.model_path)}):
        print(f'[Path] Model {args.model_path} differs from the one some paths were '
              f'recorded for ({other}). Coordinates are used unchanged.')
    print("Rendering " + args.model_path)

    # Load config
    update_config(os.path.join(args.model_path, 'config.yaml'))

    # Set additional setup for viewer
    cfg.port = args.port

    # Create and run viewer
    svraster_viewer = SVRasterViewer(cfg, args.model_path, args.iteration, trajectories,
                                     failed_marks)

    try:
        while True:
            svraster_viewer.update()
            time.sleep(0.003)
    except KeyboardInterrupt:
        pass
    finally:
        svraster_viewer.server.stop()
