"""Adapt the official Sparse2DGS command to a registered three-image DTU input."""

import argparse
from pathlib import Path
import runpy
import shutil
import sys

import numpy as np
import cv2
from plyfile import PlyData
import pycolmap
import yaml

from dpgs_r16_warmup import replace_once
from dtu_r15_protocol import digest, save
from prepare_dtu_dpgs_inputs import camera, WIDTH, HEIGHT


def stage(repo, source, out):
    case = out / source.name
    case.mkdir(parents=True, exist_ok=False)
    (case / "images").mkdir()
    shutil.copytree(source / "sparse", case / "sparse")
    pad_x, pad_y = 8, 16
    reconstruction = pycolmap.Reconstruction(str(case / "sparse/0"))
    for colmap_camera in reconstruction.cameras.values():
        colmap_camera.width = WIDTH + 2 * pad_x
        colmap_camera.height = HEIGHT + 2 * pad_y
        focal_x, focal_y, cx, cy = colmap_camera.params
        colmap_camera.params = [focal_x, focal_y, cx + pad_x, cy + pad_y]
    reconstruction.write_binary(case / "sparse/0")
    vertex = PlyData.read(source / "dense/fused.ply")["vertex"].data
    points = np.column_stack([vertex[key] for key in ("x", "y", "z")])
    for photo in sorted((source / "images").glob("*.png")):
        image = cv2.imread(str(photo))
        padded = cv2.copyMakeBorder(image, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
        if not cv2.imwrite(str(case / "images" / photo.name), padded):
            raise RuntimeError(f"Failed to stage {photo.name}")
        intrinsics, r, t, _ = camera(int(photo.stem))
        intrinsics[0, 2], intrinsics[1, 2] = WIDTH / 2 + pad_x, HEIGHT / 2 + pad_y
        pose = np.eye(4)
        pose[:3, :] = np.column_stack((r, t))
        z = points @ r[2] + t[2]
        lower, upper = np.quantile(z[z > 0], [.02, .98])
        near, far = max(.01, .9 * lower), 1.1 * upper
        rows = [*intrinsics, *pose, (near, far)]
        (case / f"cam_{photo.stem}.txt").write_text(
            "\n".join(" ".join(map(str, row)) for row in rows) + "\n", encoding="ascii")
    config = yaml.safe_load((repo / "MVS/config.yaml").read_text(encoding="utf-8"))
    config["dataset"]["path"] = str(out)
    checkpoint = repo / "MVS/CLMVSNet/pretrained_model/model.ckpt"
    config["CLMVSNet"]["ckpt_path"] = str(checkpoint)
    (out / "mvs_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    save(out / "input_recipe.json", {"source": str(source), "checkpoint_sha256": digest(checkpoint),
                                     "depth_range": "positive sparse points, 2/98 percentiles, padded 10%",
                                     "network_padding_pixels_each_side": [pad_x, pad_y],
                                     "world_unit": "metre", "reference_used": False})
    return case


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "source", "output"):
        p.add_argument(f"--{key}", type=lambda value: Path(value).resolve(), required=True)
    p.add_argument("--phase", choices=("train", "mesh"), required=True)
    p.add_argument("--iterations", type=int, default=30000)
    p.add_argument("--port", type=int, default=56102)
    args = p.parse_args()
    sys.path.insert(0, str(args.repo))
    from MVS import convert_gs_to_mvs, get_mvs_model
    from utils import general_utils

    utility = Path(general_utils.__file__)
    utility_source = replace_once(utility.read_text(encoding="utf-8"),
                                  "np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)",
                                  "np.asarray(fig.canvas.buffer_rgba())[..., :3]")
    exec(compile(utility_source, str(utility), "exec"), general_utils.__dict__)

    if args.phase == "train":
        case = stage(args.repo, args.source, args.output)
    else:
        case = args.output / args.source.name
    for module in (convert_gs_to_mvs, get_mvs_model):
        module.yaml_path = str(args.output / "mvs_config.yaml")
    options = ["-s", str(case), "-m", str(args.output / "model")]
    if args.phase == "train":
        entry = args.repo / "train.py"
        options += ["-r", "2", "--depth_ratio", "1", "--lambda_dist", "1000", "--port", str(args.port),
                    "--iterations", str(args.iterations), "--save_iterations", str(args.iterations),
                    "--test_iterations", str(args.iterations)]
    else:
        entry = args.repo / "render.py"
        options += ["--iteration", str(args.iterations), "--skip_train", "--skip_test", "--voxel_size", ".002",
                    "--num_cluster", "1"]
    sys.argv = [str(entry), *options]
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
