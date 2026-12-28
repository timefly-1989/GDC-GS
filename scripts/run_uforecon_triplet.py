"""Run the released UFORecon checkpoint on the exact three registered DTU images."""

import argparse
import os
from pathlib import Path
import shutil
import sys

import numpy as np

from dpgs_r16_warmup import replace_once
from dtu_r15_protocol import digest, save
from prepare_dtu_dpgs_inputs import camera, WIDTH, HEIGHT


def stage(source, output):
    images = sorted((source / "images").glob("*.png"))
    if len(images) != 3:
        raise ValueError(f"Expected exactly three DTU images in {source}")
    photos, cameras = output / "scan" / "image", output / "cameras"
    photos.mkdir(parents=True, exist_ok=True)
    cameras.mkdir(exist_ok=True)
    ids = []
    for photo in images:
        view = int(photo.stem)
        index = view - 1
        ids.append(index)
        shutil.copy2(photo, photos / f"{index:06d}.png")
        intrinsic, rotation, translation, _ = camera(view)
        intrinsic[0, 2], intrinsic[1, 2] = WIDTH / 2, HEIGHT / 2
        pose = np.eye(4)
        pose[:3, :] = np.column_stack((rotation, translation * 1000.))
        blocks = ["extrinsic", *[" ".join(map(str, row)) for row in pose], "",
                  "intrinsic", *[" ".join(map(str, row)) for row in intrinsic], "", "425 2.5"]
        (cameras / f"{index:08d}_cam.txt").write_text("\n".join(blocks) + "\n", encoding="ascii")
    return ids


def fuse(repo, output):
    prediction = output / "prediction"
    for index in range(3):
        for directory, suffix in (("depth", ".npy"), ("rgb", ".jpg")):
            folder = prediction / directory / "scan"
            original = folder / (f"{index:08d}" + suffix)
            alias = folder / (f"refview{index}" + suffix)
            if not original.is_file():
                raise FileNotFoundError(original)
            if not alias.exists():
                alias.symlink_to(original.name)
    fusion = repo / "tsdf_fusion.py"
    code = fusion.read_text(encoding="utf-8")
    cuda_setup = ("        import pycuda.driver as cuda\n        import pycuda.autoinit\n"
                  "        from pycuda.compiler import SourceModule\n\n"
                  "        FUSION_GPU_MODE = 1\n        self.cuda = cuda")
    code = replace_once(code, cuda_setup, "        FUSION_GPU_MODE = 0")
    code = replace_once(code, "new_color = color_im[pix_y[valid_pts], pix_x[valid_pts]]",
                        "new_color = color_im.reshape(im_h, im_w)[pix_y[valid_pts], pix_x[valid_pts]]")
    code = code.replace("measure.marching_cubes_lewiner(", "measure.marching_cubes(")
    sys.argv = [str(fusion), "--n_view", "3", "--voxel_size", "1.5", "--test_view", "0", "1", "2",
                "--dataset", "DTU", "--root_dir", str(prediction)]
    exec(compile(code, str(fusion), "exec"), {"__name__": "__main__", "__file__": str(fusion)})
    if not (prediction / "mesh/scan.ply").is_file():
        raise RuntimeError("UFORecon fusion did not write the expected scan mesh")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("repo", "inputs", "output"):
        p.add_argument(f"--{option}", type=lambda value: Path(value).resolve(), required=True)
    p.add_argument("--mesh-only", action="store_true")
    args = p.parse_args()
    source, repo, output = args.inputs, args.repo, args.output
    if args.mesh_only:
        fuse(repo, output)
        return
    output.mkdir(parents=True, exist_ok=False)
    ids = stage(source, output / "inputs")
    sys.path.insert(0, str(repo))
    checkpoint = repo / "pretrained/uforecon_random.ckpt"
    entry = repo / "main.py"
    code = entry.read_text(encoding="utf-8")
    code = replace_once(code, "import options\n", "")
    code = replace_once(code, "for scan in [24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122]:",
                        "for scan in [0]:")
    code = replace_once(code, "scan_id='scan%d'%scan,", "scan_id='scan', original_img_wh=[1520, 1120],")
    argv = [str(entry), "--extract_geometry", "--set", "0", "--volume_type", "correlation", "--volume_reso", "96",
            "--view_selection_type", "random", "--depth_pos_encoding", "--mvs_depth_guide", "1",
            "--explicit_similarity", "--test_n_view", "3", "--test_ray_num", "800", "--test_ref_view",
            *map(str, ids), "--test_dir", str(output / "inputs"), "--load_ckpt", str(checkpoint),
            "--out_dir", str(output / "prediction"), "--logdir", "logs"]
    save(output / "recipe.json", {"input": str(source), "views_zero_based": ids, "argv": argv,
                                 "checkpoint_sha256": digest(checkpoint), "upstream_sha256": digest(entry),
                                 "camera_units": "millimetre", "fusion": "author CPU TSDF backend",
                                 "scope": "engineering_until_registered_test_freeze"})
    os.chdir(output)
    sys.argv = argv
    # The author's Lightning 1.9 callback still uses the NumPy 1.x alias.
    if not hasattr(np, "Inf"):
        np.Inf = np.inf
    from code1.dataset import dtu_test_sparse

    loader = Path(dtu_test_sparse.__file__)
    loader_source = replace_once(loader.read_text(encoding="utf-8"),
                                 "torch.from_numpy(self.all_render_w2cs_original[render_idx])",
                                 "torch.as_tensor(self.all_render_w2cs_original[render_idx])")
    exec(compile(loader_source, str(loader), "exec"), dtu_test_sparse.__dict__)
    exec(compile(code, str(entry), "exec"), {"__name__": "__main__", "__file__": str(entry)})
    fuse(repo, output)


if __name__ == "__main__":
    main()
