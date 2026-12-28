"""Export a shared, detached DP-GS input-only warm-up checkpoint and ray cache."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F


def sample_rgb(image, coordinates):
    height, width = image.shape[-2:]
    scale = coordinates.new_tensor([2 / (width - 1), 2 / (height - 1)])
    grid = coordinates * scale - 1
    result = F.grid_sample(image[None], grid[None], align_corners=True)
    return result[0].permute(1, 0, 2).reshape(-1, coordinates.shape[-2])


def pair_confidence(source, target, src_render, dst_render, gaussians, threshold, radius):
    from utils.graphics_utils import patch_offsets, patch_warp
    from utils.loss_utils import lncc

    depth = src_render["plane_depth"].squeeze()
    height, width = depth.shape
    x, y = torch.meshgrid(torch.arange(width, device=depth.device),
                          torch.arange(height, device=depth.device), indexing="xy")
    pixels = torch.stack((x, y), dim=-1).reshape(-1, 2).float()
    src_k, src_rt = source.get_calib_matrix_nerf()
    dst_k, dst_rt = target.get_calib_matrix_nerf()
    rotation = dst_rt[:3, :3] @ src_rt[:3, :3].T
    translation = dst_rt[:3, 3] - rotation @ src_rt[:3, 3]
    xyz = torch.cat((pixels, torch.ones_like(pixels[:, :1])), dim=1) @ torch.linalg.inv(src_k).T
    xyz = xyz * depth.reshape(-1, 1)
    dst_xyz = xyz @ rotation.T + translation
    dst_z, inside = gaussians.get_points_depth_in_depth_map(target, dst_render["plane_depth"], dst_xyz)
    dst_z = dst_z.reshape(-1)
    inside = inside.reshape(-1)
    corrected = dst_xyz / dst_xyz[:, 2:].clamp_min(1e-6) * dst_z[:, None]
    back = (corrected - translation) @ rotation @ src_k.T
    shift = (back[:, :2] / back[:, 2:].clamp_min(1e-6) - pixels).norm(dim=1)
    distance = src_render["rendered_distance"].reshape(-1)
    valid = inside & (depth.reshape(-1) > 0) & (dst_xyz[:, 2] > 0) & (dst_z > 0)
    valid &= (distance > 1e-6) & (back[:, 2] > 0) & torch.isfinite(shift) & (shift < threshold)
    offsets = patch_offsets(radius, depth.device).float()
    src_rgb, _ = source.get_image()
    dst_rgb, _ = target.get_image()
    normal = src_render["rendered_normal"].permute(1, 2, 0).reshape(-1, 3)
    confidence = torch.zeros_like(shift)
    for ids in torch.nonzero(valid).flatten().split(4096):
        if not len(ids):
            continue
        patches = pixels[ids, None] / source.ncc_scale + offsets
        homography = rotation - translation[None, :, None] * normal[ids, None, :] / distance[ids, None, None]
        homography = target.get_k(target.ncc_scale) @ homography @ source.get_inv_k(source.ncc_scale)
        warped = patch_warp(homography, patches)
        ncc, _ = lncc(sample_rgb(src_rgb, patches), sample_rgb(dst_rgb, warped))
        confidence[ids] = (1 - ncc.reshape(-1, 3).mean(dim=1) / 2) * torch.exp(-shift[ids])
    return confidence.reshape(height, width)


def dump(scene, gaussians, pipe, background, app_model, opt, args, target):
    from gaussian_renderer import render

    views = sorted(scene.getTrainCameras(), key=lambda c: c.image_name)
    if len(views) != 3:
        raise ValueError(f"Expected three input cameras, found {len(views)}")
    outputs = [render(v, gaussians, pipe, background, app_model=app_model, return_depth_normal=False)
               for v in views]
    metadata = []
    for i, (view, result) in enumerate(zip(views, outputs)):
        neighbors = [j for j in range(3) if j != i]
        pair = torch.stack([pair_confidence(view, views[j], result, outputs[j], gaussians,
                                             opt.multi_view_pixel_noise_th, opt.multi_view_patch_size)
                            for j in neighbors])
        depth = result["plane_depth"].squeeze()
        alpha = result["rendered_alpha"].squeeze()
        confidence = pair.mean(dim=0)
        k, rt = view.get_calib_matrix_nerf()
        assert depth.shape == alpha.shape == confidence.shape
        assert torch.isfinite(depth).all() and torch.isfinite(alpha).all() and torch.isfinite(confidence).all()
        assert (alpha.min() >= -1e-5) and (alpha.max() <= 1.0001)
        np.savez_compressed(target / f"view_{i:02d}.npz", depth=depth.cpu().numpy(),
                            opacity=alpha.cpu().numpy(), confidence=confidence.cpu().numpy(),
                            pair_confidence=pair.cpu().numpy(), K=k.cpu().numpy(), world_to_camera=rt.cpu().numpy(),
                            normal_prior=view.gt_normal.cpu().numpy(), normal_edge=view.gt_normal_edge.cpu().numpy())
        metadata.append({"view": view.image_name, "neighbor_views": [views[j].image_name for j in neighbors],
                         "resolution": list(depth.shape), "positive_depth": float((depth > 0).float().mean()),
                         "positive_opacity": float((alpha > .01).float().mean()),
                         "positive_confidence": float((confidence > 0).float().mean())})
    result = {"scope": "input-only frozen cache; no reference scan or reconstruction score accessed",
              "source": args.source_path, "warmup_iteration": args.r16_step, "views": metadata}
    (target / "cache.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"The pinned DP-GS integration anchor changed: {old!r}")
    return text.replace(old, new, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3000)
    args = parser.parse_args()
    repo, scene, target = args.repo.resolve(), args.scene.resolve(), args.output.resolve()
    if not 0 < args.warmup < 10000:
        parser.error("Warm-up iteration must be between 1 and 9999")
    target.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    import gaussian_renderer

    renderer_path = repo / "gaussian_renderer/__init__.py"
    renderer = renderer_path.read_text(encoding="utf-8")
    renderer = replace_once(renderer, '"plane_depth": plane_depth,',
                            '"plane_depth": plane_depth, "rendered_alpha": rendered_alpha,')
    exec(compile(renderer, str(renderer_path), "exec"), gaussian_renderer.__dict__)
    train_path = repo / "train.py"
    train = train_path.read_text(encoding="utf-8")
    ending = "\n    app_model.save_weights(scene.model_path, opt.iterations)"
    train = replace_once(train, ending, "\n            if iteration == args.r16_step:\n"
                         "                r16_dump(scene, gaussians, pipe, background, app_model, opt, args, r16_target)\n"
                         "                return\n" + ending)
    train = replace_once(train, '    args = parser.parse_args(sys.argv[1:])',
                         '    args = parser.parse_args(sys.argv[1:])\n    args.r16_step = r16_iteration')
    sys.argv = [str(train_path), "-s", str(scene), "-m", str(target), "--dataset_name", "DTU", "--resolution", "2",
                "--iterations", "10000", "--sfm_type", "colmap_sfm", "--opacity_decay", "--depth_smooth_weight",
                "0.03", "--depth_propagation_iters", "10", "--checkpoint_iterations", str(args.warmup)]
    (target / "receipt.json").write_text(json.dumps({"argv": sys.argv,
                                                     "upstream_train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
                                                     "renderer_sha256": hashlib.sha256(renderer_path.read_bytes()).hexdigest()},
                                                    indent=2) + "\n", encoding="utf-8")
    namespace = {"__name__": "__main__", "__file__": str(train_path), "r16_iteration": args.warmup,
                 "r16_target": target, "r16_dump": dump}
    exec(compile(train, str(train_path), "exec"), namespace)
    if not (target / "cache.json").is_file() or not (target / f"chkpnt{args.warmup}.pth").is_file():
        raise RuntimeError("DP-GS finished without the expected checkpoint and ray cache")


if __name__ == "__main__":
    main()
