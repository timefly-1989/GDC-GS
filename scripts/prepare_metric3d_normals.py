"""Cache shared Metric3D ViT-Large priors with the DP-GS author's RGB preprocessing."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from dtu_r15_protocol import digest, save


WEIGHT_SHA = "15328ffc42b528b95f188687418f6f03b3f123eb34ccdbd686c112abbea6d972"


def load_model(repo, checkpoint):
    if digest(checkpoint) != WEIGHT_SHA:
        raise ValueError("Metric3D checkpoint differs from its official SHA-256")
    sys.path.insert(0, str(repo))
    from mmengine import Config
    from mono.model.monodepth_model import get_configured_monodepth_model

    cfg = Config.fromfile(repo / "mono/configs/HourglassDecoder/vit.raft5.large.py")
    model = get_configured_monodepth_model(cfg)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")["model_state_dict"]
    state = {key.removeprefix("module."): tensor for key, tensor in state.items()}
    mismatches = model.load_state_dict(state, strict=False)
    if len(mismatches.missing_keys) > 10:
        raise ValueError(f"Official checkpoint does not cover the model: {mismatches}")
    print(f"Metric3D loaded; missing={mismatches.missing_keys}, unexpected={mismatches.unexpected_keys}", flush=True)
    return model.eval().cuda()


@torch.inference_mode()
def normals(model, path):
    image = np.asarray(Image.open(path).convert("RGB"))
    pixels = torch.tensor(image, device="cuda", dtype=torch.float32).permute(2, 0, 1)[None]
    mean = pixels.new_tensor([123.675, 116.28, 103.53])[None, :, None, None]
    std = pixels.new_tensor([58.395, 57.12, 57.375])[None, :, None, None]
    _, _, predictions = model.inference({"input": (pixels - mean) / std})
    normal = predictions["prediction_normal"][:, :3]
    normal = F.interpolate(normal, image.shape[:2], mode="bilinear", align_corners=False)
    if not torch.isfinite(normal).all():
        raise ValueError(f"Non-finite Metric3D normal: {path}")
    return normal[0].permute(1, 2, 0).cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    cases = sorted(p.parent for p in args.input.rglob("initialization.json"))
    if args.limit is not None:
        cases = cases[:args.limit]
    if not cases:
        raise ValueError("No completed camera initializations are available")
    args.cache.mkdir(parents=True, exist_ok=True)
    model = None
    receipt = {"weight_sha256": WEIGHT_SHA, "cases": {}}
    for case in cases:
        output = case / "normals_metric3d"
        output.mkdir(exist_ok=True)
        images = sorted((case / "images").glob("*.png"))
        if len(images) != 3:
            raise ValueError(f"Expected three input photos: {case}")
        for photo in images:
            cached = args.cache / (digest(photo) + ".npy")
            if not cached.is_file():
                if model is None:
                    model = load_model(args.repo.resolve(), args.checkpoint.resolve())
                values = normals(model, photo)
                partial = cached.with_suffix(".working")
                with partial.open("wb") as handle:
                    np.save(handle, values)
                partial.replace(cached)
            dest = output / (photo.stem + ".npy")
            if not dest.exists():
                os.link(cached, dest)
        receipt["cases"][case.name] = [p.name for p in images]
        save(args.receipt, receipt)
        print(f"Normals {len(receipt['cases'])}/{len(cases)}: {case.name}", flush=True)


if __name__ == "__main__":
    main()
