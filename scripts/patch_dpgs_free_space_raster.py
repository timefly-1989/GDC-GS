"""Build an isolated DP-GS rasterizer with an optional differentiable per-ray front map."""

import argparse
from pathlib import Path
import re
import shutil


def replace(path, old, new, count=1):
    data = path.read_text(encoding="utf-8")
    if data.count(old) != count:
        raise ValueError(f"Unexpected upstream anchor count in {path.name}: {old!r}")
    path.write_text(data.replace(old, new), encoding="utf-8")


def patch(root):
    cuda = root / "cuda_rasterizer"
    interface = root / "rasterize_points.cu"
    for name in ("rasterizer.h", "rasterizer_impl.cu"):
        for attr in ("all_map", "all_maps"):
            old = f"const float* {attr},\n"
            replace(cuda / name, old, old + "\t\t\tconst float* ray_cutoffs,\n")
    for name, attr in (("forward", "all_map"), ("backward", "all_maps")):
        for suffix in ("h", "cu"):
            old = f"const float* {attr},\n"
            replace(cuda / f"{name}.{suffix}", old, old + "\t\tconst float* ray_cutoffs,\n")
        old = f"const float* __restrict__ {attr},\n"
        replace(cuda / f"{name}.cu", old, old + "\tconst float* __restrict__ ray_cutoffs,\n")
        old = f"\t\t{attr},\n"
        replace(cuda / f"{name}.cu", old, old + "\t\tray_cutoffs,\n")
        replace(cuda / "rasterizer_impl.cu", old, old + "\t\tray_cutoffs,\n")

    # The first P x NUM_ALL_MAP values retain the upstream layout. A front-only
    # pass appends the transition width followed by its H x W read-only cutoffs.
    text = interface.read_text(encoding="utf-8")
    for attr in ("all_map", "all_maps"):
        line = rf"(?m)^([\t ]*)({attr}\.contiguous\(\)\.data<float>\(\),)[\t ]*$"
        new = rf"\1\2\n\1{attr}.numel() > P * NUM_ALL_MAP ? {attr}.data_ptr<float>() + P * NUM_ALL_MAP : nullptr,"
        text, count = re.subn(line, new, text)
        if count != 1:
            raise ValueError(f"Unexpected tensor pointer call counts for {attr}")
    interface.write_text(text, encoding="utf-8")
    replace(interface, "torch::zeros({P, NUM_ALL_MAP}, means3D.options())", "torch::zeros_like(all_maps)")

    replace(cuda / "forward.cu", "for (int ch = 0; ch < ALL_MAP; ch++)\n"
            "\t\t\t\t\tAll_map[ch] += all_map[collected_id[j] * ALL_MAP + ch] * alpha * T;",
            """for (int ch = 0; ch < ALL_MAP; ch++) {
                    float value = all_map[collected_id[j] * ALL_MAP + ch];
                    if (ray_cutoffs != nullptr && ch == 3) {
                        const float u = fminf(1.0f, fmaxf(0.0f, (ray_cutoffs[1 + pix_id] - value) / ray_cutoffs[0]));
                        value = u * u * (3.0f - 2.0f * u);
                    }
                    All_map[ch] += value * alpha * T;
                }""")
    replace(cuda / "backward.cu", "const float c = collected_all_maps[ch * BLOCK_SIZE + j];",
            """float c = collected_all_maps[ch * BLOCK_SIZE + j];
                    float value_derivative = 1.0f;
                    if (ray_cutoffs != nullptr && ch == 3) {
                        const float transition = ray_cutoffs[0];
                        const float u = fminf(1.0f, fmaxf(0.0f, (ray_cutoffs[1 + pix_id] - c) / transition));
                        c = u * u * (3.0f - 2.0f * u);
                        value_derivative = -6.0f * u * (1.0f - u) / transition;
                    }""")
    replace(cuda / "backward.cu", "dL_dall_map[global_id * MAP_N + ch]), dchannel_dcolor * dL_dchannel)",
            "dL_dall_map[global_id * MAP_N + ch]), dchannel_dcolor * dL_dchannel * value_derivative)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True)
    a = p.parse_args()
    shutil.copytree(a.upstream, a.destination,
                    ignore=shutil.ignore_patterns(".git", "build", "__pycache__", "*.egg-info"))
    patch(a.destination)


if __name__ == "__main__":
    main()
