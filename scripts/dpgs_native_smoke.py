"""Exercise DP-GS native nearest neighbours and plane render gradients on one L20."""
import json

import torch
from diff_plane_rasterization import GaussianRasterizationSettings as PlaneGaussianRasterizationSettings
from diff_plane_rasterization import GaussianRasterizer as PlaneGaussianRasterizer
from simple_knn._C import distCUDA2
from utils.graphics_utils import getProjectionMatrix


def main():
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    rng = torch.Generator(device=device).manual_seed(22)
    points = torch.rand((1024, 3), device=device, generator=rng)
    distances = distCUDA2(points)
    assert distances.numel() == len(points) and torch.isfinite(distances).all()
    xyz = torch.tensor([[0.0, 0.0, 2.0]], device=device, requires_grad=True)
    opacity = torch.tensor([[0.75]], device=device, requires_grad=True)
    screen = torch.zeros_like(xyz, requires_grad=True)
    view = torch.eye(4, device=device)
    projection = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=1.0, fovY=1.0).T.contiguous().to(device)
    settings = PlaneGaussianRasterizationSettings(
        image_height=32, image_width=32, tanfovx=0.5463025, tanfovy=0.5463025,
        bg=torch.zeros(3, device=device), scale_modifier=1.0,
        viewmatrix=view, projmatrix=projection, sh_degree=0, campos=torch.zeros(3, device=device),
        prefiltered=False, render_geo=True, debug=False,
    )
    raster = PlaneGaussianRasterizer(raster_settings=settings)
    color, radii, _, _, depth = raster(
        means3D=xyz, means2D=screen, means2D_abs=torch.zeros_like(xyz, requires_grad=True),
        colors_precomp=torch.tensor([[0.5, 0.6, 0.7]], device=device),
        opacities=opacity, scales=torch.full((1, 3), 0.1, device=device),
        rotations=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device),
        all_map=torch.tensor([[0.0, 0.0, -1.0, 1.0, 2.0]], device=device),
    )
    assert color.shape == (3, 32, 32) and torch.isfinite(color).all()
    assert radii.item() > 0 and torch.isfinite(depth).all()
    color.sum().backward()
    torch.cuda.synchronize()
    assert opacity.grad is not None and opacity.grad.item() > 0
    print(json.dumps({"device": torch.cuda.get_device_name(0), "knn_points": len(points),
                      "rasterized_radius_px": radii.item(), "peak_mib": torch.cuda.max_memory_reserved() // 2**20,
                      "opacity_gradient": opacity.grad.item()}))


if __name__ == "__main__":
    main()