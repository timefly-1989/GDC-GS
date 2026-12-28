"""Compare CUDA ray-cutoff forward/backward with two exact ordinary renders."""

import argparse
from pathlib import Path
import sys

import torch

from dtu_r15_protocol import save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from diff_plane_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    from utils.graphics_utils import getProjectionMatrix

    dev = "cuda"
    size = 32
    pose = torch.eye(4, device=dev)
    project = getProjectionMatrix(.01, 100., 1., 1.).T.contiguous().cuda()
    settings = GaussianRasterizationSettings(size, size, .5463025, .5463025, torch.zeros(3, device=dev),
                                             1., pose, project, 0, torch.zeros(3, device=dev), False, True, False)
    renderer = GaussianRasterizer(raster_settings=settings)
    transition = .5
    ray = torch.full((size, size), 2.15, device=dev)
    ray[:, size // 2:] = 2.45
    ray[0, :] = 0.

    def basis(x, a, channel, append=False):
        feature = torch.stack((torch.zeros_like(channel), torch.zeros_like(channel),
                               -torch.ones_like(channel), channel, x[:, 2]), dim=1)
        if append:
            feature = torch.cat((feature.flatten(), ray.new_tensor([transition]), ray.flatten()))
        _, radii, _, fields, _ = renderer(means3D=x, means2D=torch.zeros_like(x), means2D_abs=torch.zeros_like(x),
                                          colors_precomp=torch.full_like(x, .5), opacities=a,
                                          scales=torch.full_like(x, .16),
                                          rotations=x.new_tensor([[1., 0., 0., 0.], [1., 0., 0., 0.]]), all_map=feature)
        assert (radii > 0).all()
        return fields[3]

    def evaluate(alternate):
        x = torch.tensor([[0., 0., 1.9], [.035, 0., 2.07]], device=dev, requires_grad=True)
        a = torch.tensor([[.63], [.58]], device=dev, requires_grad=True)
        if alternate:
            render = basis(x, a, x[:, 2], append=True)
        else:
            def at(cutoff):
                u = ((cutoff - x[:, 2]) / transition).clamp(0, 1)
                return basis(x, a, u.square() * (3 - 2 * u))
            render = torch.where(ray == 2.15, at(2.15), torch.where(ray == 2.45, at(2.45), 0.))
        return [render.detach(), *torch.autograd.grad(render.mean(), (x, a))]

    native = evaluate(True)
    expected = evaluate(False)
    report = {}
    for key, actual, truth in zip(("forward_map", "xyz_gradient", "opacity_gradient"), native, expected):
        torch.testing.assert_close(actual, truth, atol=2e-5, rtol=2e-4)
        report[key] = {"max_absolute_error": float((actual - truth).abs().max()),
                       "max_magnitude": float(truth.abs().max())}
    assert native[1][:, 2].abs().max() > 0 and native[2].abs().max() > 0
    save(args.output, report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
