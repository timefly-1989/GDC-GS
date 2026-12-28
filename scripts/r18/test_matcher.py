"""CPU regression checks for signed depth updates, using a plane at z=1 m."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from matcher import Match, moment_weight


def plane(root, disparity):
    h, w, f = 48, 864, 1024.
    y, x = np.mgrid[:h, :w]
    tex = np.rint(128 + 52*np.sin(.81*x+.29*y) + 44*np.cos(.34*x-.84*y)
                  + 23*np.sin(1.21*x-.57*y)).astype(np.uint8)
    graph = {"a": ["b", "c"], "b": [], "c": []}
    (root / "images").mkdir(exist_ok=True)
    (root / "cache.json").write_text(json.dumps(
        {"source": str(root), "views": [{"view": n} for n in graph]}))
    for i, (name, shift) in enumerate(zip(graph, (0, disparity, -disparity))):
        # x' = x + f t_x / z. Test patches lie wholly within the overlap.
        pose = np.eye(4)
        pose[0, 3] = shift/f
        Image.fromarray(np.roll(tex, shift, axis=1)).save(root / "images" / (name+".png"))
        np.savez(root / f"view_{i:02d}.npz", depth=np.ones((h, w)), opacity=np.ones((h, w)),
                 K=[[f, 0, w/2], [0, f, h/2], [0, 0, 1]], world_to_camera=pose,
                 normal_prior=np.broadcast_to([0, 0, -1], (h, w, 3)))
    return Match(root, graph, device="cpu")


def test_matcher():
    xy = torch.cartesian_prod(torch.arange(408, 456, 6), torch.arange(8, 41, 4))
    stats = {}
    with TemporaryDirectory() as folder:
        for s in (384, 128):  # Exercise the pixel and relative-depth bounds.
            m = plane(Path(folder), s)
            for sign in (-1, 1):
                d = torch.full((len(xy),), 1. + sign/s)
                step, key = m.suggest("a", xy, d)
                limit = torch.minimum(.004*d, 1.2*d.square()/s)
                assert torch.all(step.abs() <= limit + 1e-7)
                assert torch.any(step.abs() >= .99*limit)
                used = step != 0
                assert used.sum() > len(xy)//2 and torch.all((key == 0) | (key == 1))
                assert torch.all(step[used]*sign < 0)
                assert torch.all((d+step-1).abs()[used] < (d-1).abs()[used])
                stats[f"accepted_{s}_{sign}"] = int(used.sum())

        # Both target images move one pixel left. Their baselines have opposite
        # signs, so matching either would imply opposite corrections at z=1.
        d = torch.ones(len(xy))
        moves = []
        for n in ("b", "c"):
            m.view[n]["img"] = m.view[n]["img"].roll(-1, dims=1)
            moves.append(m.pair("a", n, xy, d)[0])
        conflict = moves[0]*moves[1] < 0
        assert conflict.sum() > len(xy)//2
        assert torch.all(m.suggest("a", xy, d)[0][conflict] == 0)
        stats["conflicts_abstained"] = int(conflict.sum())
        m.view["a"]["img"].fill_(.5)
        assert torch.all(m.pair("a", "b", xy, d)[1] == 0)
        m = plane(Path(folder), 0)
        assert torch.all(m.pair("a", "b", xy, d)[1] == 0)
    print(json.dumps(stats))


def test_moments():
    for a, b, c, expected in [(4, 1, 0, .8), (4, 1, -1, 5/7), (1, 1, 1, 0),
                              (1, 4, 1.5, 0), (4, 1, 1.5, 1)]:
        assert abs(moment_weight(a, b, c) - expected) < 1e-12


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_matcher()
    test_moments()
    print("PASS: signed steps, both bounds, conflicts, texture, parallax and moments")
