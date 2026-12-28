"""Recompute the step-3000 geometry audit from a local copy of the DP-GS project.

Usage: python -B audit_anchors.py PROJECT_ROOT
Requires NumPy, SciPy and plyfile. No image files or GPU are needed.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def evaluate(left, right, confidence):
    """Enumerate all exposed seeds, before normal propagation and correction."""
    h, w = right['depth'].shape
    y, x = np.nonzero(confidence > 0.6)
    pred, ref = left['depth'][y, x], left['ref'][y, x]
    assert np.all(np.isfinite(pred) & (pred > 0))
    rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(left['K'].astype('f8')).T
    transform = right['pose'].astype('f8') @ np.linalg.inv(left['pose'].astype('f8'))
    rotated = rays @ transform[:3, :3].T

    def project(depth):
        xyz = rotated * depth[:, None] + transform[:3, 3]
        p = xyz @ right['K'].T
        uv = p[:, :2] / np.maximum(p[:, 2:], 1e-12)
        return uv, xyz[:, 2]

    estimated_uv, estimated_z = project(pred)
    reference_uv, reference_z = project(ref)
    assert np.all((estimated_z > 0) & np.isfinite(estimated_uv).all(axis=1))
    u, v = np.rint(reference_uv).astype('i8').T
    inside = ((ref > 0) & (reference_z > 0) & (u >= 0) & (v >= 0) & (u < w) & (v < h))
    z = right['ref'][v.clip(0, h-1), u.clip(0, w-1)]
    # Visibility is determined only by the two reference depth maps.
    residual_mm = np.abs(z - reference_z) * 1000
    err = np.linalg.norm(estimated_uv - reference_uv, axis=1)
    out = dict(anchors=len(x), source_ref=int((ref > 0).sum()),
               target_ref=int((inside & (z > 0)).sum()))
    for tol in (1, 2, 5):
        visible = inside & (z > 0) & (residual_mm <= tol)
        out[f'visible_{tol}mm'] = int(visible.sum())
        for threshold in (1, 2, 5):
            out[f'bad_{threshold}px_{tol}mm'] = int((visible & (err > threshold)).sum())
    return out


def main(root):
    sys.path.insert(0, str(root / 'scripts'))
    from dtu_r15_protocol import reference_cloud, reference_path
    from fit_dtu_depth_intervals import front_depth

    run = root / 'results/r18_development_20261217'
    manifest = read_json(run / 'manifest.json')
    adjacency = read_json(run / 'adjacency.json')
    results = []
    for scan in sorted({int(key[4:7]) for key in manifest['cases']}):
        truth = reference_cloud(reference_path(scan), voxel_mm=None)
        for case in sorted(key for key in manifest['cases'] if int(key[4:7]) == scan):
            cache = root / 'results/r16_development/validation' / case
            hashes = manifest['input_sha256'][case]
            assert digest(cache / 'cache.json') == hashes['cache.json']
            meta = read_json(cache / 'cache.json')
            assert meta['warmup_iteration'] == 3000 and len(meta['views']) == 3
            data = {}
            for i, view in enumerate(meta['views']):
                archive = cache / f'view_{i:02d}.npz'
                assert digest(archive) == hashes[archive.name]
                with np.load(archive, allow_pickle=False) as f:
                    d, k, pose = f['depth'], f['K'], f['world_to_camera']
                    assert d.shape == (560, 760)
                    data[view['view']] = dict(
                        K=k, pose=pose, depth=d, ref=front_depth(truth, k, pose, d.shape),
                        confidences=dict(zip(view['neighbor_views'], f['pair_confidence'])),
                        archive_sha256=hashes[archive.name])
            for source, left in sorted(data.items()):
                assert set(left['confidences']) == set(data) - {source}
                for target, confidence in sorted(left['confidences'].items()):
                    a = adjacency[case]
                    initial = int(target in a['original'][source])
                    selected = int(target in a['neighbors'][source])
                    assert initial <= selected
                    results.append(dict(
                        case=case, source=source, target=target, initial=initial, selected=selected,
                        **evaluate(left, data[target], confidence),
                        source_cache_sha256=left['archive_sha256']))
            print(case, 'directions', len(results), flush=True)
        del truth
    assert len(results) == 144
    with (OUT / 'anchor_directions.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
