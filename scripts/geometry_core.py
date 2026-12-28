"""Visibility and free-space primitives for calibrated axial depths."""
import numpy as np
import torch

UNKNOWN, SUPPORTED, OCCLUDED, CONFLICT = range(4)


def project(source_xy, depth, source_intrinsics, source_world_to_camera,
            target_intrinsics, target_world_to_camera):
    """Unproject source pixels and project into the target camera."""
    homogeneous = torch.cat((source_xy, torch.ones_like(source_xy[..., :1])), dim=-1)
    source_ray = torch.linalg.solve(source_intrinsics, homogeneous.T).T
    local = source_ray * depth[..., None]
    pose = torch.linalg.solve(source_world_to_camera.T, target_world_to_camera.T).T
    camera = local @ pose[:3, :3].T + pose[:3, 3]
    image = camera @ target_intrinsics.T
    z = camera[..., 2]
    valid = torch.isfinite(image).all(dim=-1) & (z > 0) & torch.isfinite(depth) & (depth > 0)
    divisor = torch.where(valid, image[..., 2], torch.ones_like(z))
    return image[..., :2] / divisor[..., None], z, valid


def scene_equal_quantiles(scene_residuals, levels=(.05, .95)):
    """Estimate empirical quantiles with equal total mass for each scene."""
    valid = [np.asarray(v, dtype=np.float64).reshape(-1) for v in scene_residuals]
    valid = [v[np.isfinite(v)] for v in valid]
    valid = [v for v in valid if len(v)]
    if not valid:
        raise ValueError("No finite residuals in the calibration scenes")
    values = np.concatenate(valid)
    weights = np.concatenate([np.full(len(v), 1 / (len(valid) * len(v))) for v in valid])
    order = np.argsort(values, kind="stable")
    cdf = weights[order].cumsum()
    index = np.searchsorted(cdf, levels, side="left").clip(0, len(values) - 1)
    return values[order][index]


def intervals(reference_depth, residual_limits):
    lower, upper = residual_limits
    if not -1. < lower <= upper:
        raise ValueError("Invalid relative depth interval")
    return reference_depth * (1. + lower), reference_depth * (1. + upper)


def classify(depth, lower, upper, epsilon, local_valid, reprojection_ok, free_space_ok):
    """Evaluate one candidate against each target-ray interval."""
    valid = (local_valid & torch.isfinite(depth) & (depth > 0)
             & torch.isfinite(lower) & torch.isfinite(upper) & (0 < lower) & (lower <= upper))
    state = torch.full_like(depth, UNKNOWN, dtype=torch.int8)
    state[valid & reprojection_ok & (lower <= depth) & (depth <= upper)] = SUPPORTED
    state[valid & (depth > upper + epsilon)] = OCCLUDED
    state[valid & free_space_ok & (depth < lower - epsilon)] = CONFLICT
    return state


def aggregate(states, weak_weight, free_space_enabled=True):
    """Return candidate depth weights and a mask of target rays to penalize."""
    support = (states == SUPPORTED).any(dim=-1)
    conflicts = (states == CONFLICT) & free_space_enabled
    conflict = conflicts.any(dim=-1)
    reject = conflict & ~support
    normal = support & ~conflict
    weights = torch.full_like(support, weak_weight, dtype=torch.float32)
    weights[normal] = 1
    weights[reject] = 0
    return weights, conflicts & reject[..., None]


def propagated_loss(depth, proposed_depth, candidate_weights, weak_clip):
    residual = (depth - proposed_depth).abs()
    residual = torch.where(candidate_weights < 1, residual.clamp(max=weak_clip), residual)
    return (residual * candidate_weights).sum() / max(1, residual.numel())


def free_space_loss(depth, compositing_weight, cutoff, target_rays, transition):
    """Sum front contribution per ray, then average over deduplicated rays."""
    if transition <= 0:
        raise ValueError("The free-space transition width must be positive")
    x = ((cutoff[..., None] - depth) / transition).clamp(0, 1)
    front = (compositing_weight * (x * x * (3 - 2 * x))).sum(dim=-1)
    return (front * target_rays).sum() / target_rays.sum().clamp(min=1)
