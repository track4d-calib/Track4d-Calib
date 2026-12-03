import numpy as np
from scipy.spatial.transform import Rotation

from .correspondences import cells


def rotvec(m):
    return (
        Rotation.from_matrix(m.reshape(-1, 3, 3))
        .as_rotvec()
        .reshape(m.shape[:-2] + (3,))
    )


def exprot(x):
    return (
        Rotation.from_rotvec(x.reshape(-1, 3))
        .as_matrix()
        .reshape(x.shape[:-1] + (3, 3))
    )


def residuals(R, C, rig_span):
    W = R.swapaxes(-1, -2)
    step = rotvec(W[1:] @ R[:-1])
    middle = exprot(0.5 * rotvec(W[2:] @ R[:-2])) @ W[:-2]
    return dict(
        rotation=(
            np.rad2deg(step),
            np.rad2deg(rotvec(W[1:-1] @ middle.swapaxes(-1, -2))),
        ),
        center=(
            100 * np.diff(C, axis=0) / rig_span,
            100 * (C[1:-1] - (C[:-2] + C[2:]) / 2) / rig_span,
        ),
    )


def reversal_flags(steps, midpoints, kind):
    length = np.linalg.norm(steps, axis=-1)
    dot = (steps[1:] * steps[:-1]).sum(-1)
    floor, amplitude = (0.05, 0.2) if kind == "rotation" else (0.02, 0.10)
    smaller = np.minimum(length[:-1], length[1:])
    reversal = (dot <= -0.5 * length[:-1] * length[1:]) & (smaller > floor)
    bursts = np.count_nonzero(
        np.lib.stride_tricks.sliding_window_view(reversal, 5).sum(-1) >= 3
    )
    out = reversal & (np.linalg.norm(midpoints, axis=-1) > amplitude)
    for k in np.flatnonzero(out):
        neighbors = [
            i
            for i in range(max(0, k - 4), min(len(length), k + 6))
            if i not in (k, k + 1)
        ]
        out[k] &= smaller[k] > 3 * np.median(length[neighbors])
    return out, bursts


def motion_state(rotations, centers, span, kind):
    steps, mids = residuals(rotations[:, None], centers[:, None], span)[kind]
    steps, mids = steps[:, 0], mids[:, 0]
    spikes, count = reversal_flags(steps, mids, kind)
    speed = np.linalg.norm(steps, axis=-1)
    floor = 0.05 if kind == "rotation" else 0.02
    turns = ((steps[1:] * steps[:-1]).sum(axis=1) <= -0.5 * speed[1:] * speed[:-1]) & (np.minimum(speed[1:], speed[:-1]) > floor)
    windows = np.flatnonzero(np.convolve(turns.astype(int), np.ones(5, int), "valid") >= 3)
    mask = spikes.copy()
    for start in windows:
        mask[start:start + 5] |= turns[start:start + 5]
    return np.flatnonzero(mask) + 1, spikes, count


def frame_loss(obs, j, times, role, cameras, view, rotations, centers, resolution):
    losses = []
    for t in times:
        xyz, uv = obs[j, t, role][:2]
        label = cells(uv, *resolution)
        bins = np.unique(label)
        if len(xyz) < 8 or len(bins) < 4:
            return None
        r, c = rotations[t], centers[t]
        error = np.linalg.norm(cameras[t][view].project(xyz, r, -r @ c) - uv, axis=1)
        error = np.minimum(4.0, error * (512 / max(resolution)))
        error[(xyz - c) @ r[2] <= 0] = 4.0
        losses.append(np.mean([np.mean(error[label == b]) for b in bins]))
    return np.array(losses)


def refine_velocity(rotations, centers, cameras, views, anchors, obs, resolution, span):
    result_r, result_c = rotations.copy(), centers.copy()
    for j, view in enumerate(views):
        r, c = result_r[:, j], result_c[:, j]
        for kind in ("rotation", "center"):
            if kind == "center" and np.max(np.linalg.norm(c - np.median(c, axis=0), axis=1)) <= 0.0002 * span:
                continue
            times, old_spikes, old_count = motion_state(r, c, span, kind)
            times = np.setdiff1d(times, anchors)
            if not len(times):
                continue
            before = {fold: frame_loss(obs, j, times, fold, cameras, view, r, c, resolution) for fold in (1, 2)}
            if any(x is None for x in before.values()):
                continue
            if kind == "rotation":
                left, right = r[times - 1], r[times + 1]
                arc = Rotation.from_matrix(right @ left.transpose(0, 2, 1)).as_rotvec()
                middle = Rotation.from_rotvec(arc * 0.5).as_matrix() @ left
                delta = Rotation.from_matrix(middle @ r[times].transpose(0, 2, 1)).as_rotvec()
            else:
                delta = 0.5 * (c[times - 1] + c[times + 1]) - c[times]
            options = []
            for fraction in (0.5, 1.0):
                nr, nc = r.copy(), c.copy()
                if kind == "rotation":
                    nr[times] = Rotation.from_rotvec(fraction * delta).as_matrix() @ r[times]
                else:
                    nc[times] += fraction * delta
                _, spikes, count = motion_state(nr, nc, span, kind)
                if np.any(spikes & ~old_spikes) or count > old_count:
                    continue
                score = frame_loss(obs, j, times, 1, cameras, view, nr, nc, resolution)
                if score.mean() < before[1].mean() and np.percentile(score, 90) <= np.percentile(before[1], 90):
                    options.append((score.mean(), nr, nc))
            if not options:
                continue
            _, nr, nc = min(options, key=lambda x: x[0])
            confirmation = frame_loss(obs, j, times, 2, cameras, view, nr, nc, resolution)
            if confirmation.mean() < before[2].mean() and np.percentile(confirmation, 90) <= np.percentile(before[2], 90):
                r[:], c[:] = nr, nc
    return result_r, result_c
