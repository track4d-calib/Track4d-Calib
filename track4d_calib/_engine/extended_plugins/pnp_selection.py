import cv2
import numpy as np


def track_geometry(bundle, frame, static_cameras, target_views, reprojection_limit):
    pixels = bundle["tracks"][:, frame]
    visible = bundle["visibility"][:, frame] & np.isfinite(pixels).all(axis=-1)
    index = {view: i for i, view in enumerate(bundle["views"])}
    static = [index[v] for v in static_cameras]
    targets = [index[v] for v in target_views]
    ids = np.flatnonzero((visible[static].sum(axis=0) >= 2) & visible[targets].any(axis=0))
    points = np.zeros((pixels.shape[1], 3))
    inliers = np.zeros(len(points), dtype=int)
    quality = np.zeros(len(points))
    if not len(ids):
        return points, inliers, quality

    normal = np.zeros((len(ids), 3, 3))
    rhs = np.zeros((len(ids), 3))
    eye = np.eye(3)
    errors = np.full((len(static), len(ids)), np.nan)
    observations = []
    for view, camera in static_cameras.items():
        rows = np.flatnonzero(visible[index[view], ids])
        if not len(rows):
            continue
        uv = pixels[index[view], ids[rows]].astype(float)
        xy = cv2.undistortPoints(uv[:, None], camera.K, camera.D)[:, 0]
        rays = np.column_stack((xy, np.ones(len(xy)))) @ camera.R
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        projector = eye - rays[:, :, None] * rays[:, None, :]
        normal[rows] += projector
        rhs[rows] += projector @ camera.camera_center.ravel()
        observations.append((camera, rows, uv))

    xyz = np.linalg.solve(normal + 1e-12 * eye, rhs[:, :, None])[:, :, 0]
    points[ids] = xyz
    for i, (camera, rows, uv) in enumerate(observations):
        projected = cv2.projectPoints(xyz[rows], cv2.Rodrigues(camera.R)[0], camera.T, camera.K, camera.D)[0][:, 0]
        error = np.linalg.norm(projected - uv, axis=1)
        depth = (xyz[rows] - camera.camera_center.ravel()) @ camera.R[2]
        inliers[ids[rows]] += (error <= reprojection_limit) & (depth > 0)
        errors[i, rows] = error
    strength = np.maximum(0, np.linalg.eigvalsh(normal)[:, 0]) / np.isfinite(errors).sum(axis=0).clip(min=1)
    quality[ids] = np.nan_to_num(np.sqrt(strength) / (1 + (np.nanmedian(errors, axis=0) / reprojection_limit) ** 2))
    return points, inliers, quality


def select_points(candidates, geometry, camera, resolution, limit):
    if len(candidates) <= limit:
        return candidates
    xyz, inliers, quality = geometry
    ids = np.array([row[1] for row in candidates])
    order = np.lexsort((np.arange(len(ids)), -quality[ids], -inliers[ids]))[:2 * limit]
    uv = np.array([candidates[i][3] for i in order])
    grid = np.array([6, 4])
    cells = (uv * (grid / resolution)).astype(int).clip(0, grid - 1) @ [1, 6]
    depths = (xyz[ids[order]] - camera.camera_center.ravel()) @ camera.R[2]
    rounds = np.zeros(len(order), dtype=int)
    for cell in np.unique(cells):
        members = np.flatnonzero(cells == cell)
        far = depths[members] > np.median(depths[members])
        first = far == far[0]
        slots = np.empty(len(members), dtype=int)
        slots[first] = 2 * np.arange(first.sum())
        slots[~first] = 2 * np.arange((~first).sum()) + 1
        rounds[members[np.argsort(slots)]] = np.arange(len(members))
    selected = np.argsort(rounds, kind="stable")[:limit]
    return [candidates[i] for i in order[selected]]
