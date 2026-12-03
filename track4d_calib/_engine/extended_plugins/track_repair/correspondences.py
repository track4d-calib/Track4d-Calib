import cv2
import numpy as np
from scipy.spatial.distance import pdist, squareform


def stratify(uv, quality, width, height, limit):
    labels = cells(uv, width, height)
    order = np.lexsort((-quality, labels))
    _, starts, counts = np.unique(labels[order], return_index=True, return_counts=True)
    rounds = np.arange(len(order)) - np.repeat(starts, counts)
    return order[np.argsort(rounds, kind="stable")[:limit]]


def cells(uv, width, height):
    return (uv * np.array([6 / width, 6 / height])).astype(int).clip(0, 5) @ [1, 6]


def triangulate(ids, pixels, visible, rig, distances):
    points = np.full((len(ids), 3), np.nan)
    pairs = {}
    for index, track in enumerate(ids):
        supports = np.flatnonzero(visible[:, track])
        separation = distances[np.ix_(supports, supports)]
        first, second = np.unravel_index(separation.argmax(), separation.shape)
        pairs.setdefault((supports[first], supports[second]), []).append(index)

    for pair, slots in pairs.items():
        tracks = ids[slots]
        projections, normalized, rays = [], [], []
        for view in pair:
            cam = rig[view]
            uv = np.float64(pixels[view, tracks])
            xy = cv2.undistortPoints(uv[:, None], cam.intrinsic, cam.distortion).reshape(-1, 2)
            direction = np.column_stack((xy, np.ones(len(xy)))) @ cam.rotation
            rays.append(direction / np.linalg.norm(direction, axis=1)[:, None])
            projections.append(np.column_stack((cam.rotation, cam.translation)))
            normalized.append(xy.T)
        homogeneous = cv2.triangulatePoints(*projections, *normalized).T
        valid = np.abs(homogeneous[:, 3]) > 1e-10
        xyz = homogeneous[:, :3] / np.where(valid, homogeneous[:, 3], 1)[:, None]
        valid &= (rays[0] * rays[1]).sum(1) <= np.cos(np.deg2rad(0.5))
        for view in pair:
            cam = rig[view]
            residual = cam.project(xyz, cam.rotation, cam.translation) - pixels[view, tracks]
            valid &= (np.linalg.norm(residual, axis=1) <= 2.5) & (
                xyz @ cam.rotation[2] + cam.translation[2, 0] > 0)
        points[np.asarray(slots)[valid]] = xyz[valid]
    return points


def triangulated_tracks(cal, views, statics, rig, frames):
    from runtime.sparse.track_partition import anchor_offsets, persistent_ids

    ns = len(statics)
    dist = squareform(pdist([c.center for c in rig]))
    ofs = anchor_offsets(cal)
    records = []
    for t in range(frames):
        d = cal / f"cotracker_cached_tracks/f{t:06d}"
        ids = persistent_ids(cal, t, ofs)
        names = (d / "views.txt").read_text().split()
        idx = [names.index(v) for v in statics + views]
        uv = np.load(d / "tracks.npy", mmap_mode="r")[idx, 0].astype(float)
        vis = np.load(d / "visibility.npy", mmap_mode="r")[idx, 0].astype(
            bool
        ) & np.isfinite(uv).all(-1)
        qual = np.load(d / "track_quality.npy", mmap_mode="r")[idx, 0]
        use = np.flatnonzero((vis[:ns].sum(0) >= 2) & vis[ns:].any(0))
        X = triangulate(use, uv[:ns], vis[:ns], rig, dist)
        finite = np.isfinite(X).all(1)
        use, X = use[finite], X[finite]
        su = uv[:ns, use]
        support = vis[:ns, use].copy()
        for i, c in enumerate(rig):
            if not len(X):
                break
            e = np.linalg.norm(c.project(X, c.rotation, c.translation) - su[i], axis=-1)
            support[i] &= (e <= 2.5) & ((X - c.center) @ c.rotation[2] > 0)
        keep = support.sum(0) >= 2
        X, use, support, su = X[keep], use[keep], support[:, keep], su[:, keep]
        for _ in range(2):
            H = np.zeros((len(X), 3, 3))
            g = np.zeros((len(X), 3))
            for i, c in enumerate(rig):
                ix = np.flatnonzero(support[i])
                if not len(ix):
                    continue
                pix, jac = cv2.projectPoints(
                    X[ix],
                    cv2.Rodrigues(c.rotation)[0],
                    c.translation,
                    c.intrinsic,
                    c.distortion,
                )
                J = jac.reshape(len(ix), 2, -1)[:, :, 3:6] @ c.rotation
                H[ix] += J.transpose(0, 2, 1) @ J
                g[ix] += np.einsum("nki,nk->ni", J, pix[:, 0] - su[i, ix])
            X -= np.linalg.solve(H + 1e-8 * np.eye(3), g[:, :, None])[:, :, 0]
        records.append(
            (ids[use], X, uv[ns:, use], vis[ns:, use], qual[ns:, use])
        )
    anchor_frames = sorted(ofs)
    source = {}
    for f in anchor_frames:
        for i, identity in enumerate(records[f][0]):
            assert int(identity) not in source
            source[int(identity)] = (f, i)
    return records, source


def geometry(tracks, resolution, views, R, C):
    from runtime.sparse.track_partition import identity_roles

    records, source = tracks
    w, h = resolution
    packets = {}
    for f, (ids, X, uv, vis, qual) in enumerate(records):
        roles = identity_roles(ids)
        for j in range(len(views)):
            ok = vis[j] & (((X - C[f, j]) @ R[f, j, 2]) > 1e-8)
            for role, limit in enumerate((48, 24, 24)):
                ix = np.flatnonzero(ok & (roles == role))
                ix = ix[stratify(uv[j, ix], qual[j, ix], w, h, limit)]
                packets[j, f, role] = (X[ix], uv[j, ix])
                if role == 0:
                    origins = np.full(len(ix), -1, int)
                    locations = np.zeros((len(ix), 3))
                    pixels = np.zeros((len(ix), 2))
                    for hidx, item in enumerate(ix):
                        owner = source.get(int(ids[item]))
                        if owner is None:
                            continue
                        a, k = owner
                        if a == f or not records[a][3][j, k]:
                            continue
                        pt = records[a][1][k]
                        if (pt - C[a, j]) @ R[a, j, 2] <= 1e-8:
                            continue
                        origins[hidx], locations[hidx], pixels[hidx] = (
                            a,
                            pt,
                            records[a][2][j, k],
                        )
                    packets[j, f, role] += ((origins, locations, pixels),)
    return packets


def select_anchor_points(
    original, xyz, uv, labels, camera, rotation, center, span, scale
):
    depths = (xyz - center) @ rotation[2]
    proposal = original.copy()
    for cell in np.unique(labels[original]):
        slots = np.flatnonzero(labels[original] == cell)
        indices = np.flatnonzero(labels == cell)
        if len(slots) < 2 or len(indices) <= len(slots):
            continue
        low, high = np.percentile(depths[indices], [20, 80])
        if high < 1.05 * low:
            continue
        ordered = indices[np.argsort(depths[indices], kind="stable")]
        bins = np.array_split(ordered, min(3, len(slots)))
        balanced = [
            group[i]
            for i in range(max(map(len, bins)))
            for group in bins
            if i < len(group)
        ]
        proposal[slots] = balanced[: len(slots)]
    if np.array_equal(np.sort(original), np.sort(proposal)):
        return original

    camera_points = (xyz - center) @ rotation.T
    pixel, jac = cv2.projectPoints(
        camera_points, np.zeros(3), np.zeros(3), camera.intrinsic, camera.distortion
    )
    residual = pixel[:, 0] - uv
    for cell in np.unique(labels):
        indices = labels == cell
        residual[indices] -= np.median(residual[indices], axis=0)
    magnitude = np.linalg.norm(residual, axis=1) / scale
    weight = np.minimum(1, 2 / np.maximum(magnitude, 1e-12))
    J = jac.reshape(len(xyz), 2, -1)[:, :, :6].copy()
    J[:, :, :3] *= np.pi / 180
    J[:, :, 3:] *= 0.01 * span
    J *= np.sqrt(weight)[:, None, None] / scale

    def normal(sample):
        rows = J[sample].reshape(-1, 6)
        return rows.T @ rows

    A, B = normal(original), normal(proposal)
    ridge = np.diag(np.maximum(1e-12, 1e-6 * (np.diag(A) + np.diag(B)) / 2))
    return (
        proposal
        if np.linalg.slogdet(B + ridge)[1] > np.linalg.slogdet(A + ridge)[1]
        else original
    )
