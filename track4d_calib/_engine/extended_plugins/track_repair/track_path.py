import numpy as np
from scipy.spatial.transform import Rotation
from .correspondences import cells, geometry, select_anchor_points, stratify
from .path_fit import PathFit
from .temporal_velocity import refine_velocity, residuals, reversal_flags


def refine_track_paths(
    cal,
    tracks,
    resolution,
    views,
    cameras,
    anchors,
    rotations,
    centers,
    span,
    *,
    center_radius=None,
    center_origins=None,
    use_crops=True,
):
    obs = geometry(tracks, resolution, views, rotations, centers)
    if not use_crops:
        return refine_velocity(rotations, centers, cameras, views, anchors, obs, resolution, span)
    owner = np.argmin(
        abs(np.arange(len(rotations))[:, None] - np.array(anchors)), axis=1
    )
    width, height = resolution
    scale = max(width, height) / 512
    crop = {}
    for t, f in enumerate(anchors):
        for j, v in enumerate(views):
            file = cal / f"crop_matches/f{f:06d}_v{v}.npz"
            with np.load(file) as b:
                for k in range(3):
                    X, uv = b["xyz_" + str(k)], b["uv_" + str(k)]
                    good = (X - centers[f, j]) @ rotations[f, j, 2] > 1e-8
                    X, uv = X[good], uv[good]
                    if k == 0:
                        ii = stratify(uv, np.zeros(len(uv)), width, height, 48)
                        X, uv = X[ii], uv[ii]
                    weight = sum(
                        len(obs[j, u, 0][0]) for u in np.flatnonzero(owner == t)
                    ) / max(1, len(X))
                    crop[j, f, k] = (X, uv, weight)

    def eval_fold(cc, rs, cs, bank):
        rows = []
        for f, (X, uv) in bank.items():
            cell = cells(uv, width, height)
            labels = np.unique(cell)
            if len(X) < 8 or len(labels) < 4:
                continue
            e = (
                np.linalg.norm(cc[f].project(X, rs[f], -rs[f] @ cs[f]) - uv, axis=1)
                / scale
            )
            e[(X - cs[f]) @ rs[f, 2] <= 0] = np.inf
            rows.append(np.mean([np.minimum(e[cell == v], 4).mean() for v in labels]))
        return rows

    def proposal(a, rr, ct, r, c):
        proposed_center = ct if center_radius == 0 else ct + a * (c - ct)
        return Rotation.from_rotvec(
            a * Rotation.from_matrix(r @ rr.swapaxes(-1, -2)).as_rotvec()
        ).as_matrix() @ rr, proposed_center

    def motion_events(r, c):
        return [
            reversal_flags(steps[:, 0], mids[:, 0], kind)
            for kind, (steps, mids) in residuals(r[:, None], c[:, None], span).items()
        ]

    def alternate_anchors(j, view, current):
        alternate = {}
        changed = False
        for frame in anchors:
            camera = cameras[frame][view]
            rotation, center = rotations[frame, j], centers[frame, j]
            with np.load(cal / f"crop_matches/f{frame:06d}_v{view}.npz") as matches:
                xyz, uv = matches["xyz_0"], matches["uv_0"]
            visible = (xyz - center) @ rotation[2] > 1e-8
            xyz, uv = xyz[visible], uv[visible]
            original = stratify(uv, np.zeros(len(uv)), width, height, 48)
            selected = select_anchor_points(
                original, xyz, uv, cells(uv, width, height), camera,
                rotation, center, span, scale,
            )
            changed |= not np.array_equal(original, selected)
            alternate[frame] = (xyz[selected], uv[selected], current[frame][2])
        return alternate if changed else None

    def verified_fit(j, cc, rr, ct, r, c, *, require_joint_improvement=False):
        banks = {}
        for role in (1, 2):
            banks[role] = [
                {f: (obs[j, f, role][0], obs[j, f, role][1]) for f in range(len(rr))},
                {f: crop[j, f, role][:2] for f in anchors},
            ]
        before = {
            role: [eval_fold(cc, rr, ct, bank) for bank in banks[role]]
            for role in (1, 2)
        }

        def path_health(rotations, centers):
            components = residuals(rotations[:, None], centers[:, None], span)
            flags = [
                reversal_flags(steps[:, 0], mids[:, 0], kind)
                for kind, (steps, mids) in components.items()
            ]
            isolated = np.stack([entry[0] for entry in flags])
            counts = np.array([entry[1] for entry in flags])
            p95 = np.array(
                [
                    np.percentile(np.linalg.norm(mids, axis=-1), 95)
                    for steps, mids in components.values()
                ]
            )
            return isolated, counts, p95

        old_spikes, old_bursts, oldmotion = path_health(rr, ct)

        def score(a, role):
            nr, nc = proposal(a, rr, ct, r, c)
            maxangle = np.rad2deg(
                Rotation.from_matrix(nr @ rr.swapaxes(-1, -2)).magnitude()
            ).max()
            bound = (
                maxangle <= 3 and np.max(np.linalg.norm(nc - ct, axis=1)) <= 0.03 * span
            )
            if center_radius is not None:
                bound = bound and np.all(np.linalg.norm(nc - center_origins[views[j]], axis=1) <= center_radius + 1e-6)
            spikes, bursts, current_motion = path_health(nr, nc)
            smooth = (
                np.all(current_motion <= oldmotion * 1.15 + 0.025)
                and not np.any(spikes & ~old_spikes)
                and np.all(bursts <= old_bursts)
            )
            delta = []
            tails = []
            for i, bank in enumerate(banks[role]):
                old = before[role][i]
                if len(old) < (15, 2)[i]:
                    return None
                new = eval_fold(cc, nr, nc, bank)
                delta.append(float(np.mean(new) - np.mean(old)))
                tails.append(float(np.percentile(new, 90) - np.percentile(old, 90)))
            if bound and smooth and max(delta) <= 0.05 and max(tails) <= 0.15 and sum(delta) <= -0.04:
                return delta
            return None

        candidates = []
        for fraction in (0.25, 0.5, 1.0):
            confirm = score(fraction, 1)
            if confirm is not None:
                candidates.append((sum(confirm), fraction, confirm))
        if not candidates:
            return None
        _, fraction, confirm = min(candidates)
        final = score(fraction, 2)
        if final is None or (require_joint_improvement and max(max(confirm), max(final)) > 0):
            return None
        return proposal(fraction, rr, ct, r, c)

    out, outc = rotations.copy(), centers.copy()
    for j, v in enumerate(views):
        cc = [c[v] for c in cameras]
        model = PathFit(
            rotations[:, j],
            centers[:, j],
            cc,
            [obs[j, f, 0] for f in range(len(rotations))],
            span,
            scale,
            0.002,
        )
        model.rgb = {f: crop[j, f, 0] for f in anchors}
        initial = rotations[:, j], centers[:, j]
        fitted = verified_fit(j, cc, *initial, *model.solve())
        if fitted is not None:
            out[:, j], outc[:, j] = fitted
            continue
        before = motion_events(*initial)
        if not any(np.any(spikes) or bursts for spikes, bursts in before):
            continue
        alternate = alternate_anchors(j, v, model.rgb)
        if alternate is None:
            continue
        model.rgb = alternate
        fitted = verified_fit(j, cc, *initial, *model.solve(), require_joint_improvement=True)
        if fitted is not None:
            after = motion_events(*fitted)
            if any(np.any(old_spikes & ~spikes) or bursts < old_bursts
                   for (old_spikes, old_bursts), (spikes, bursts) in zip(before, after)):
                out[:, j], outc[:, j] = fitted
    return refine_velocity(out, outc, cameras, views, anchors, obs, resolution, span)
