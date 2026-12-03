import cv2
import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation

rad = np.pi / 180


def basis(length, spacing):
    intervals = int(np.ceil((length - 1) / spacing))
    knots = np.r_[
        [0.0] * 4, np.linspace(0, length - 1, intervals + 1)[1:-1], [length - 1.0] * 4
    ]
    spline = BSpline(knots, np.eye(len(knots) - 4), 3)
    matrix = spline(np.arange(length))
    constraint = spline.derivative(2)([0, length - 1])
    interior = np.eye(matrix.shape[1])[:, 1:-1]
    interior[[0, -1]] = -np.linalg.solve(constraint[:, [0, -1]], constraint[:, 1:-1])
    assert np.max(np.abs(constraint @ interior)) < 1e-9
    return matrix @ interior


def robust(e):
    norm = np.linalg.norm(e, axis=-1)
    weight = np.minimum(1.0, 2 / np.maximum(norm, 1e-12))
    loss = np.where(norm < 2, 0.5 * norm**2, 2 * (norm - 1)).sum()
    return loss, weight


class PathFit:
    def __init__(self, R, C, intrinsics, observations, span, scale, near_static_drift_pct):
        n = len(R)
        self.anchor = R[n // 2]
        self.C = C
        self.poses = Rotation.from_matrix(R @ self.anchor.T).as_rotvec() / rad
        self.origin = np.median(C, axis=0)
        self.length = 0.01 * span
        self.center = (C - self.origin) / self.length
        self.stationary = np.max(np.linalg.norm(self.center, axis=1)) <= 0.02
        A = basis(n, 4)
        B = np.ones((n, 1)) if self.stationary else basis(n, 7)
        self.drift_radius = near_static_drift_pct if self.stationary else 0.0
        if self.drift_radius:
            t = np.linspace(-1.0, 1.0, n)
            B = np.column_stack((B, t * (t - 1) / 2, t * (t + 1) / 2))
        self.center_prior = np.zeros_like(C) if self.stationary else self.center
        self.D = np.zeros((n, 6, 3 * (A.shape[1] + B.shape[1])))
        for t in range(n):
            self.D[t, :3, : 3 * A.shape[1]] = np.kron(A[t], np.eye(3))
            self.D[t, 3:, 3 * A.shape[1] :] = np.kron(B[t], np.eye(3))
        self.start = np.r_[
            np.linalg.lstsq(A, self.poses, rcond=None)[0].ravel(),
            np.linalg.lstsq(B, self.center_prior, rcond=None)[0].ravel(),
        ]
        self.prior = np.c_[self.poses, self.center_prior]
        self.cams = intrinsics
        self.obs = observations
        self.scale = scale

    def decode(self, x):
        z = self.D @ x
        rotations = Rotation.from_rotvec(z[:, :3] * rad).as_matrix() @ self.anchor
        centers = (self.C if self.stationary else self.origin) + z[:, 3:] * self.length
        return z, rotations, centers

    def prior_cost(self, x, jac):
        z, rs, cs = self.decode(x)
        res = (z - self.prior) / 0.5
        H = np.zeros((len(z), 6, 6))
        g = np.zeros((len(z), 6))
        loss = 0.0
        for i in (0, 3):
            e = res[:, i : i + 3]
            f, w = robust(e)
            loss += f
            if jac:
                H[:, i : i + 3, i : i + 3] = np.eye(3) * w[:, None, None] * 4
                g[:, i : i + 3] = e * w[:, None] * 2
        if jac:
            h = np.einsum("tki,tkl,tlj->ij", self.D, H, self.D, optimize=True)
            v = np.einsum("tki,tk->i", self.D, g)
            return loss, h, v
        return loss, H, g

    def projection(self, f, xyz, uv, z, rot, center, jac):
        cam = self.cams[f]
        points = xyz - center[f]
        if np.any(points @ rot[f, 2] <= 1e-8):
            return None, None
        pix, J = cv2.projectPoints(
            points @ self.anchor.T,
            z[f, :3] * rad,
            np.zeros(3),
            cam.intrinsic,
            cam.distortion,
        )
        if not jac:
            return (pix[:, 0] - uv) / self.scale, None
        J = J.reshape(-1, 2, J.shape[1])
        G = np.concatenate(
            [J[:, :, :3] * rad, -self.length * (J[:, :, 3:6] @ rot[f])], axis=-1
        )
        return (pix[:, 0] - uv) / self.scale, (G @ self.D[f]) / self.scale

    def cost(self, x, jac):
        loss, H, g = self.prior_cost(x, jac)
        z, rot, center = self.decode(x)
        if self.drift_radius:
            precision = 1 / self.drift_radius**2
            drift = x[-6:]
            loss += 0.5 * precision * np.dot(drift, drift)
            if jac:
                H[-6:, -6:] += precision * np.eye(6)
                g[-6:] += precision * drift

        def add(error, J, weight):
            nonlocal loss, H, g
            if error is None:
                loss = np.inf
                return
            val, w = robust(error)
            loss += weight * val
            if jac:
                jt = (J * (weight * w)[:, None, None]).reshape(-1, len(x)).T
                H += jt @ J.reshape(-1, len(x))
                g += jt @ error.ravel()

        for f, (xyz, uv, aux) in enumerate(self.obs):
            if len(xyz):
                e, J = self.projection(f, xyz, uv, z, rot, center, jac)
                if e is None:
                    return np.inf, H, g
                origins, landmarks, pixels = aux
                for a in np.unique(origins[origins >= 0]):
                    idx = np.flatnonzero(origins == a)
                    e0, J0 = self.projection(
                        a, landmarks[idx], pixels[idx], z, rot, center, jac
                    )
                    if e0 is None:
                        return np.inf, H, g
                    e[idx] -= e0
                    if jac:
                        J[idx] -= J0
                add(e, J, 1.0)
            if f in self.rgb:
                X, pt, weight = self.rgb[f]
                if len(X):
                    add(*self.projection(f, X, pt, z, rot, center, jac), weight)
        return loss, H, g

    def solve(self):
        x = self.start.copy()
        for _ in range(6):
            cost, H, g = self.cost(x, True)
            if not np.isfinite(cost):
                break
            step = np.linalg.solve(H + np.diag(1e-5 * np.maximum(np.diag(H), 1.0)), -g)
            for factor in (1.0, 0.5, 0.25, 0.125, 0.0625):
                y = x + factor * step
                if self.drift_radius:
                    ends = y[-6:].reshape(2, 3)
                    ends /= np.maximum(1.0, np.linalg.norm(ends, axis=1, keepdims=True) / self.drift_radius)
                value = self.cost(y, False)[0]
                if value < cost:
                    x = y
                    break
            else:
                break
            if np.max(np.abs(factor * step)) < 1e-5:
                break
        _, rotations, centers = self.decode(x)
        return rotations, centers
