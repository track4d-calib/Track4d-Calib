import json
import sys
from pathlib import Path
from shutil import copyfile
from typing import NamedTuple

import cv2
import numpy as np
from scipy.spatial.distance import pdist

from .correspondences import triangulated_tracks
from .track_path import refine_track_paths


class Camera(NamedTuple):
    rotation: np.ndarray
    translation: np.ndarray
    intrinsic: np.ndarray
    distortion: np.ndarray

    @property
    def center(self):
        return (-self.rotation.T @ self.translation).ravel()

    def project(self, points, rotation, translation):
        return cv2.projectPoints(points, cv2.Rodrigues(rotation)[0], translation,
                                 self.intrinsic, self.distortion)[0][:, 0]


def read_cameras(folder, views):
    extrinsic = cv2.FileStorage(str(folder / "extri.yml"), cv2.FILE_STORAGE_READ)
    intrinsic = cv2.FileStorage(str(folder / "intri.yml"), cv2.FILE_STORAGE_READ)
    try:
        return {v: Camera(extrinsic.getNode("Rot_" + v).mat(), extrinsic.getNode("T_" + v).mat(),
                          intrinsic.getNode("K_" + v).mat(), intrinsic.getNode("D_" + v).mat())
                for v in views}
    finally:
        extrinsic.release()
        intrinsic.release()


def write_frame(source, output, original, updates):
    output.mkdir(parents=True)
    copyfile(source / "intri.yml", output / "intri.yml")
    if not updates:
        copyfile(source / "extri.yml", output / "extri.yml")
        return
    storage = cv2.FileStorage(str(output / "extri.yml"), cv2.FILE_STORAGE_WRITE)
    try:
        for view, cam in original.items():
            rotation, translation = updates.get(view, (cam.rotation, cam.translation))
            storage.write("Rot_" + view, rotation)
            storage.write("T_" + view, translation)
    finally:
        storage.release()


def refine(root, source, destination):
    config = json.loads((root / "config.json").read_text())
    static, dynamic = config["static_views"], config["dynamic_views"]
    anchors = json.loads((root / "anchor_tracks/PROTOCOL.json").read_text())["anchors"]
    folders = [Path(f"f{f:06d}/cameras_pred") for f in range(config["frames"])]
    cameras = [read_cameras(source / folder, static + dynamic) for folder in folders]
    rotations = np.array([[row[v].rotation for v in dynamic] for row in cameras])
    centers = np.array([[row[v].center for v in dynamic] for row in cameras])
    rig = list(read_cameras(root / "runtime_scene/cameras/static", static).values())
    span = float(np.median(pdist([cam.center for cam in rig]))) if len(rig) > 1 else 0.0
    radius = config["center_radius"]
    origins = json.loads((root / "motion_centers.json").read_text()) if radius is not None else None
    if np.isfinite(span) and span > 1e-12:
        tracks = triangulated_tracks(root, dynamic, static, rig, len(folders))
        for _ in range(config["refinement_passes"]):
            fitted_rotations, fitted_centers = refine_track_paths(
                root, tracks, config["resolution"], dynamic, cameras, anchors,
                rotations, centers, span, center_radius=radius, center_origins=origins,
                use_crops=config.get("dynamic_overlap_crop", True),
            )
            if np.array_equal(rotations, fitted_rotations) and np.array_equal(centers, fitted_centers):
                break
            rotations, centers = fitted_rotations, fitted_centers

    destination.mkdir(parents=True, exist_ok=False)
    for f, (folder, row) in enumerate(zip(folders, cameras)):
        updates = {}
        for j, view in enumerate(dynamic):
            rotation, center = rotations[f, j], centers[f, j]
            if not (np.array_equal(rotation, row[view].rotation) and np.array_equal(center, row[view].center)):
                updates[view] = rotation, -rotation @ center[:, None]
        write_frame(source / folder, destination / folder, row, updates)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    refine(*(Path(arg) for arg in sys.argv[1:]))
