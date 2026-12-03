from pathlib import Path
import json, subprocess, os, time
from concurrent.futures import ThreadPoolExecutor
import sys
from track_partition import fitting_track_root

root = Path(sys.argv[1])
base_command = json.loads((root / "PNP_COMMAND.json").read_text())
base_command[base_command.index("--per-frame-track-root") + 1] = str(fitting_track_root(root))
env = dict(
    os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
)
config = json.loads((root / "config.json").read_text())
frame_count = config["frames"]
worker_count = min(8, frame_count, len(os.sched_getaffinity(0)))
expected = frame_count * len(config["dynamic_views"])
started = time.perf_counter()


def run_shard(frames, label, anchors=None):
    folder = root / "pnp" / label
    command = base_command.copy()
    command[command.index("--frames") + 1] = " ".join(map(str, frames))
    command[command.index("--output-root") + 1] = str(folder)
    if anchors is not None:
        command.extend(["--coverage-anchors", str(anchors)])
    with (root / f"pnp_{label.removeprefix('shard_')}.log").open("w") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.loads((folder / "predictions_pre_gt.json").read_text())


def solve_frames(pool, frames, suffix="", anchors=None):
    groups = [frames[i::worker_count] for i in range(worker_count)]
    futures = [pool.submit(run_shard, group, f"shard_{i}{suffix}", anchors)
               for i, group in enumerate(groups) if group]
    return [future.result() for future in futures]


with ThreadPoolExecutor(max_workers=worker_count) as pool:
    frames = list(range(frame_count))
    if config.get("pnp_selection") == "coverage":
        anchors = sorted(json.loads((root / "anchor_tracks/PROTOCOL.json").read_text())["anchors"])
        parts = solve_frames(pool, anchors, "_anchors")
        paths = {}
        for part in parts:
            for row in part["rows"]:
                if row["solver"]["success"]:
                    frame = row["frame"]
                    folder = Path(part["pose_root"]) / f"f{frame:06d}/cameras_pred"
                    paths.setdefault(row["view"], {})[frame] = str(folder)
        index = root / "pnp/coverage_anchors.json"
        index.write_text(json.dumps({"resolution": config["resolution"], "poses": paths}))
        parts.extend(solve_frames(pool, sorted(set(frames) - set(anchors)), anchors=index))
    else:
        parts = solve_frames(pool, frames)
rows = sorted(
    [row for p in parts for row in p["rows"]], key=lambda x: (x["frame"], x["view"])
)
(root / "PNP_SUMMARY.json").write_text(
    json.dumps(
        {
            "rows": rows,
            "success": sum(bool(x["solver"]["success"]) for x in rows),
            "expected": expected,
            "pnp_wall_seconds": time.perf_counter() - started,
        },
        indent=2,
    )
)
print("Registered", sum(bool(x["solver"]["success"]) for x in rows), "of", expected)
