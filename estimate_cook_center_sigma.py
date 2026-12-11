"""Spyder F5 (envtorch): predict reference-equivalent sigma for all final GS centres."""

import json
import os
from pathlib import Path

import cv2
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits

from evaluate_osu_cook_gs import ARMS, MODELS
from cook_paths import provenance_name, reference_directory
from run_cook_osu_benchmark import DATA, ROOT, ensure_reference, sha256

OUT = ROOT / "benchmark_results/cook_center_sigma_v1"
FIT = 0
FRESH = (7, 22)
KNOWN = (15, 29)
FIELDS = ("temporal_scene", "unit_pixel_scene", "rgb_scatter", "view_count",
          "geometry_missing", "rgb_missing", "low_confidence", "beta_variance")
GROUPS = {"combined": (0, 1, 2, 3, 4, 5), "photo_only": (1, 2, 3, 4, 5),
          "temporal_only": (0,), "confidence_forest": (6,), "beta_forest": (7,)}


def original_cameras():
    manifest = json.loads((DATA / "dataset_manifest.json").read_bytes())
    sfm = json.loads((DATA / "sfm.json").read_bytes())
    poses = {r["key"]: r["value"] for r in sfm["extrinsics"]}
    intrinsics = {r["key"]: r["value"]["ptr_wrapper"]["data"] for r in sfm["intrinsics"]}
    views = {r["value"]["ptr_wrapper"]["data"]["filename"]: r["value"]["ptr_wrapper"]["data"]
             for r in sfm["views"]}
    ids = manifest["train_camera_ids"]
    if ids != list(range(1, 21)):
        raise ValueError("Unexpected training cameras.")
    frames = {}
    for frame in manifest["frame_ids"]:
        cameras = []
        for cam in ids:
            name = f"cam{cam:02d}_frame_{frame:06d}.png"
            view = views[name]
            pose = poses[view["id_pose"]]
            intr = intrinsics[view["id_intrinsic"]]
            cameras.append((np.array(pose["rotation"]), np.array(pose["center"]),
                            intr["focal_length"], np.array(intr["principal_point"]), DATA / "images" / name))
        frames[frame] = cameras
    return frames, tuple(manifest["image_size"])


def centre_observations(xyz, cameras, image_size):
    width, height = image_size
    n = len(xyz)
    counts = np.zeros(n, dtype=np.int16)
    normal = np.zeros((n, 3, 3))
    colors = np.zeros((n, 3))
    squared = np.zeros(n)
    for R, C, f, pp, path in cameras:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (height, width):
            raise ValueError(f"Missing or incompatible image: {path}")
        # Row storage of world points: this is R @ (X - C) in column notation.
        pc = (xyz - C) @ R.T
        good = np.flatnonzero(pc[:, 2] > 1e-3)
        uv = pc[good, :2] / pc[good, 2:3] * f + pp
        inside = (uv[:, 0] >= 0) & (uv[:, 0] <= width-1) & (uv[:, 1] >= 0) & (uv[:, 1] <= height-1)
        ids = good[inside]
        uv = uv[inside]
        norm_xy = (uv - pp) / f
        scale = (f / pc[ids, 2])[:, None]
        ju = scale * (R[0] - norm_xy[:, :1] * R[2])
        jv = scale * (R[1] - norm_xy[:, 1:] * R[2])
        normal[ids] += ju[:, :, None] * ju[:, None, :] + jv[:, :, None] * jv[:, None, :]
        x, y = np.floor(uv).astype(int).T
        x1, y1 = np.minimum(x+1, width-1), np.minimum(y+1, height-1)
        wx, wy = (uv - np.column_stack([x, y])).T
        upper = (1-wx[:, None])*image[y, x] + wx[:, None]*image[y, x1]
        lower = (1-wx[:, None])*image[y1, x] + wx[:, None]*image[y1, x1]
        sample = ((1-wy[:, None])*upper + wy[:, None]*lower) / 255.0
        # Channel order does not affect the mean of the three channel variances.
        counts[ids] += 1
        colors[ids] += sample
        squared[ids] += np.sum(sample**2, axis=1)
    geom = np.full(n, np.nan)
    scatter = np.full(n, np.nan)
    valid = counts >= 2
    eigen = np.linalg.eigvalsh(normal)
    regular = valid & (eigen[:, 0] > 3*np.finfo(float).eps*eigen[:, 2])
    geom[regular] = np.sqrt(np.sum(1.0 / eigen[regular], axis=1))
    size = counts[valid].astype(float)
    variance = (squared[valid] / size - np.sum((colors[valid]/size[:, None])**2, axis=1)) / 3
    scatter[valid] = np.sqrt(np.maximum(variance, 0))
    return geom, scatter, counts


def fit_predictors(features, target):
    if np.any(~np.isfinite(target)) or np.any(target <= 0):
        raise ValueError("Expected finite positive OSU position scales.")
    medians = np.nanmedian(features, axis=0)
    if not np.isfinite(medians).all():
        raise ValueError("A training feature is entirely missing.")
    training = np.where(np.isnan(features), medians, features)
    predictors = {}
    for name, cols in GROUPS.items():
        forest = RandomForestRegressor(n_estimators=64, max_depth=6, min_samples_leaf=64,
                                       random_state=42, n_jobs=1, max_features=1.0)
        forest.fit(training[:, cols], target)
        predictors[name] = forest
    for name, i in (("confidence_iso", 6), ("beta_iso", 7)):
        predictors[name] = IsotonicRegression(out_of_bounds="clip").fit(training[:, i], target)
    return medians, predictors


def archive_frame(path, arrays):
    # Publish only complete archives; do not replace previous results.
    if path.exists():
        with np.load(path) as previous:
            if set(previous.files) != set(arrays):
                raise ValueError(f"Different fields: {path}")
            for k, v in arrays.items():
                np.testing.assert_array_equal(previous[k], v, err_msg=f"{path}: {k}")
        return
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.rename(tmp, path)


def main():
    cameras, image_size = original_cameras()
    frames = sorted(cameras)
    if frames != list(range(30)) or FIT != frames[0]:
        raise ValueError("Expected the original contiguous 30-frame sequence.")
    OUT.mkdir(parents=True, exist_ok=True)
    ensure_reference(FIT)
    protocol = ROOT / "COOK_CENTER_SIGMA_PROTOCOL.md"
    inputs = [Path(__file__).resolve(), protocol, DATA/"sfm.json", DATA/"dataset_manifest.json",
              reference_directory(FIT)/"gs_common_points.npz"]
    for arm in ARMS:
        inputs.extend([MODELS/arm/"dynamic_gaussians_final.npz", MODELS/arm/"photogrammetry_uncertainty_targets.npz"])
    for cam_list in cameras.values():
        inputs.extend(cam[-1] for cam in cam_list)
    hashes = {provenance_name(p): sha256(p) for p in inputs}
    receipt = OUT / "prediction_receipt.json"
    if receipt.exists():
        record = json.loads(receipt.read_bytes())
        if hashes != record["inputs"]:
            raise ValueError("Inputs changed; use a new output version.")
        for name, digest in record["outputs"].items():
            if sha256(OUT/name) != digest:
                raise ValueError(f"Prediction archive changed: {name}")
        print("Verified frozen predictions:", OUT, flush=True)
        return
    training = {}
    outputs = {}
    for arm in ARMS:
        folder = OUT/arm
        folder.mkdir(exist_ok=True)
        with np.load(MODELS/arm/"dynamic_gaussians_final.npz") as z:
            xyz = z["mu_ref"]
            epoch = z["frame_indices"].ravel()
            source = z["source_indices"].ravel()
            beta = z["opacity_variance"].ravel()
            low = -np.log(z["opacity_concentration"].ravel())
        with np.load(MODELS/arm/"photogrammetry_uncertainty_targets.npz") as z:
            np.testing.assert_array_equal(z["source_indices"].ravel(), source)
            temporal = z["temporal_residual"].ravel()
        if not all(np.isfinite(a).all() for a in (xyz, temporal, beta, low)) or np.any(temporal < 0):
            raise ValueError(f"Invalid native centre or score: {arm}")
        with np.load(reference_directory(FIT)/"gs_common_points.npz") as z:
            train_ids = z[arm+"_global_id"]
            target = z["reference_sigma"]
        if not np.all(epoch[train_ids] == FIT):
            raise ValueError("Training includes non-fit centres.")
        for frame in frames:
            ids = np.flatnonzero(epoch == frame)
            points = xyz[ids]
            geom, rgb, count = centre_observations(points, cameras[frame], image_size)
            X = np.column_stack([temporal[ids], geom, rgb, count, np.isnan(geom), np.isnan(rgb), low[ids], beta[ids]])
            if frame == FIT:
                rows = np.searchsorted(ids, train_ids)
                np.testing.assert_array_equal(ids[rows], train_ids)
                medians, predictors = fit_predictors(X[rows], target)
                training[arm] = dict(n=len(target), median_features=medians.tolist(), constant=float(target.mean()))
            data = np.where(np.isnan(X), medians, X)
            arrays = dict(global_id=ids, xyz=points, features=X, combined=predictors["combined"].predict(data[:, GROUPS["combined"]]))
            if not np.all(np.isfinite(arrays["combined"]) & (arrays["combined"] > 0)):
                raise ValueError("Invalid prediction.")
            if frame in (FIT, *FRESH, *KNOWN):
                for name, cols in GROUPS.items():
                    if name != "combined":
                        arrays[name] = predictors[name].predict(data[:, cols])
                for name, i in (("confidence_iso", 6), ("beta_iso", 7)):
                    arrays[name] = predictors[name].predict(data[:, i])
            path = folder / f"frame_{frame:02d}.npz"
            archive_frame(path, arrays)
            outputs[path.relative_to(OUT).as_posix()] = sha256(path)
            print(arm, frame, len(ids), "centres;", int(np.isnan(geom).sum()), "without geometry", flush=True)
    record = dict(fit=FIT, fresh=FRESH, previously_inspected=KNOWN, fields=FIELDS, inputs=hashes,
                  outputs=outputs, training=training, sklearn=sklearn.__version__,
                  numpy=np.__version__, opencv=cv2.__version__, units="original local scene units")
    with receipt.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
