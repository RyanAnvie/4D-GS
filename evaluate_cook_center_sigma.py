"""Spyder F5 in envtorch. Reuse the archived GS and OSU data; create missing reference frames."""

import csv
import io
import json
from pathlib import Path

import cv2
import laspy
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from estimate_cook_center_sigma import (ARMS, FIT, FRESH, KNOWN, MODELS, OUT, archive_frame,
                                        main as predict, original_cameras)
from evaluate_osu_cook_gs import VOXEL, rank_correlation
from cook_paths import reference_directory
from run_cook_osu_benchmark import ensure_reference, sha256

METHODS = ("constant", "confidence_iso", "beta_iso", "confidence_forest", "beta_forest",
           "temporal_only", "photo_only", "combined")


def save_table(path, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    data = buffer.getvalue().encode("utf-8")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to replace different result at {path}")
    else:
        with path.open("xb") as f:
            f.write(data)


def check_projection_samples(xyz, features, cameras, image_size):
    # Numerical projection derivatives and OpenCV sampling, independent of production implementation.
    sample = np.linspace(0, len(xyz)-1, 12, dtype=int)
    pts = xyz[sample].astype(float)
    normals = np.zeros((len(pts), 3, 3))
    observations = [[] for _ in pts]
    width, height = image_size
    step = 1e-5
    for R, C, f, pp, path in cameras:
        image = cv2.imread(str(path)).astype(np.float32) / 255.0
        for i, X in enumerate(pts):
            y = R @ (X-C)
            if y[2] <= 1e-3:
                continue
            u, v = pp + f*y[:2]/y[2]
            if not (0 <= u <= width-1 and 0 <= v <= height-1):
                continue
            rgb = cv2.getRectSubPix(image, (1, 1), (float(u), float(v)))[0, 0]
            observations[i].append(rgb)
            jac = np.empty((2, 3))
            for axis in range(3):
                delta = np.eye(3)[axis]*step
                plus, minus = R @ (X+delta-C), R @ (X-delta-C)
                jac[:, axis] = f*(plus[:2]/plus[2] - minus[:2]/minus[2])/(2*step)
            normals[i] += jac.T @ jac
    for i, row in enumerate(sample):
        count = len(observations[i])
        assert features[row, 3] == count
        if count < 2:
            assert np.isnan(features[row, 1:3]).all()
            continue
        geom = np.sqrt(np.trace(np.linalg.inv(normals[i])))
        rgb = np.sqrt(np.var(np.array(observations[i], dtype=float), axis=0).mean())
        np.testing.assert_allclose(geom, features[row, 1], rtol=2e-7)
        np.testing.assert_allclose(rgb, features[row, 2], atol=4e-6)


def write_las(path, xyz, sigma):
    if not path.exists():
        header = laspy.LasHeader(point_format=0, version="1.2")
        header.scales = np.full(3, 1e-6)
        header.offsets = xyz.mean(axis=0, dtype=float)
        cloud = laspy.LasData(header)
        cloud.x, cloud.y, cloud.z = xyz.T
        cloud.add_extra_dim(laspy.ExtraBytesParams(name="sigma_gs_scene", type=np.float64))
        cloud.sigma_gs_scene = sigma
        cloud.write(path)
    saved = laspy.read(path)
    np.testing.assert_allclose(saved.xyz, xyz, rtol=0, atol=5.01e-7)
    np.testing.assert_array_equal(saved.sigma_gs_scene, sigma)


def matched_arms(frame):
    out = reference_directory(frame)
    with np.load(out/"dense_reference.npz") as z:
        ref, sigma = z["xyz"], z["sigma"]
    ref_tree = cKDTree(ref)
    reference_ids = np.arange(len(ref))
    matches = {}
    for arm in ARMS:
        path = OUT/arm/f"frame_{frame:02d}.npz"
        with np.load(path) as z:
            xyz = z["xyz"]
        _, nearest = cKDTree(xyz).query(ref)
        distances, reverse = ref_tree.query(xyz)
        valid = (reverse[nearest] == reference_ids) & (distances[nearest] <= np.sqrt(3)*VOXEL)
        matches[arm] = (valid, nearest)
    shared = np.flatnonzero(matches[ARMS[0]][0] & matches[ARMS[1]][0])
    with np.load(out/"gs_common_points.npz") as z:
        np.testing.assert_array_equal(z["reference_id"], shared)
        np.testing.assert_array_equal(z["reference_sigma"], sigma[shared])
    rows = {arm: matches[arm][1][shared] for arm in ARMS}
    return shared, ref[shared], sigma[shared], rows, len(ref)


def paired_intervals(target, predictions, xyz):
    # One draw contains whole spatial blocks, preserving the pairing between methods.
    cell = np.floor(xyz).astype(np.int64)
    _, group = np.unique(cell, axis=0, return_inverse=True)
    n = np.bincount(group)
    sums = np.column_stack([np.bincount(group, weights=(predictions[k]-target)**2) for k in METHODS])
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(20):
        blocks = rng.integers(len(n), size=(100, len(n)))
        draws.append(np.sqrt(sums[blocks].sum(axis=1) / n[blocks].sum(axis=1)[:, None]))
    rmses = np.vstack(draws)
    full = np.sqrt(sums.sum(axis=0)/len(target))
    contrasts = []
    for j, name in enumerate(METHODS[:-1]):
        gain = 100*(1 - rmses[:, -1]/rmses[:, j])
        lower, upper = np.percentile(gain, [2.5, 97.5])
        contrasts.append(dict(comparator=name, blocks=len(n), gain_rmse_pct=100*(1-full[-1]/full[j]),
                              lower_block_pct=lower, upper_block_pct=upper))
    return contrasts


def main():
    predict()
    for frame in (*FRESH, *KNOWN):
        ensure_reference(frame)
    receipt = json.loads((OUT/"prediction_receipt.json").read_bytes())
    cameras, size = original_cameras()
    totals = []
    for arm in ARMS:
        with np.load(MODELS/arm/"dynamic_gaussians_final.npz") as z:
            epoch, xyz = z["frame_indices"].ravel(), z["mu_ref"]
        for frame in sorted(cameras):
            with np.load(OUT/arm/f"frame_{frame:02d}.npz") as z:
                ids = z["global_id"]
                np.testing.assert_array_equal(ids, np.flatnonzero(epoch == frame))
                np.testing.assert_array_equal(z["xyz"], xyz[ids])
                pred, X = z["combined"], z["features"]
                if not np.all(np.isfinite(pred) & (pred > 0)):
                    raise ValueError("Invalid all-centre prediction.")
                totals.append(dict(arm=arm, frame=frame, centres=len(ids), missing_geometry=int(np.isnan(X[:, 1]).sum()),
                                   missing_rgb=int(np.isnan(X[:, 2]).sum()), median_sigma=float(np.median(pred))))
                if frame in FRESH:
                    check_projection_samples(xyz[ids], X, cameras[frame], size)
                    write_las(OUT/arm/f"frame_{frame:02d}.las", xyz[ids], pred)
    metrics, intervals = [], []
    refs = {}
    for frame in (FIT, *FRESH, *KNOWN):
        shared, xyz, target, rows, nref = matched_arms(frame)
        ref_dir = reference_directory(frame)
        for file in ("dense_reference.npz", "gs_common_points.npz", "covariance_verification.json"):
            refs[str(ref_dir.name+"/"+file)] = sha256(ref_dir/file)
        role = "fit" if frame == FIT else ("new_holdout" if frame in FRESH else "previously_inspected")
        for arm in ARMS:
            ix = rows[arm]
            with np.load(OUT/arm/f"frame_{frame:02d}.npz") as z:
                ids = z["global_id"][ix]
                X = z["features"][ix]
                pred = {"constant": np.full(len(target), receipt["training"][arm]["constant"])}
                for k in METHODS[1:]:
                    pred[k] = z[k][ix]
            with np.load(ref_dir/"gs_common_points.npz") as z:
                np.testing.assert_array_equal(z[arm+"_global_id"], ids)
                np.testing.assert_array_equal(z[arm+"_negative_log_concentration"], X[:, 6])
                np.testing.assert_array_equal(z[arm+"_opacity_variance"], X[:, 7])
            archive_frame(OUT/arm/f"paired_{frame:02d}.npz",
                          dict(global_id=ids, reference_id=shared, reference_xyz=xyz, reference_sigma=target,
                               raw_low_confidence=X[:, 6], raw_beta=X[:, 7], **pred))
            for k in METHODS:
                error = pred[k]-target
                raw = X[:, 6] if k == "confidence_iso" else X[:, 7] if k == "beta_iso" else pred[k]
                metrics.append(dict(arm=arm, frame=frame, role=role, method=k, n=len(target), reference_points=nref,
                                    rmse=np.sqrt(np.mean(error**2)), mae=np.mean(abs(error)), bias=np.mean(error),
                                    rho_prediction=rank_correlation(pred[k], target), rho_score=rank_correlation(raw, target)))
            if role != "fit":
                for row in paired_intervals(target, pred, xyz):
                    intervals.append(dict(arm=arm, frame=frame, role=role, **row))
    save_table(OUT/"centre_inventory.csv", totals)
    save_table(OUT/"paired_metrics.csv", metrics)
    save_table(OUT/"paired_rmse_gain.csv", intervals)
    refs["evaluation_script"] = sha256(Path(__file__).resolve())
    refs["prediction_receipt"] = sha256(OUT/"prediction_receipt.json")
    save_table(OUT/"evaluation_hashes.csv", [dict(file=k, sha256=v) for k, v in refs.items()])
    print("Verified", sum(r["centres"] for r in totals), "centre predictions. Same-point metrics:", OUT/"paired_metrics.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
