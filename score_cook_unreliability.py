"""Spyder F5 (envtorch): score all GS centres and audit the score against matched OSU points."""

import json
from pathlib import Path

import laspy
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from estimate_cook_center_sigma import ARMS, FIELDS, FIT, MODELS, OUT, ROOT, main as verify_predictions
from evaluate_cook_center_sigma import matched_arms, save_table
from cook_paths import reference_directory
from run_cook_osu_benchmark import ensure_reference, sha256

RESULTS = ROOT / "benchmark_results/cook_unreliability_v1"
CAL = (15, 29)
PREVIOUS = (7, 22)
NEW = (10, 20)
CUTS = np.array([50., 80., 90.])
LABELS = ("0-<50", "50-<80", "80-<90", "90-100")


def risk_percentile(sigma, sorted_baseline):
    if not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("Expected finite positive position scales.")
    left = np.searchsorted(sorted_baseline, sigma, side="left")
    right = np.searchsorted(sorted_baseline, sigma, side="right")
    return (left + right) * (50.0 / len(sorted_baseline))


def paired_data(arm, frame, rows, shared, target, cutoff, base):
    with np.load(OUT/arm/f"frame_{frame:02d}.npz") as z:
        ids = z["global_id"][rows]
        sigma = z["combined"][rows]
        features = z["features"][rows]
    with np.load(reference_directory(frame)/"gs_common_points.npz") as z:
        np.testing.assert_array_equal(shared, z["reference_id"])
        np.testing.assert_array_equal(ids, z[arm+"_global_id"])
        np.testing.assert_array_equal(target, z["reference_sigma"])
        np.testing.assert_array_equal(features[:, 6], z[arm+"_negative_log_concentration"])
        np.testing.assert_array_equal(features[:, 7], z[arm+"_opacity_variance"])
    risk = risk_percentile(sigma, base)
    return dict(risk=risk, band=np.searchsorted(CUTS, risk, side="right"),
                high=target >= cutoff, target=target, gs_id=ids, ref_id=shared,
                confidence_risk=features[:, 6], beta=features[:, 7])


def write_risk_cloud(path, xyz, rgb, fields):
    if not path.exists():
        header = laspy.LasHeader(point_format=2, version="1.2")
        header.scales = np.full(3, 1e-6)
        header.offsets = xyz.mean(axis=0, dtype=float)
        for k, a in fields.items():
            header.add_extra_dim(laspy.ExtraBytesParams(name=k, type=a.dtype))
        cloud = laspy.LasData(header)
        cloud.x, cloud.y, cloud.z = xyz.T
        cloud.red, cloud.green, cloud.blue = rgb.T
        for k, a in fields.items():
            cloud[k] = a
        temp = path.with_suffix(".partial.las")
        cloud.write(temp)
        temp.rename(path)
    saved = laspy.read(path)
    np.testing.assert_allclose(saved.xyz, xyz, rtol=0, atol=5.01e-7)
    np.testing.assert_array_equal(np.column_stack([saved.red, saved.green, saved.blue]), rgb)
    for k, a in fields.items():
        np.testing.assert_array_equal(saved[k], a)


def validate_group(arm, group, d, probability, null_rate, metrics, bands):
    y = d["high"]
    flagged = d["risk"] >= 90
    tp = int(np.sum(flagged & y))
    fp = int(np.sum(flagged & ~y))
    fn = int(np.sum(~flagged & y))
    tn = int(np.sum(~flagged & ~y))
    if min(tp+fp, tp+fn, fp+tn) == 0:
        raise ValueError(f"Degenerate validation group: {arm}, {group}")
    precision = tp/(tp+fp)
    metrics.append(dict(arm=arm, group=group, matched=len(y), tp=tp, fp=fp, fn=fn, tn=tn,
                        prevalence=np.mean(y), precision=precision, recall=tp/(tp+fn), lift=precision/np.mean(y),
                        auroc=roc_auc_score(y, d["risk"]), avg_precision=average_precision_score(y, d["risk"]),
                        confidence_auroc=roc_auc_score(y, d["confidence_risk"]), beta_auroc=roc_auc_score(y, d["beta"]),
                        brier_band=np.mean((probability[d["band"]]-y)**2), brier_constant=np.mean((null_rate-y)**2)))
    for i, label in enumerate(LABELS):
        select = d["band"] == i
        n = int(select.sum())
        events = int(y[select].sum())
        bands.append(dict(arm=arm, group=group, band=label, n=n, reference_high=events,
                          observed_pct=100*events/n if n else None, calibration_pct=100*probability[i],
                          median_reference_sigma=float(np.median(d["target"][select])) if n else None))


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    verify_predictions()
    if tuple(FIELDS[-2:]) != ("low_confidence", "beta_variance"):
        raise ValueError("Unexpected GS feature layout.")
    arrays = []
    for arm in ARMS:
        with np.load(OUT/arm/f"frame_{FIT:02d}.npz") as z:
            arrays.append(z["combined"])
    base = np.sort(np.concatenate(arrays))
    if len(base) != 200000:
        raise ValueError("Unexpected baseline population.")
    ref_paths = {}
    for f in (FIT, *CAL, *PREVIOUS, *NEW):
        ensure_reference(f)
        folder = reference_directory(f)
        status = json.loads((folder/"covariance_verification.json").read_bytes())
        if status["checked_covariances"] != 100 or not status["all_full_covariances_positive"]:
            raise ValueError(f"Reference verification incomplete: {f}")
        for name in ("dense_reference.npz", "gs_common_points.npz", "covariance_verification.json"):
            ref_paths[str(f)+"/"+name] = sha256(folder/name)
    with np.load(reference_directory(FIT)/"gs_common_points.npz") as z:
        ids, y0 = z["reference_id"], z["reference_sigma"]
        if np.unique(ids).size != len(ids):
            raise ValueError("Duplicate reference training IDs.")
        cutoff = float(np.quantile(y0, .9))
    paired = {}
    reference_counts = {}
    for f in (*CAL, *PREVIOUS, *NEW):
        shared, _, target, rows, reference_counts[f] = matched_arms(f)
        for arm in ARMS:
            paired[arm, f] = paired_data(arm, f, rows[arm], shared, target, cutoff, base)
    inventory, metrics, bands, provenance = [], [], [], []
    for arm in ARMS:
        y = np.concatenate([paired[arm, f]["high"] for f in CAL])
        g = np.concatenate([paired[arm, f]["band"] for f in CAL])
        counts = np.bincount(g, minlength=len(LABELS))
        if np.any(counts == 0):
            raise ValueError(f"No calibration support in a band: {arm}")
        probability = np.bincount(g, weights=y, minlength=len(LABELS)) / counts
        roles = [("calibration", CAL), ("prior_test", PREVIOUS), ("prospective_test", NEW)]
        for role, frames in roles:
            for f in frames:
                d = paired[arm, f]
                validate_group(arm, f"{role}_{f}", d, probability, y.mean(), metrics, bands)
            pooled = {}
            for key in paired[arm, frames[0]]:
                pooled[key] = np.concatenate([paired[arm, f][key] for f in frames])
            validate_group(arm, role+"_pooled", pooled, probability, y.mean(), metrics, bands)
        folder = RESULTS/arm
        folder.mkdir(exist_ok=True)
        with np.load(MODELS/arm/"dynamic_gaussians_final.npz") as z:
            colors, centres, epoch = z["colors"], z["mu_ref"], z["frame_indices"].ravel()
        if np.any(~np.isfinite(colors)) or np.min(colors) < 0 or np.max(colors) > 1:
            raise ValueError("Invalid original RGB.")
        arm_scores, arm_sigmas, arm_missing = [], [], []
        for f in range(30):
            with np.load(OUT/arm/f"frame_{f:02d}.npz") as z:
                ids, xyz, sigma, X = z["global_id"], z["xyz"], z["combined"], z["features"]
            np.testing.assert_array_equal(ids, np.flatnonzero(epoch == f))
            np.testing.assert_array_equal(xyz, centres[ids])
            score = risk_percentile(sigma, base)
            # Independent definition by direct counting, including ties and the endpoints.
            for i in (0, len(score)//2, len(score)-1):
                mid = np.count_nonzero(base < sigma[i]) + .5*np.count_nonzero(base == sigma[i])
                np.testing.assert_allclose(score[i], 100*mid/len(base), rtol=0, atol=2e-14)
            band = np.searchsorted(CUTS, score, side="right")
            fields = dict(gs_row_id=ids.astype(np.uint32), sigma_gs_scene=sigma, risk_0_100=score,
                          group_rate_pct=100*probability[band], high_risk=(score >= 90).astype(np.uint8),
                          geom_missing=X[:, 4].astype(np.uint8), rgb_missing=X[:, 5].astype(np.uint8))
            path = folder/f"frame_{f:02d}.las"
            rgb = np.rint(colors[ids].astype(float)*65535).astype(np.uint16)
            write_risk_cloud(path, xyz, rgb, fields)
            provenance.append(dict(file=path.relative_to(RESULTS).as_posix(), sha256=sha256(path)))
            if (arm, f) in paired:
                d = paired[arm, f]
                p = np.searchsorted(ids, d["gs_id"])
                np.testing.assert_array_equal(ids[p], d["gs_id"])
                np.testing.assert_array_equal(score[p], d["risk"])
            missing = (fields["geom_missing"] | fields["rgb_missing"]).astype(bool)
            arm_scores.append(score)
            arm_sigmas.append(sigma)
            arm_missing.append(missing)
            for group in ([str(f), "all_30"] if f == 29 else [str(f)]):
                if group == "all_30":
                    score = np.concatenate(arm_scores)
                    sigma = np.concatenate(arm_sigmas)
                    missing = np.concatenate(arm_missing)
                    band = np.searchsorted(CUTS, score, side="right")
                row = dict(arm=arm, frame=group, centres=len(score), missing_observations=int(np.count_nonzero(missing)),
                           risk_median=np.median(score), sigma_median=np.median(sigma), sigma_p90=np.quantile(sigma, .9),
                           flagged=int(np.count_nonzero(score >= 90)), flagged_pct=100*np.mean(score >= 90))
                for i, label in enumerate(LABELS):
                    row[label] = int(np.count_nonzero(band == i))
                inventory.append(row)
        print("Verified 30 risk clouds:", arm, flush=True)
    save_table(RESULTS/"inventory.csv", inventory)
    save_table(RESULTS/"reference_metrics.csv", metrics)
    save_table(RESULTS/"band_rates.csv", bands)
    save_table(RESULTS/"cloud_hashes.csv", provenance)
    settings = dict(ruler_centres=len(base), fit_common_points=len(y0),
                    ruler_sigma_quantiles=np.quantile(base, [.5, .8, .9]).tolist(), high_reference_cutoff=cutoff,
                    calibration_frames=CAL, previous_frames=PREVIOUS, prospective_frames=NEW, reference_counts=reference_counts,
                    references=ref_paths, prediction_receipt=sha256(OUT/"prediction_receipt.json"),
                    script=sha256(Path(__file__).resolve()), protocol=sha256(ROOT/"COOK_RISK_PROTOCOL.md"))
    save_table(RESULTS/"settings.csv", [dict(key=k, value=json.dumps(v, sort_keys=True)) for k, v in settings.items()])
    print("Completed:", RESULTS/"reference_metrics.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
