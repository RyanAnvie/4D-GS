"""Verify reported new-frame counts directly from the exported LAS and the OSU archives."""

import csv
import laspy
import numpy as np
from scipy.stats import percentileofscore

from evaluate_cook_center_sigma import save_table
from cook_paths import reference_directory
from score_cook_unreliability import ARMS, NEW, OUT, RESULTS


def main():
    examples = []
    with (RESULTS/"reference_metrics.csv").open(newline="") as stream:
        table = {(r["arm"], r["group"]): r for r in csv.DictReader(stream)}
    baseline = []
    for arm in ARMS:
        with np.load(OUT/arm/"frame_00.npz") as z:
            baseline.extend(z["combined"])
    baseline = np.array(baseline)
    with np.load(reference_directory(0)/"gs_common_points.npz") as z:
        cutoff = np.percentile(z["reference_sigma"], 90)
    for arm in ARMS:
        total = np.zeros(4, dtype=int)
        for frame in NEW:
            cloud = laspy.read(RESULTS/arm/f"frame_{frame:02d}.las")
            mapping = {int(k): j for j, k in enumerate(cloud.gs_row_id)}
            with np.load(reference_directory(frame)/"gs_common_points.npz") as z:
                ref_id, gs_id = z["reference_id"], z[arm+"_global_id"]
            with np.load(reference_directory(frame)/"dense_reference.npz") as z:
                target = z["sigma"][ref_id]
            rows = np.array([mapping[int(k)] for k in gs_id])
            score = cloud.risk_0_100[rows]
            y = (target >= cutoff).astype(int)
            pred = (score >= 90).astype(int)
            tn, fp, fn, tp = np.bincount(2*y+pred, minlength=4)
            counts = np.array([tp, fp, fn, tn])
            total += counts
            report = table[arm, f"prospective_test_{frame}"]
            np.testing.assert_array_equal(counts, [int(report[k]) for k in ("tp","fp","fn","tn")])
            # Choose by predicted value alone, before looking at its reference sigma.
            for requested in (25, 75, 85, 95):
                i = int(np.argmin(np.abs(score-requested)))
                j = int(rows[i])
                independent = percentileofscore(baseline, cloud.sigma_gs_scene[j], kind="mean")
                np.testing.assert_allclose(score[i], independent, atol=2e-14, rtol=0)
                examples.append(dict(arm=arm, frame=frame, requested_score=requested, gs_id=int(gs_id[i]),
                                     reference_id=int(ref_id[i]), x=cloud.x[j], y=cloud.y[j], z=cloud.z[j],
                                     risk_0_100=score[i], predicted_sigma=cloud.sigma_gs_scene[j],
                                     group_rate_pct=cloud.group_rate_pct[j], reference_sigma=target[i],
                                     reference_high=int(y[i])))
        report = table[arm, "prospective_test_pooled"]
        np.testing.assert_array_equal(total, [int(report[k]) for k in ("tp","fp","fn","tn")])
        print(arm, "TP, FP, FN, TN:", total)
    save_table(RESULTS/"point_examples.csv", examples)


if __name__ == "__main__":
    main()
