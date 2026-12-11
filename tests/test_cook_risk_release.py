"""Spyder F5: verify the published risk samples and figures of merit without benchmark inputs."""

import csv
import hashlib
from pathlib import Path

import laspy
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT/"docs/cook_risk"


def rows(filename):
    with (TABLES/filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    inventory = rows("inventory.csv")
    hashes = {r["file"]: r["sha256"] for r in rows("cloud_hashes.csv")}
    for arm in ("dense_adaptive", "surface_adaptive"):
        frame_rows = [r for r in inventory if r["arm"] == arm and r["frame"] != "all_30"]
        assert sorted(int(r["frame"]) for r in frame_rows) == list(range(30))
        assert sum(int(r["centres"]) for r in frame_rows) == 3000000
        total = next(r for r in inventory if r["arm"] == arm and r["frame"] == "all_30")
        assert sum(int(r["flagged"]) for r in frame_rows) == int(total["flagged"])
        path = ROOT/"examples/results/cook_spinach_risk"/arm/"frame_10.las"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[arm+"/frame_10.las"]
        cloud = laspy.read(path)
        expected = next(r for r in frame_rows if r["frame"] == "10")
        risk = np.asarray(cloud.risk_0_100)
        assert len(risk) == int(expected["centres"])
        assert np.all((risk >= 0) & (risk <= 100))
        np.testing.assert_array_equal(risk >= 90, cloud.high_risk)
        assert int(cloud.high_risk.sum()) == int(expected["flagged"])
        for r in rows("point_examples.csv"):
            if r["arm"] == arm and r["frame"] == "10":
                match = cloud.gs_row_id == int(r["gs_id"])
                assert match.sum() == 1
                np.testing.assert_array_equal(risk[match], [float(r["risk_0_100"])])
        metrics = next(r for r in rows("reference_metrics.csv")
                       if r["arm"] == arm and r["group"] == "prospective_test_pooled")
        bands = [r for r in rows("band_rates.csv") if r["arm"] == arm and r["group"] == metrics["group"]]
        assert sum(int(r["n"]) for r in bands) == int(metrics["matched"]) == 15225
        events = sum(int(r["reference_high"]) for r in bands)
        assert events == 1644
        high = next(r for r in bands if r["band"] == "90-100")
        np.testing.assert_allclose(int(high["reference_high"])/int(high["n"]), float(metrics["precision"]))
        np.testing.assert_allclose(int(high["reference_high"])/events, float(metrics["recall"]))
    print("PASS: released LAS scores, point examples, 60-frame counts and prospective risk bands.")


if __name__ == "__main__":
    main()
