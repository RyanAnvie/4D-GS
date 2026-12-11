# Geometric risk on cook_spinach

## Read the release

The table in the [English](../README.md) and [Chinese](../README.zh-CN.md) READMEs uses the two `prospective_test_pooled` rows in [reference_metrics.csv](cook_risk/reference_metrics.csv). Its four score bands are in [band_rates.csv](cook_risk/band_rates.csv). Rows with the same frame and reference ID in the two variants describe the same reference point. Report each variant separately.

- [Inventory](cook_risk/inventory.csv): all 30 timestamps, counts and score distribution per variant. A record is a Gaussian centre at one timestamp.
- [Position-scale transfer](cook_risk/paired_metrics.csv): held-frame ranking and error against the OSU reference σ, including temporal-only, photogrammetry-only, confidence and Beta controls.
- [Point examples](cook_risk/point_examples.csv): original GS row ID, coordinates, predicted σ, score, calibration-group frequency and observed reference σ.
- [Source run settings](cook_risk/settings.csv) and [original LAS checksums](cook_risk/cloud_hashes.csv).

Open either bundled frame-10 LAS in CloudCompare. Select **risk_0_100** and fix the colour range to 0–100. **sigma_gs_scene** is the predicted position scale in local SfM coordinates; **group_rate_pct** is the observed frequency of a high reference σ in that score band on calibration frames 15 and 29. **gs_row_id** maps back to the trained model. The colour figure shows a camera-10 projection with the median of occupied pixels in each 4×4 tile; grey tiles contain no projected samples.

## Measurement and test design

The [OSU method of Huang and Qin](https://doi.org/10.1016/j.isprsjprs.2026.04.047) supplies the photogrammetric reference. For each timestamp the pipeline uses sparse bundle adjustment and multi-view matching, then propagates camera-parameter and image-matching covariance to a position covariance. The supervised target is the square root of its trace. Matching uses mutual nearest neighbours within one reference-voxel diagonal (√3 × 0.05 scene units), intersected across the two GS models.

Frame 0 fits the predictor on 8,631 shared reference points and defines two fixed scales: the risk-score percentile uses **all 200,000 GS centres** in that frame, while the high-reference cutoff uses **the 8,631 unique matched reference points**. Frames 15 and 29 calibrate the four group frequencies. Frames 10 and 20 test them on 8,125 and 7,100 matches, respectively; frames 7 and 22 are recorded separately. For the two test frames, 1,644 of 15,225 matches exceed the fixed reference cutoff. These are comparisons against modelled photogrammetric position uncertainty from the same scene and imagery.

## Reproduce in Spyder

1. Use the repository environment in [README](../README.md#environment). In [cook_paths.py](../cook_paths.py), set `PUBLIC_PROJECT` to the benchmark project containing `benchmark_data/cook_spinach_30f_50k/` (images, SfM and manifest) and `benchmark_results/cook_spinach_30f_surface_v1/{dense_adaptive,surface_adaptive}/` (trained NPZ, photogrammetry targets and per-frame PLYs). The current machine's layout is detected automatically.
2. The scoring run reads verified OSU frame references from that project or from the release's own `benchmark_results/`. To reconstruct a missing reference, place the [OSU implementation at the pinned revision](https://github.com/GDAOSU/UncertaintyQuantification/tree/7fb75fad5a1c408d666e8477c7b7992f8bec8ff0) at `PUBLIC_PROJECT/benchmark_data/osu_uq_source_v1/` as a Git checkout. The runner applies the observation-export patch to a separate runtime copy.
3. Open [score_cook_unreliability.py](../score_cook_unreliability.py) and press F5. It fits or verifies the centre predictor, scores all 60 model frames and writes LAS files, group rates and test metrics under the release's local `benchmark_results/`; source models are read-only. [evaluate_cook_center_sigma.py](../evaluate_cook_center_sigma.py) runs the separate position-scale ablations.
4. Run [check_cook_risk_numbers.py](../check_cook_risk_numbers.py) to rejoin the LAS rows to dense reference points and independently reproduce the test counts. [plot_cook_unreliability.py](../plot_cook_unreliability.py) renders the summary figure. [tests/test_cook_risk_release.py](../tests/test_cook_risk_release.py) checks the bundled samples and reported statistics using only files in this repository.
