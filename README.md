# Photogrammetry-Guided 4D Gaussian Splatting

[English](README.md) | [简体中文](README.zh-CN.md)

This project reconstructs time-varying 3D Gaussian surfaces and ranks **which Gaussian centres to inspect first**. On the public Neural 3D Video `cook_spinach` sequence, multi-camera geometry, RGB consistency and adjacent-frame surface differences yield a geometric risk score for each centre. The repository also includes self-contained translation and deformation examples.

![Public cook_spinach: original video, adaptive 4DGS and surface-constrained 4DGS](media/cook_spinach/preview.gif)

[Original / reconstruction comparison](media/cook_spinach/cook_spinach_comparison.mp4) · [3D Gaussian camera orbit](media/cook_spinach/cook_spinach_3d.mp4) · [Full-resolution preview](media/cook_spinach/poster.png)

## Contribution: Geometric Risk per Gaussian Centre

1. **Estimate position uncertainty separately from opacity.** A predictor fitted on frame 0 combines camera-ray intersection geometry, in-frame view count, cross-view RGB dispersion and adjacent-frame surface mismatch. Its target is the dense photogrammetric position scale σ = √trace(Σxyz), in scene units, from the [OSU SfM+MVS error-propagation method](https://github.com/GDAOSU/UncertaintyQuantification).
2. **Give both reconstructions one risk scale.** Each centre receives a 0–100 percentile score relative to the same 200,000 frame-0 centres. Across 30 frames, 274,532 of 3,000,000 centre records (9.15%) scored ≥90 with adaptive densification; 293,015 of 3,000,000 (9.77%) did so with surface constraints.
3. **Test the ranking on the same reference points.** Frames 15 and 29 supplied the calibration frequencies. On test frames 10 and 20, both variants were compared at the same 15,225 matched reference points. A high-reference event means OSU σ ≥ 0.28990 scene units (the frame-0 reference 90th percentile).

| GS variant | High-reference rate, score <50 | High-reference rate, score ≥90 | Enrichment vs. all matches | AUROC: geometric risk / opacity confidence / Beta variance |
|---|---:|---:|---:|---:|
| Adaptive densification | 7.17% | 28.70% (157/547) | 2.66× | 0.701 / 0.586 / 0.466 |
| Surface-constrained | 7.07% | 27.15% (155/571) | 2.51× | 0.707 / 0.593 / 0.461 |

The score selects a review budget: inspecting scores ≥90 retrieved 9.55% / 9.43% of the 1,644 reference-high points; inspecting scores ≥50 retrieved 51.28% / 52.62% (adaptive / surface). A score of 95 means the 95th percentile of predicted risk.

![Synchronized camera-10 source RGB and surface-constrained GS risk map, frames 0 to 29](media/cook_spinach/cook_spinach_risk_preview.gif)

[Watch at quarter speed](media/cook_spinach/cook_spinach_risk_slow.mp4) · [Original speed (30 fps)](media/cook_spinach/cook_spinach_risk_realtime.mp4) · [Frame 10 and risk-band chart](media/cook_spinach/risk_preview.png). Both panels show the same camera and timestamp; yellow is high risk and grey marks tiles without a projected centre. The slow video repeats the one-second sequence three times. [Spyder export script](export_cook_risk_video.py) · [Frame manifest](media/cook_spinach/risk_video_manifest.json).

[Per-frame metrics](docs/cook_risk/reference_metrics.csv) · [All score bands](docs/cook_risk/band_rates.csv) · [3D point examples](docs/cook_risk/point_examples.csv) · [Open a scored LAS: adaptive](examples/results/cook_spinach_risk/dense_adaptive/frame_10.las) / [surface](examples/results/cook_spinach_risk/surface_adaptive/frame_10.las) · [Method and reproduction](docs/GEOMETRIC_RISK.md)

## Public Dataset Results

The downloaded [Neural 3D Video dataset](https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0) supplies the real, synchronized multiview `cook_spinach` sequence. The displayed runs use 30 timestamps, 600 training images from cameras 01-20, and 30 held-out camera-00 images. Both models were trained for 6,000 iterations with SH degree 1 and contain 100,000 active Gaussians per timestamp.

The comparison video shows the original held-out images, adaptive densification, and the surface-constrained variant. A fixed detail crop enlarges the hand and pan below each full image. The 3D video separately shows time playback, a camera orbit at fixed scene time, and combined camera/time motion. Both videos use the saved trained results. See [public-result provenance and playback details](docs/PUBLIC_RESULTS.md).

## Implemented Features

- Dynamic Gaussian positions, local velocities, anisotropic scales and rotations.
- Adaptive densification with source identifiers and surface-support constraints.
- Exposure integration, temporal image supervision and held-out camera/time evaluation.
- Photogrammetry-guided Beta opacity parameters and scalar-field visualization.
- A 3D viewer with timeline, play/pause, orbit, zoom, experiment switching and colorbars.
- RGB, geometric risk (0–100), opacity confidence `log(kappa)` and Beta opacity variance `mu*(1-mu)/(kappa+1)` displays. Here `mu` is opacity mean and `kappa` is Beta concentration.
- Saved NPZ models, attributed PLY sequences, image metrics, mesh-distance metrics and confidence-error statistics.
- Three-parameter local disparity-plane refinement with executable numerical tests.

## Open In Spyder

Use **envtorch**, open `view_pointclouds.py` and press **F5** to inspect the local 30-frame **cook_spinach / Surface-constrained** result. In **Color**, choose **Geometric risk (0-100)**; set **Minimum risk** to **90** to isolate centres scoring ≥90. Switch back to **RGB** to see the same centres in their original colours. The 0–100 colour scale stays fixed across frames and variants. Switch **Experiment** to **Adaptive densification** to compare at the same time and viewpoint. Drag to orbit, scroll to zoom, Ctrl-drag to pan, and press Space to play/pause (default 0.25x).

`PUBLIC_PROJECT` in [cook_paths.py](cook_paths.py) locates the benchmark images, trained models and saved risk outputs; `DEFAULT_EXPERIMENT` in the viewer selects the initial variant. The two linked frame-10 LAS samples and the result tables are bundled and can be inspected directly.

For the bundled controlled examples, open `view_controlled_results.py` and press **F5** to switch between **Translation** and **Deformation**.

All entry points use editable Python settings and run without command-line arguments. Input paths are resolved relative to the repository, independently of Spyder's working directory.

Regression scripts live in `tests/`. Press F5 on the root-level `run_checks.py`
to run the complete suite, or open any `tests/test_*.py` file and press F5 to run
that check directly. Both forms resolve project imports and assets from the file
location, without requiring a particular working directory.

| Script | Action |
|---|---|
| `view_controlled_results.py` | Open both bundled 3D sequences with experiment switching |
| `view_pointclouds.py` | Open cook_spinach with adaptive / surface-constrained switching |
| `train_4dgs.py` | Train the selected example with a 120-iteration quick profile |
| `evaluate_results.py` | Rerender both trained models and evaluate all seven timestamps |
| `calibration_eval.py` | Export image confidence/error analysis and figures |
| `score_cook_unreliability.py` | Compute geometric risk for both sequences and evaluate it against matched OSU reference points |
| `check_cook_risk_numbers.py` | Recompute test counts and example scores from the exported LAS and reference arrays |
| `export_video.py` | Create an orbit MP4, animated GIF, poster and rendering manifest |
| `export_public_video.py` | Recreate the real-data comparison and 3D videos from the local public-benchmark runs |
| `run_checks.py` | Run the packaged regression suite and save individual logs |

In `train_4dgs.py`, set `EXPERIMENT` to `"translation"` or `"deformation"`. Set `PROFILE="full"` to use the saved 3,000-iteration configuration. The quick profile exercises all five training stages and adaptive splitting. New training, evaluation and video runs are written into timestamped folders under `outputs/`.

The viewer displays Gaussian ellipsoid outlines or Gaussian centers. The video renders the same saved model parameters using CUDA alpha-composited Gaussian splatting, with a common orbit camera and fixed color scales.

For public-video regeneration, `PUBLIC_PROJECT` in `export_public_video.py` points to the original `4D_GS` project containing the downloaded data and saved `cook_spinach_30f_surface_v1` runs. On the current machine this path is detected automatically. The two public videos and their source manifest are included in `media/cook_spinach/`.

## Included Results

[Controlled RGB / confidence / uncertainty video](media/4dgs_sequence.mp4) · [Controlled preview](media/poster.png)

The controlled examples use designed textured surfaces, metric camera geometry and seed 1201. Training uses 16 images from four cameras at frames 0, 2, 4 and 6. The evaluation sequence contains seven timestamps from 0.00 to 0.30 seconds, spaced by 0.05 seconds.

| Result | Translation | Deformation |
|---|---:|---:|
| Exported timestamps | 7 | 7 |
| Active / unique Gaussian centers per timestamp | 12,000 / 12,000 | 12,000 / 12,000 |
| Training iterations | 3,000 | 3,000 |
| Spherical-harmonic degree | 0 | 0 |
| Evaluation images | 22 | 22 |
| Mean evaluation PSNR | 21.418 dB | 21.402 dB |
| Mean surface distance at held-out times | 4.292 mm | 4.227 mm |

PSNR is averaged over the 22 evaluation images. Surface distance is the unsigned nearest-triangle distance of Gaussian centers, averaged at frames 1, 3 and 5. Numeric source data are in each example's `independent_evaluation/summary.json`; lengths are stored in meters. The video uses the seven saved timestamps, held for six video frames each at 24 fps, with six playback cycles.

## Environment

The local validated stack uses Python 3.10, PyTorch 2.8.0 with CUDA 12.9, Open3D 0.19.0, NumPy 2.2.6, SciPy 1.15.2, Spyder 6.0.8 and an NVIDIA RTX 4080 SUPER. The 3D PLY viewer uses Open3D. Training, model rendering and evaluation use the CUDA rasterizer. Video export uses FFmpeg on `PATH`.

For a new environment:

```powershell
conda create -n envtorch python=3.10
conda activate envtorch
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r requirements.txt
python -m pip install -r requirements-spyder.txt
```

Install the [Graphdeco Gaussian rasterizer](https://github.com/graphdeco-inria/diff-gaussian-rasterization) using a CUDA toolkit and, on Windows, Visual Studio C++ build tools:

```powershell
git clone --recursive https://github.com/graphdeco-inria/diff-gaussian-rasterization.git external/diff-gaussian-rasterization
python -m pip install --no-build-isolation ./external/diff-gaussian-rasterization
spyder
```

The PyTorch wheel command follows the [official version-specific installation instructions](https://pytorch.org/get-started/previous-versions/). The existing local `envtorch` installation can be used directly. Select that environment's Python interpreter in Spyder and restart its kernel after changing interpreters.

## Repository Layout

```text
train_4dgs.py, model.py, renderer.py    Training and dynamic rendering
data_io.py, ply_utils.py              Camera, point-cloud and model I/O
densification.py, surface_support.py  Density and geometric constraints
gs_uncertainty/                      Beta opacity, evidence and error-bound tools
view_*.py                            Interactive 3D inspection
evaluate_results.py, calibration_eval.py
export_video.py, run_checks.py
tests/test_*.py                      Regression tests
examples/data/                       Training inputs and evaluation references
examples/results/                    Saved models and attributed PLY sequences
media/                               MP4, GIF and poster
docs/                                Data format, provenance and validation records
outputs/                             Locally generated runs (Git-ignored)
```

See [data formats](docs/DATA.md), [validation records](docs/VALIDATION.md), [source provenance](docs/source_manifest.json), and [third-party notices](THIRD_PARTY_NOTICES.md).


## Acknowledgments

We gratefully acknowledge NVIDIA Corporation for providing NVIDIA GPU through the NVIDIA Academic Grant Program to support the development and experimental validation of this project.
