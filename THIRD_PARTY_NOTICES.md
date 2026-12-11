# Third-Party Components

The renderer calls the separately installed
[Graphdeco differentiable Gaussian rasterizer](https://github.com/graphdeco-inria/diff-gaussian-rasterization).
That component is distributed under the upstream
[Gaussian-Splatting license](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/main/LICENSE.md).
Its source and compiled binary remain external dependencies.

The project uses PyTorch, NumPy, SciPy, Open3D, OpenCV, Pillow, Matplotlib,
plyfile and Spyder under their respective licenses. Video encoding uses the
user's installed FFmpeg build and its associated license.

The bundled example data consist of project-generated controlled textured
surfaces, rendered images, point clouds, trained model parameters and evaluation
references. Their source experiment identifiers and result hashes are recorded
in `docs/source_manifest.json`.

## Public Video Dataset

Reference imagery and derived reconstruction videos in `media/cook_spinach/`
use the **Neural 3D Video Synthesis Dataset**, released by Facebook Research for
*Neural 3D Video Synthesis from Multi-View Video*.

- [Dataset and attribution](https://github.com/facebookresearch/Neural_3D_Video)
- [Original release](https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0)
- [CC BY-NC 4.0 license](https://github.com/facebookresearch/Neural_3D_Video/blob/main/LICENSE)

The presentation selects the first 30 timestamps, displays resized reference and
reconstruction images side by side, adds a labeled common detail crop, and renders
virtual camera views from the project's trained Gaussian models. Source filenames,
model hashes and presentation transformations are recorded in
`media/cook_spinach/video_manifest.json`. The upstream attribution and
noncommercial license apply to these dataset-derived materials.

The frame-10 scored LAS samples in `examples/results/cook_spinach_risk/` and the
risk figures in `media/cook_spinach/` are also derived from this sequence.
The figures add projected centre scores and reference-frequency comparisons.

## OSU Photogrammetric Reference

The dense-reference pipeline uses [Huang and Qin's implementation](https://github.com/GDAOSU/UncertaintyQuantification/tree/7fb75fad5a1c408d666e8477c7b7992f8bec8ff0)
of their [SfM and MVS error-propagation framework](https://doi.org/10.1016/j.isprsjprs.2026.04.047).
The upstream implementation is licensed under [Apache 2.0](docs/OSU_LICENSE.txt).
`osu_export_observations.patch` adds export of image observation variances in a
local runtime copy. The per-Gaussian predictor, percentile ranking and risk-band
evaluation are downstream analyses performed by this project.
