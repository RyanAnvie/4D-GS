"""Locations of the public cook_spinach inputs and locally generated results."""

from pathlib import Path


ROOT = Path(__file__).resolve().parent
PUBLIC_PROJECT = ROOT  # Set to the benchmark project when storing its inputs elsewhere.
MODEL_DIR = Path("benchmark_results/cook_spinach_30f_surface_v1")
if not (PUBLIC_PROJECT / MODEL_DIR / "surface_adaptive/dynamic_gaussians_final.npz").is_file():
    for candidate in (ROOT.parent / "paper/AI_image/4D_GS", ROOT.parent / "4D_GS"):
        if (candidate / MODEL_DIR / "surface_adaptive/dynamic_gaussians_final.npz").is_file():
            PUBLIC_PROJECT = candidate
            break


def reference_directory(frame):
    name = f"benchmark_results/cook_spinach_osu_frame{frame}_v1"
    local = ROOT/name
    cached = PUBLIC_PROJECT/name
    if not local.exists() and (cached/"covariance_verification.json").is_file():
        return cached  # Only used by downstream readers; reconstruction always writes locally.
    return local


def provenance_name(path):
    if path.is_relative_to(ROOT):
        return path.relative_to(ROOT).as_posix()
    return path.relative_to(PUBLIC_PROJECT).as_posix()
