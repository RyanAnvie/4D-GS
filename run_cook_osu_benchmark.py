"""Spyder F5 in envtorch. Existing completed stages are reused; no GS retraining."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

from evaluate_osu_cook_gs import ARMS, MODELS, main as compare
from prepare_osu_cook_reference import ROOT, DATA, output_directory
from propagate_osu_cook_reference import main as propagate
from run_osu_cook_mvs import main as dense_reconstruct
from verify_osu_cook_reference import verify
from cook_paths import provenance_name, reference_directory


FRAMES = (0,15,29)
RESULTS = ROOT/"benchmark_results/cook_spinach_osu_comparison_v1"


def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def summarize(frames=FRAMES):
    RESULTS.mkdir(parents=True, exist_ok=True)
    records=[]
    hashes={}
    predictors={}
    for frame in frames:
        out=output_directory(frame)
        reference=json.loads((out/"reference_summary.json").read_bytes())
        scores=json.loads((out/"gs_comparison.json").read_bytes())
        check=json.loads((out/"covariance_verification.json").read_bytes())
        if check["checked_covariances"]!=100:
            raise ValueError("Missing independent verification.")
        with np.load(out/"gs_common_points.npz") as evaluated:
            target=evaluated["reference_sigma"]
            for arm in ARMS:
                report=scores["arms"][arm]
                for metric in ("negative_log_concentration","opacity_variance"):
                    score=evaluated[arm+"_"+metric]
                    if frame==frames[0]:
                        predictors[arm,metric]=IsotonicRegression(out_of_bounds="clip").fit(score,target)
                        first_mean=float(target.mean())
                    pred=predictors[arm,metric].predict(score)
                    row=dict(frame=frame,seconds=frame/30,arm=arm,score=metric,
                        anchors=reference["anchors"],dense_points=reference["retained_voxels"],
                        arm_matches=report["within_one_diagonal"],common_points=scores["common"],
                        median_reference_sigma_all=reference["median_sigma_full"],
                        spearman=report[metric]["spearman_vs_osu_sigma"],
                        spearman_all_arm_matches=report[metric]["spearman_all_arm_matches"],
                        spatial_transfer_rmse=report[metric]["spatial_oof_sigma_transfer_rmse"],
                        spatial_constant_rmse=report[metric]["constant_oof_rmse"],
                        frame0_transfer_rmse=None if frame==frames[0] else float(np.sqrt(np.mean((pred-target)**2))),
                        frame0_constant_rmse=None if frame==frames[0] else float(np.sqrt(np.mean((first_mean-target)**2))))
                    records.append(row)
        for name in ("dense_reference.npz","dense_reference.las","sparse_covariance.npz","sparse_receipt.json",
                     "mvs_complete.json","reference_summary.json","covariance_verification.json",
                     "gs_common_points.npz","gs_comparison.json"):
            path=out/name
            hashes[path.relative_to(ROOT).as_posix()]=sha256(path)
        for i in range(1,21):
            img=DATA/"images"/f"cam{i:02d}_frame_{frame:06d}.png"
            hashes[provenance_name(img)]=sha256(img)
    files=[DATA/"sfm.json",DATA/"views_manifest.json",DATA/"dataset_manifest.json"]
    files.extend(MODELS/arm/"dynamic_gaussians_final.npz" for arm in ARMS)
    files.extend(ROOT/name for name in ("prepare_osu_cook_reference.py","propagate_osu_cook_reference.py",
                 "run_osu_cook_mvs.py","osu_export_observations.patch","verify_osu_cook_reference.py",
                 "evaluate_osu_cook_gs.py",Path(__file__).name))
    for path in files:
        hashes[provenance_name(path)]=sha256(path)
    table=RESULTS/"comparison.csv"
    receipt=RESULTS/"receipt.json"
    if receipt.exists():
        old=json.loads(receipt.read_bytes())
        if hashes!=old["hashes"] or sha256(table)!=old["csv_sha256"]:
            raise ValueError("Inputs or results changed; existing comparison was not overwritten.")
    else:
        with table.open("x",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        receipt.write_text(json.dumps(dict(frames=frames,hashes=hashes,csv_sha256=sha256(table)),indent=2))
    print("Verified comparison table:",table)


def ensure_reference(frame):
    if not (reference_directory(frame)/"covariance_verification.json").is_file():
        dense_reconstruct(frame)
        propagate(frame)
        compare(frame)
        verify(frame)


if __name__=="__main__":
    for frame in FRAMES:
        dense_reconstruct(frame)
        propagate(frame)
        compare(frame)
        verify(frame)
    summarize()
