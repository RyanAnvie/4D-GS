"""Spyder F5: compare archived GS uncertainty with the OSU dense reference on common points."""

import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression

from prepare_osu_cook_reference import FRAME, ROOT, output_directory
from cook_paths import PUBLIC_PROJECT, MODEL_DIR


MODELS = PUBLIC_PROJECT / MODEL_DIR
ARMS = ("dense_adaptive","surface_adaptive")
VOXEL = .05


def rank_correlation(a,b):
    if np.unique(a).size < 2 or np.unique(b).size < 2:
        return None
    return float(spearmanr(a,b).statistic)


def model_correspondences(arm, xyz, tree, frame):
    with np.load(MODELS/arm/"dynamic_gaussians_final.npz") as z:
        ids=np.flatnonzero(z["frame_indices"].ravel()==frame)
        centres=z["mu_ref"][ids].astype(float)
        if not np.allclose(z["t_ref"].ravel()[ids],frame/30,rtol=0,atol=1e-7):
            raise ValueError("Wrong model epoch.")
        var=z["opacity_variance"].ravel()[ids]
        kappa=z["opacity_concentration"].ravel()[ids]
    distance,ref_id=tree.query(centres)
    _,reverse=cKDTree(centres).query(xyz)
    mutual=reverse[ref_id]==np.arange(len(centres))
    # One voxel diagonal is a stated spatial resolution criterion, not a fitted uncertainty gate.
    matched=mutual & (distance<=np.sqrt(3)*VOXEL)
    m=np.flatnonzero(matched)
    info=dict(frame_gaussians=len(ids),mutual=int(mutual.sum()),within_one_diagonal=int(matched.sum()),
              unmatched=int((~matched).sum()),distance_quantiles_all_nn=np.percentile(distance,[50,90,95]).tolist())
    return dict(global_id=ids[m],xyz=centres[m],ref=ref_id[m],distance=distance[m],
                opacity_variance=var[m],negative_log_concentration=-np.log(kappa[m])),info


def compare_scores(score,ref_sigma,separation,fold):
    # Each spatial block is predicted by a map trained only on the other blocks.
    predicted=np.empty_like(ref_sigma)
    constant=np.empty_like(ref_sigma)
    for k in range(5):
        training=fold!=k
        reg=IsotonicRegression(increasing=True,out_of_bounds="clip")
        reg.fit(score[training],ref_sigma[training])
        predicted[~training]=reg.predict(score[~training])
        constant[~training]=ref_sigma[training].mean()
    edges=np.quantile(score,[.25,.5,.75])
    quartile=np.searchsorted(edges,score,side="left")
    report=dict(spearman_vs_osu_sigma=rank_correlation(score,ref_sigma),
                spearman_vs_center_discrepancy=rank_correlation(score,separation),
                quartile_counts=[int((quartile==j).sum()) for j in range(4)],
                median_osu_sigma_by_score_quartile=[float(np.median(ref_sigma[quartile==j])) if np.any(quartile==j) else None for j in range(4)],
                spatial_oof_sigma_transfer_rmse=float(np.sqrt(np.mean((predicted-ref_sigma)**2))),
                constant_oof_rmse=float(np.sqrt(np.mean((constant-ref_sigma)**2))))
    return report,predicted


def main(frame=FRAME):
    OUT=output_directory(frame)
    output=OUT/"gs_comparison.json"
    if output.exists():
        print(output.read_text())
        return
    with np.load(OUT/"dense_reference.npz") as z:
        xyz,sigma=z["xyz"],z["sigma"]
    tree=cKDTree(xyz)
    models={}
    report=dict(reference_points=len(xyz),radius_scene=np.sqrt(3)*VOXEL,arms={})
    for arm in ARMS:
        models[arm],report["arms"][arm]=model_correspondences(arm,xyz,tree,frame)
    shared=np.intersect1d(models[ARMS[0]]["ref"],models[ARMS[1]]["ref"])
    if len(shared)==0:
        raise ValueError("No common mutual correspondences.")
    # Deterministic spatial grouping: one unit = 20 reference voxels. Hash whole blocks, not points.
    cell=np.floor(xyz[shared]/(20*VOXEL)).astype(np.int64)
    fold=(cell[:,0]*73856093 ^ cell[:,1]*19349663 ^ cell[:,2]*83492791)%5
    ref_sigma=sigma[shared]
    report.update(common=len(shared),common_reference_fraction=len(shared)/len(xyz),
                  common_median_reference_sigma=float(np.median(ref_sigma)),
                  split_block_size_scene=20*VOXEL,fold_counts=np.bincount(fold,minlength=5).tolist(),
                  units="unverified metric scale; scene coordinates",calibrated_error_coverage=False)
    arrays=dict(reference_id=shared,reference_sigma=ref_sigma,fold=fold,ref_xyz=xyz[shared])
    for arm in ARMS:
        model=models[arm]
        order=np.argsort(model["ref"])
        ix=order[np.searchsorted(model["ref"][order],shared)]
        np.testing.assert_array_equal(model["ref"][ix],shared)
        dist=model["distance"][ix]
        item=report["arms"][arm]
        item.update(matched_unique=len(model["ref"]),common_distance_p50_p95=np.percentile(dist,[50,95]).tolist())
        for k in ("global_id","xyz","distance","opacity_variance","negative_log_concentration"):
            arrays[arm+"_"+k]=model[k][ix]
        for score in ("opacity_variance","negative_log_concentration"):
            item[score],arrays[arm+"_"+score+"_oof_sigma"]=compare_scores(model[score][ix],ref_sigma,dist,fold)
            item[score]["spearman_all_arm_matches"]=rank_correlation(model[score],sigma[model["ref"]])
    np.savez_compressed(OUT/"gs_common_points.npz",**arrays)
    output.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
