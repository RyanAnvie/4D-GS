"""Spyder F5: Huang & Qin Eq. 1, retaining cross-camera BA covariance in a relative datum."""

import json
import numpy as np
from PIL import Image

from prepare_osu_cook_reference import DATA, FRAME, output_directory, projection_blocks


def main(frame=FRAME):
    OUT=output_directory(frame)
    if not (OUT/"mvs_complete.json").exists():
        raise FileNotFoundError("Run run_osu_cook_mvs.py first.")
    receipt = OUT/"reference_summary.json"
    if receipt.exists():
        print(receipt.read_text())
        return
    with np.load(OUT/"sparse_covariance.npz") as src:
        R,C,f,pp = [src[k] for k in ("R","C","f","pp")]
        cams,covariance = src["camera_ids"],src["cov"]
    eig,vec = np.linalg.eigh(covariance)
    if eig.min() < -1e-12*eig.max():
        raise ValueError("Indefinite camera covariance.")
    L = (vec*np.sqrt(np.maximum(eig,0))).reshape(len(cams),7,-1)
    dense=OUT/"dense"
    all_xyz,all_cov,all_base,all_color,all_view,all_px,all_n = [],[],[],[],[],[],[]
    largest_relative_replay_error = 0.
    for file in sorted(dense.glob("cam*_observations.npz")):
        stem=file.name.removesuffix("_observations.npz")
        with np.load(file) as obs, np.load(dense/(stem+"_cov.npz")) as src:
            var,ids,u,v = [obs[k] for k in ("variances_px2","camera_ids","u","v")]
            points,baseline=src["xyz"],src["gt_cov"]
        pos = [cams.tolist().index(i) for i in ids]
        k=len(pos)
        full_cov=np.empty_like(baseline)
        complete=np.isfinite(var).all(axis=2)
        if not np.array_equal(np.isfinite(var[:,:,0]),np.isfinite(var[:,:,1])) or not complete[:,0].all():
            raise ValueError("Unexpected partial observation.")
        for start in range(0,len(points),128):
            sl=slice(start,start+128)
            X=points[sl]
            valid=complete[sl]
            B=np.zeros((len(X),k,2,3))
            AL=np.zeros((len(X),k,2,L.shape[-1]))
            for j,c in enumerate(pos):
                ix=valid[:,j]
                if not ix.any():
                    continue
                _,jx,ja=projection_blocks(X[ix],np.full(ix.sum(),c),R,C,f,pp)
                B[ix,j]=jx
                AL[ix,j]=ja@L[c]
            b=B.reshape(len(X),2*k,3)
            al=AL.reshape(len(X),2*k,-1)
            # Missing rows have zero Jacobians; unit dummy variance has no influence.
            d=np.where(valid[:,:,None],var[sl],1.).reshape(len(X),2*k)
            cov_uv=al@al.transpose(0,2,1)
            ii=np.arange(2*k)
            cov_uv[:,ii,ii]+=d
            prior=np.eye(3)*1e-6  # Authors' PRIOR_INV in this scene datum.
            information=b.transpose(0,2,1) @ np.linalg.solve(cov_uv,b) + prior
            full_cov[sl]=np.linalg.inv(information)
            pure=np.linalg.inv(b.transpose(0,2,1) @ (b/d[:,:,None]) + prior)
            relative=np.linalg.norm(pure-baseline[sl],axis=(1,2))/np.linalg.norm(baseline[sl],axis=(1,2))
            largest_relative_replay_error=max(largest_relative_replay_error,float(relative.max()))
            if relative.max()>2e-4 or np.linalg.eigvalsh(full_cov[sl]-pure).min() < -1e-9:
                raise ValueError(f"Disparity-only replay or covariance monotonicity failed: {relative.max()}")
        if not np.isfinite(full_cov).all() or np.linalg.eigvalsh(full_cov).min()<=0:
            raise ValueError("Invalid propagated covariance.")
        with Image.open(DATA/"images"/(stem+".png")) as image:
            colors=np.asarray(image.convert("RGB"))[v,u]
        all_xyz.append(points)
        all_cov.append(full_cov)
        all_base.append(baseline)
        all_color.append(colors)
        all_view.append(np.full(len(points),ids[0]))
        all_px.append(np.column_stack((u,v)))
        all_n.append(complete.sum(axis=1))
    xyz=np.concatenate(all_xyz)
    cov=np.concatenate(all_cov)
    base=np.concatenate(all_base)
    color=np.concatenate(all_color)
    # One actual anchor nearest each voxel centre. Overlapping views share camera/matching
    # errors; do not claim independent precision gains by inverse-covariance averaging.
    voxel_size=.05  # same scene-unit voxel edge as the published pipeline default
    cell=np.floor(xyz/voxel_size).astype(np.int64)
    distance=np.sum((xyz-(cell+.5)*voxel_size)**2,axis=1)
    order=np.lexsort((np.arange(len(xyz)),distance,cell[:,2],cell[:,1],cell[:,0]))
    distinct=np.r_[True,np.any(np.diff(cell[order],axis=0)!=0,axis=1)]
    keep=order[distinct]
    sigma=np.sqrt(np.trace(cov[keep],axis1=1,axis2=2))
    sigma_disp=np.sqrt(np.trace(base[keep],axis1=1,axis2=2))
    np.savez_compressed(OUT/"dense_reference.npz",xyz=xyz[keep],rgb=color[keep],cov=cov[keep],
        sigma=sigma,cov_disp=base[keep],sigma_disp=sigma_disp,camera=np.concatenate(all_view)[keep],
        pixel=np.concatenate(all_px)[keep],views=np.concatenate(all_n)[keep])
    import laspy
    header=laspy.LasHeader(point_format=3,version="1.2")
    header.scales=np.full(3,1e-6)
    header.offsets=xyz[keep].mean(axis=0)
    las=laspy.LasData(header)
    las.x,las.y,las.z=xyz[keep].T
    las.red,las.green,las.blue=(color[keep].astype(np.uint16)*257).T
    las.add_extra_dim(laspy.ExtraBytesParams(name="sigma_scene",type=np.float64))
    las.sigma_scene=sigma
    las.write(OUT/"dense_reference.las")
    report=dict(anchors=len(xyz),retained_voxels=len(keep),masters=len(all_xyz),voxel_edge_scene=voxel_size,
                median_sigma_disp=float(np.median(sigma_disp)),median_sigma_full=float(np.median(sigma)),
                max_relative_covariance_replay_error=largest_relative_replay_error,units="COLMAP scene units",
                assumption="SfM camera and dense matching errors are independent; relative gauge, fixed principal points")
    receipt.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report)


if __name__=="__main__":
    main()
