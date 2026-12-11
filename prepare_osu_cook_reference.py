"""Spyder F5: measured sparse tracks and relative-datum BA for one synchronized frame."""

import json
import sys

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve, splu
from scipy.spatial.transform import Rotation


from cook_paths import ROOT, PUBLIC_PROJECT

DATA = PUBLIC_PROJECT / "benchmark_data/cook_spinach_30f_50k"
SOURCE = PUBLIC_PROJECT / "benchmark_data/osu_uq_source_v1"
FRAME = 0
RATIO = 0.75
MAX_INITIAL_ERROR_PX = 3.0
MIN_TRACK = 3
REVISION = "7fb75fad5a1c408d666e8477c7b7992f8bec8ff0"


def projection_blocks(points, camera_ids, R, C, focal, principal):
    y = np.einsum("nij,nj->ni", R[camera_ids], points-C[camera_ids])
    z = y[:, 2]
    if np.any(z <= 0):
        raise ValueError("Observation behind a camera.")
    xy = y[:, :2] / z[:, None]
    f = focal[camera_ids]
    uv = xy*f[:, None] + principal[camera_ids]
    dp = np.zeros((len(y), 2, 3))
    dp[:, 0, 0] = f/z
    dp[:, 1, 1] = f/z
    dp[:, :, 2] = -xy * (f/z)[:, None]
    point_jac = dp @ R[camera_ids]
    # Left rotation increments (radians), world camera centre, log focal.
    rot = np.cross(y[:, None, :], dp)
    cam_jac = np.concatenate([rot, -point_jac, (uv-principal[camera_ids])[:, :, None]], axis=2)
    return uv, point_jac, cam_jac


def make_tracks(files, R, C, focal, principal):
    sift = cv2.SIFT_create(nfeatures=2500)
    matcher = cv2.BFMatcher()
    xy, desc = [], []
    for file in files:
        gray = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(file)
        keys, d = sift.detectAndCompute(gray, None)
        xy.append(np.array([k.pt for k in keys]))
        desc.append(d)
    offsets = np.cumsum([0] + [len(k) for k in xy])
    links = []
    for i in range(len(xy)):
        for j in range(i):
            forward = matcher.knnMatch(desc[i], desc[j], k=2)
            backward = matcher.knnMatch(desc[j], desc[i], k=2)
            for m, second in forward:
                n, other = backward[m.trainIdx]
                if m.distance < RATIO*second.distance and n.distance < RATIO*other.distance and n.trainIdx == m.queryIdx:
                    links.append((offsets[i]+m.queryIdx, offsets[j]+m.trainIdx))
    a,b = np.array(links).T
    graph = sparse.coo_matrix((np.ones(len(a)), (a,b)), shape=(offsets[-1], offsets[-1]))
    _, labels = connected_components(graph, directed=False)
    groups = {}
    for idx in np.unique(np.r_[a,b]):
        groups.setdefault(labels[idx], []).append(idx)
    X, observations, cameras, point_ids = [], [], [], []
    projections = np.concatenate([R, -(R @ C[:,:,None])], axis=2)
    for group in groups.values():
        ids = np.searchsorted(offsets[1:], group, side="right")
        if len(ids) < MIN_TRACK or len(np.unique(ids)) != len(ids):
            continue
        pixels = np.array([xy[i][k-offsets[i]] for k,i in zip(group,ids)])
        norm = (pixels-principal[ids])/focal[ids,None]
        P = projections[ids]
        M = norm[:,:,None]*P[:,2:3,:] - P[:,:2,:]
        h = np.linalg.svd(M.reshape(-1,4), full_matrices=False)[2][-1]
        if abs(h[3]) < 1e-12:
            continue
        point = h[:3]/h[3]
        y = np.einsum("nij,nj->ni",R[ids],point-C[ids])
        if np.any(y[:,2] <= 0):
            continue
        reproj = y[:,:2]/y[:,2:3]*focal[ids,None]+principal[ids]
        if np.max(np.linalg.norm(reproj-pixels,axis=1)) > MAX_INITIAL_ERROR_PX:
            continue
        point_ids.extend([len(X)]*len(ids))
        cameras.extend(ids)
        observations.extend(pixels)
        X.append(point)
    return np.array(X), np.array(cameras), np.array(point_ids), np.array(observations), len(links), len(groups)


def adjust(R, C, focal, principal, points, cams, ids, uv):
    nc, n = len(C),len(uv)
    free = np.ones((nc,7),bool)
    free[0,:6] = False
    far = np.argmax(np.linalg.norm(C-C[0],axis=1))
    axis = np.argmax(abs(C[far]-C[0]))
    free[far,3+axis] = False
    rows = np.arange(2*n).reshape(n,2,1)
    costs = []
    for iteration in range(61):
        pred, B, A = projection_blocks(points[ids],cams,R,C,focal,principal)
        residual = (pred-uv).ravel()
        cost = residual @ residual
        costs.append(float(cost))
        cam_cols = 7*cams[:,None,None]+np.arange(7)
        pt_cols = 3*ids[:,None,None]+np.arange(3)
        Jc = sparse.coo_matrix((A.ravel(),(np.broadcast_to(rows,A.shape).ravel(),
                         np.broadcast_to(cam_cols,A.shape).ravel())),shape=(2*n,7*nc)).tocsr()[:,free.ravel()]
        Jp = sparse.coo_matrix((B.ravel(),(np.broadcast_to(rows,B.shape).ravel(),
                         np.broadcast_to(pt_cols,B.shape).ravel())),shape=(2*n,3*len(points))).tocsr()
        J = sparse.hstack((Jc,Jp),format="csc")
        normal = (J.T@J).tocsc()
        step = spsolve(normal,-J.T@residual)
        if not np.isfinite(step).all():
            raise ValueError("Unobservable BA step.")
        dc = np.zeros_like(free,dtype=float)
        dc[free] = step[:free.sum()]
        dx = step[free.sum():].reshape(-1,3)
        if iteration and np.linalg.norm(J@step) < 1e-6*np.linalg.norm(residual):
            break
        for factor in (1.,.5,.25,.125,.0625,.03125):
            nr = Rotation.from_rotvec(factor*dc[:,:3]).as_matrix() @ R
            cc,ff,xx = C+factor*dc[:,3:6],focal*np.exp(factor*dc[:,6]),points+factor*dx
            next_uv = projection_blocks(xx[ids],cams,nr,cc,ff,principal)[0]
            if np.sum((next_uv-uv)**2) < cost:
                R,C,focal,points = nr,cc,ff,xx
                break
        else:
            raise ValueError("BA did not descend.")
    else:
        raise ValueError("BA did not converge.")
    # Schur complement retains cross-camera and camera/focal correlations.
    cross = (Jp.T@Jc).toarray()
    schur = (Jc.T@Jc).toarray() - cross.T @ splu((Jp.T@Jp).tocsc()).solve(cross)
    schur = (schur+schur.T)*.5
    np.linalg.cholesky(schur)
    dof = J.shape[0]-J.shape[1]
    if dof <= 0:
        raise ValueError("No redundancy for the image noise estimate.")
    cov = np.zeros((7*nc,7*nc))
    cov[np.ix_(free.ravel(),free.ravel())] = np.linalg.inv(schur)*(cost/dof)
    return R,C,focal,points,cov,dict(dof=int(dof),sparse_sigma_px=float(np.sqrt(cost/dof)),
                costs_sse_px2=costs,scale_camera_index=int(far),scale_center_axis=int(axis))


def output_directory(frame):
    return ROOT / f"benchmark_results/cook_spinach_osu_frame{frame}_v1"


def main(frame=FRAME):
    sys.path.insert(0,str(SOURCE/"scripts"))
    import colmap_io
    out_dir = output_directory(frame)
    if (out_dir/"sparse_receipt.json").exists():
        print("Retained sparse model:", out_dir)
        return
    manifest = json.loads((DATA/"dataset_manifest.json").read_bytes())
    sfm = json.loads((DATA/"sfm.json").read_bytes())
    ids = manifest["train_camera_ids"]
    poses = {r["key"]: r["value"] for r in sfm["extrinsics"]}
    intr = {r["key"]: r["value"]["ptr_wrapper"]["data"] for r in sfm["intrinsics"]}
    views = {r["value"]["ptr_wrapper"]["data"]["filename"]:r["value"]["ptr_wrapper"]["data"] for r in sfm["views"]}
    names = [f"cam{i:02d}_frame_{frame:06d}.png" for i in ids]
    C = np.array([poses[views[n]["id_pose"]]["center"] for n in names])
    R = np.array([poses[views[n]["id_pose"]]["rotation"] for n in names])
    f = np.array([intr[views[n]["id_intrinsic"]]["focal_length"] for n in names])
    pp = np.array([intr[views[n]["id_intrinsic"]]["principal_point"] for n in names])
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    files = [DATA/"images"/n for n in names]
    X, cams, pid, uv, edges, groups = make_tracks(files,R,C,f,pp)
    print("Sparse tie points, observations:",len(X),len(uv),flush=True)
    rr,cc,ff,X,cov,summary = adjust(R,C,f,pp,X,cams,pid,uv)
    out = out_dir/"sparse"
    out.mkdir(exist_ok=False,parents=True)
    cameras, images, points = {},{},{}
    local = np.empty(len(cams),int)
    pred = projection_blocks(X[pid],cams,rr,cc,ff,pp)[0]
    width,height=manifest["image_size"]
    for k,i in enumerate(ids):
        mask = cams==k
        local[mask] = np.arange(mask.sum())
        cameras[i]=colmap_io.Camera(i,"PINHOLE",width,height,[ff[k],ff[k],*pp[k]])
        quat=Rotation.from_matrix(rr[k]).as_quat()[[3,0,1,2]]
        images[i]=colmap_io.Image(i,quat,-rr[k]@cc[k],i,names[k],uv[mask],pid[mask]+1)
    for j,point in enumerate(X):
        mask=pid==j
        error=np.linalg.norm(pred[mask]-uv[mask],axis=1).mean()
        points[j+1]=colmap_io.Point3D(j+1,point,np.full(3,128,np.uint8),error,np.array(ids)[cams[mask]],local[mask])
    colmap_io.write_model(cameras,images,points,str(out),".bin")
    np.savez_compressed(out_dir/"sparse_covariance.npz",R=rr,C=cc,f=ff,pp=pp,cov=cov,
                        camera_ids=ids,source_R=R,source_C=C,source_f=f,X=X,obs_cam=cams,obs_point=pid,uv=uv)
    summary.update(frame=frame, camera_ids=ids, num_points=len(X), observations=len(uv), mutual_edges=edges,
                   initial_components=groups,max_initial_reprojection_px=MAX_INITIAL_ERROR_PX,
                   max_center_adjustment_scene=float(np.linalg.norm(cc-C,axis=1).max()),
                   metric_scale_known=False)
    (out_dir/"sparse_receipt.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(summary)


if __name__=="__main__":
    main()
