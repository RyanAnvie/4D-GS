"""Independent projection differences and augmented normal equations for sampled dense points."""

import json
import cv2
import numpy as np

from prepare_osu_cook_reference import FRAME, output_directory


def project(X,R,C,f,pp):
    K=np.array([[f,0,pp[0]],[0,f,pp[1]],[0,0,1.]])
    uv,_=cv2.projectPoints(X.reshape(1,3),cv2.Rodrigues(R)[0],-R@C,K,None)
    return uv.ravel()


def verify(frame=FRAME):
    out=output_directory(frame)
    with np.load(out/"sparse_covariance.npz") as z:
        R,C,f,pp,ids,S=[z[k] for k in ("R","C","f","pp","camera_ids","cov")]
    with np.load(out/"dense_reference.npz") as z:
        xyz,master,pixel,cov,base,sigma=[z[k] for k in ("xyz","camera","pixel","cov","cov_disp","sigma")]
    np.testing.assert_allclose(sigma**2,cov.trace(axis1=1,axis2=2),rtol=1e-12)
    if np.any(np.linalg.eigvalsh(cov)<=0) or len(np.unique(np.floor(xyz/.05).astype(int),axis=0))!=len(xyz):
        raise ValueError("Invalid covariance or duplicate reference voxel.")
    maximum=0.
    count=0
    eps=1e-5
    for camera in ids:
        candidates=np.flatnonzero(master==camera)
        selected=candidates[np.linspace(0,len(candidates)-1,5,dtype=int)]
        stem=f"cam{camera:02d}_frame_{frame:06d}"
        with np.load(out/"dense"/(stem+"_observations.npz")) as z:
            variance=z["variances_px2"]
            camera_ids=z["camera_ids"]
            index={tuple(v):i for i,v in enumerate(np.column_stack((z["u"],z["v"])))}
        for i in selected:
            row=variance[index[tuple(pixel[i])]]
            good=np.isfinite(row).all(axis=1)
            which=[ids.tolist().index(c) for c in camera_ids[good]]
            m=len(which)
            A=np.zeros((2*m,7*m))
            B=np.empty((2*m,3))
            for j,c in enumerate(which):
                a=slice(2*j,2*j+2)
                for d in range(3):
                    vec=eps*np.eye(3)[d]
                    B[a,d]=(project(xyz[i]+vec,R[c],C[c],f[c],pp[c])-project(xyz[i]-vec,R[c],C[c],f[c],pp[c]))/(2*eps)
                    A[a,7*j+d]=(project(xyz[i],cv2.Rodrigues(vec)[0]@R[c],C[c],f[c],pp[c])-
                                  project(xyz[i],cv2.Rodrigues(-vec)[0]@R[c],C[c],f[c],pp[c]))/(2*eps)
                    A[a,7*j+3+d]=(project(xyz[i],R[c],C[c]+vec,f[c],pp[c])-
                                    project(xyz[i],R[c],C[c]-vec,f[c],pp[c]))/(2*eps)
                A[a,7*j+6]=(project(xyz[i],R[c],C[c],f[c]*np.exp(eps),pp[c])-
                             project(xyz[i],R[c],C[c],f[c]*np.exp(-eps),pp[c]))/(2*eps)
            pars=(7*np.array(which)[:,None]+np.arange(7)).ravel()
            eig,U=np.linalg.eigh(S[np.ix_(pars,pars)])
            AL=A@(U*np.sqrt(np.maximum(eig,0)))
            white=np.sqrt(row[good].ravel())[:,None]
            augmented=np.column_stack((B,AL))/white
            prior=np.ones(3+len(pars))
            prior[:3]=1e-6
            inverse=np.linalg.inv(augmented.T@augmented+np.diag(prior))
            replica=inverse[:3,:3]
            conditional=np.linalg.inv((B/white).T@(B/white)+1e-6*np.eye(3))
            for a,b in ((replica,cov[i]),(conditional,base[i])):
                diff=np.linalg.norm(a-b)/np.linalg.norm(b)
                maximum=max(maximum,float(diff))
                if diff>2e-5:
                    raise ValueError(f"Finite difference replay mismatch: {diff}")
            count+=1
    record=dict(frame=frame,checked_covariances=count,masters=len(ids),
                largest_relative_error=maximum,all_voxels_unique=True,all_full_covariances_positive=True)
    path=out/"covariance_verification.json"
    if path.exists():
        if json.loads(path.read_bytes())!=record:
            raise ValueError("Changed independent verification; previous record retained.")
    else:
        path.write_text(json.dumps(record,indent=2))
    print(record)


if __name__=="__main__":
    verify()
