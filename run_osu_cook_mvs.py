"""Spyder F5: run the pinned OSU dense matcher on frame zero; never replace a completed run."""

import json
import os
import shutil
import subprocess
import sys

from prepare_osu_cook_reference import DATA, FRAME, REVISION, ROOT, SOURCE, main as prepare, output_directory


def main(frame=FRAME):
    prepare(frame)
    out = output_directory(frame)
    runtime = out / "osu_runtime"
    dense = out / "dense"
    receipt = out / "mvs_complete.json"
    if receipt.exists():
        print("Retained dense result:", dense)
        return
    if dense.exists():
        raise FileExistsError(f"Partial run preserved: {dense}")
    commit = subprocess.check_output(["git","rev-parse","HEAD"],cwd=SOURCE,text=True).strip()
    if commit != REVISION:
        raise ValueError("Different OSU source revision.")
    if subprocess.check_output(["git","status","--porcelain","--","scripts"],cwd=SOURCE):
        raise ValueError("Expected unmodified OSU scripts.")
    # Isolated local copy; no remote checkout or shell/network needed at run time.
    shutil.copytree(SOURCE/"scripts",runtime/"scripts",ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run(["git","init","-q"],cwd=runtime,check=True)
    patch = str(ROOT / "osu_export_observations.patch")
    subprocess.run(["git","apply","--unidiff-zero",patch],cwd=runtime,check=True)
    args = [sys.executable,str(runtime/"scripts/run_mvs_pipeline.py"),"--scene",str(out/"sparse"),
            "--images",str(DATA/"images"),"--out",str(dense),"--workers","2"]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               OPENCV_FOR_THREADS_NUM="1", MKL_NUM_THREADS="1")
    with (out/"mvs_console.log").open("x",encoding="utf-8") as f:
        subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
    if not (dense/"fused_all_cov.npz").is_file() or not list(dense.glob("*_observations.npz")):
        raise RuntimeError("No dense observations with uncertainty.")
    receipt.write_text(json.dumps(dict(commit=commit,command=args),indent=2))
    print("Computed dense cloud:",dense)


if __name__=="__main__":
    main()
