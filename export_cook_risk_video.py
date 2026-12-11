"""Spyder F5: synchronized source RGB and geometric risk, from the saved cook_spinach run."""

import csv
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from matplotlib import colormaps, get_data_path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from estimate_cook_center_sigma import original_cameras
from plot_cook_unreliability import CAMERA, RESULTS, TILE, frame_panels
from run_cook_osu_benchmark import DATA


ARM = "surface_adaptive"
SLOW_HOLD = 4
SLOW_CYCLES = 3
OUTPUT_ROOT = ROOT / "outputs"
PAD, GAP, TOP, FOOT = 20, 20, 78, 70


def compose_frame(rgb, risk, frame, timestamp):
    height, width = rgb.shape[:2]
    right = PAD + width + GAP
    canvas = Image.new("RGB", (right+width+PAD, TOP+height+FOOT), "#fafafa")
    draw = ImageDraw.Draw(canvas)
    fonts = Path(get_data_path())/"fonts/ttf"
    title = ImageFont.truetype(str(fonts/"DejaVuSans-Bold.ttf"), 24)
    label = ImageFont.truetype(str(fonts/"DejaVuSans.ttf"), 16)
    tick = ImageFont.truetype(str(fonts/"DejaVuSans.ttf"), 13)
    draw.text((PAD, 10), f"cook_spinach  /  camera {CAMERA:02d}  /  surface-constrained", font=label, fill="#35444b")
    draw.text((PAD, 40), "Source RGB", font=title, fill="#19252a")
    draw.text((right, 40), "GS risk map", font=title, fill="#19252a")
    canvas.paste(Image.fromarray(rgb), (PAD, TOP))
    cmap = colormaps["viridis"].copy()
    cmap.set_bad("#dedede")
    # Nearest resize expands each original 4x4 tile without interpolating missing data.
    pixels = cmap(np.ma.masked_invalid(risk)/100, bytes=True)[:, :, :3]
    panel = Image.fromarray(pixels).resize((width, height), Image.Resampling.NEAREST)
    canvas.paste(panel, (right, TOP))
    y = TOP+height
    draw.text((PAD, y+8), f"Frame {frame:02d} / 29     Source time {timestamp:.3f} s", font=label, fill="#19252a")
    draw.rectangle((PAD, y+36, PAD+14, y+50), fill="#dedede", outline="#858585")
    draw.text((PAD+22, y+34), "No projected centre", font=tick, fill="#35444b")
    draw.text((right, y+5), "Geometric risk score", font=label, fill="#19252a")
    ramp = cmap(np.linspace(0, 1, width), bytes=True)[None, :, :3]
    canvas.paste(Image.fromarray(np.repeat(ramp, 10, axis=0)), (right, y+29))
    for value in (0, 25, 50, 75, 100):
        x = right + round(value*(width-1)/100)
        anchor = "lt" if value == 0 else "rt" if value == 100 else "mt"
        draw.line((x, y+39, x, y+42), fill="#35444b")
        draw.text((x, y+45), str(value), font=tick, fill="#35444b", anchor=anchor)
    return np.asarray(canvas)


def encode_mp4(ffmpeg, path, frames, fps, hold, cycles):
    height, width = frames[0].shape[:2]
    args = [ffmpeg, "-hide_banner", "-loglevel", "error", "-n",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{width}x{height}",
            "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-preset", "fast", "-crf", "8", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        try:
            for _ in range(cycles):
                for frame in frames:
                    for _ in range(hold):
                        proc.stdin.write(memoryview(frame))
        finally:
            proc.stdin.close()
        status = proc.wait()
        if status:
            raise subprocess.CalledProcessError(status, args)


def verify_mp4(path, frames, image_size, fps, hold, cycles):
    width, height = image_size
    # Compare BOTH panels of EVERY decoded output frame against all 30 candidates.
    starts = (PAD, PAD+width+GAP)
    templates = []
    for x in starts:
        bank = [cv2.resize(cv2.cvtColor(im[TOP:TOP+height, x:x+width], cv2.COLOR_RGB2GRAY),
                           (240, 180), interpolation=cv2.INTER_AREA)
                for im in frames]
        bank = np.array(bank, dtype=np.float32)
        # H.264 RGB/YUV conversion can shift mean luma by about a grey level.
        templates.append(bank - bank.mean(axis=(1, 2), keepdims=True))
    cap = cv2.VideoCapture(str(path))
    count = 0
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-fps) > 1e-5:
            raise ValueError(f"Unreadable stream or unexpected frame rate: {path}")
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            expected = (count//hold) % len(frames)
            for x, bank in zip(starts, templates):
                panel = cv2.cvtColor(bgr[TOP:TOP+height, x:x+width], cv2.COLOR_BGR2GRAY)
                thumb = cv2.resize(panel, (240, 180), interpolation=cv2.INTER_AREA)
                error = np.abs(bank-(thumb.astype(np.float32)-thumb.mean())).mean(axis=(1, 2))
                if int(error.argmin()) != expected:
                    raise ValueError(f"Wrong panel at x={x}, output {count}, expected source {expected}")
            count += 1
    finally:
        cap.release()
    if count != len(frames)*hold*cycles:
        raise ValueError(f"Wrong decoded length: {path}, {count} frames.")
    return dict(decoded_frames=count, fps=fps, duration_s=count/fps, hold=hold, cycles=cycles)


def main():
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("FFmpeg with libx264 is required on PATH.")
    cameras, size = original_cameras()
    if sorted(cameras) != list(range(30)):
        raise ValueError("Expected the saved 30-frame cook_spinach sequence.")
    views = json.loads((DATA/"views_manifest.json").read_bytes())
    with (RESULTS/"cloud_hashes.csv").open(newline="") as f:
        hashes = {r["file"]: r["sha256"] for r in csv.DictReader(f)}
    frames, rows = [], []
    for i in range(30):
        camera = cameras[i][CAMERA-1]
        source = camera[-1]
        meta = views[source.name]
        if meta["frame_idx"] != i or meta["camera_id"] != CAMERA:
            raise ValueError(f"Source image/pose mismatch: {source}")
        las = RESULTS/ARM/f"frame_{i:02d}.las"
        digest = hashlib.sha256(las.read_bytes()).hexdigest()
        if digest != hashes[f"{ARM}/{las.name}"]:
            raise ValueError(f"Risk cloud differs from the scoring run: {las}")
        rgb, risk = frame_panels(i, camera, size, las.parent)
        if not np.isfinite(risk).any() or np.nanmin(risk)<0 or np.nanmax(risk)>100:
            raise ValueError(f"Invalid projected score map: {las}")
        frames.append(compose_frame(rgb, risk, i, meta["timestamp"]))
        rows.append(dict(frame=i, source=source.name, time_s=meta["timestamp"], las=las.name,
                         source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), las_sha256=digest))
    times = np.array([r["time_s"] for r in rows])
    fps = int(round(1/np.mean(np.diff(times))))
    np.testing.assert_allclose(times, np.arange(len(times))/fps, atol=1e-8, rtol=0)
    out = OUTPUT_ROOT / ("cook_risk_video_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True, exist_ok=False)
    streams = {}
    for name, hold, cycles in (("cook_spinach_risk_realtime.mp4", 1, 1),
                              ("cook_spinach_risk_slow.mp4", SLOW_HOLD, SLOW_CYCLES)):
        path = out/name
        encode_mp4(ffmpeg, path, frames, fps, hold, cycles)
        streams[name] = verify_mp4(path, frames, size, fps, hold, cycles)
        print("Verified both synchronized panels:", path, flush=True)
    thumbs = []
    for array in frames:
        thumb = Image.fromarray(array)
        thumb.thumbnail((810, 480), Image.Resampling.LANCZOS)
        thumbs.append(thumb)
    # GIF uses centiseconds; round cumulative times rather than each duration separately.
    edges = np.rint(np.arange(len(frames)+1)*SLOW_HOLD*100/fps).astype(int)
    delays = (np.diff(edges)*10).tolist()
    gif = out/"cook_spinach_risk_preview.gif"
    thumbs[0].save(gif, save_all=True, append_images=thumbs[1:], duration=delays, loop=0)
    with Image.open(gif) as saved:
        assert saved.n_frames == len(frames)
        for i, delay in enumerate(delays):
            saved.seek(i)
            assert saved.info["duration"] == delay
    report = dict(sequence="cook_spinach", variant=ARM, camera=CAMERA, input_fps=fps, tile_px=TILE,
                  score_range=[0,100], missing_colour="#dedede", streams=streams, sources=rows)
    (out/"risk_video_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(main())
