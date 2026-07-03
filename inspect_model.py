"""Inspect YOLO11 ONNX model and run test inference. Saves results to inspect_output.txt."""
import sys
from pathlib import Path

OUT = Path(__file__).parent / "inspect_output.txt"
lines = []

def log(msg):
    print(msg)
    lines.append(str(msg))

try:
    import onnx
    m = onnx.load("best.onnx")
    log("=== ONNX Model Info ===")
    for inp in m.graph.input:
        shape = [d.dim_value if d.dim_value else d.dim_param for d in inp.type.tensor_type.shape.dim]
        log(f"  Input  {inp.name}: {shape}")
    for out in m.graph.output:
        shape = [d.dim_value if d.dim_value else d.dim_param for d in out.type.tensor_type.shape.dim]
        log(f"  Output {out.name}: {shape}")
except Exception as e:
    log(f"onnx package error: {e}")

log("\n=== ONNX Runtime Inference ===")
import onnxruntime as ort
import numpy as np
from PIL import Image

sess = ort.InferenceSession("best.onnx", providers=["CPUExecutionProvider"])
for inp in sess.get_inputs():
    log(f"  Input  {inp.name}: shape={inp.shape}, type={inp.type}")
for out in sess.get_outputs():
    log(f"  Output {out.name}: shape={out.shape}, type={out.type}")

img = Image.open("test.PNG").convert("RGB")
orig_w, orig_h = img.size
log(f"\nImage size: {orig_w}x{orig_h}")

imgsz = 320
scale = min(imgsz / orig_w, imgsz / orig_h)
new_w, new_h = int(orig_w * scale), int(orig_h * scale)
resized = img.resize((new_w, new_h), Image.BILINEAR)
canvas = Image.new("RGB", (imgsz, imgsz), (114, 114, 114))
pad_x = (imgsz - new_w) // 2
pad_y = (imgsz - new_h) // 2
canvas.paste(resized, (pad_x, pad_y))

arr = np.array(canvas, dtype=np.float32) / 255.0
arr = arr.transpose(2, 0, 1)[np.newaxis, ...]

input_name = sess.get_inputs()[0].name
outputs = sess.run(None, {input_name: arr})
for i, out in enumerate(outputs):
    flat = out.flatten()
    log(f"\nOutput[{i}] shape={out.shape}")
    log(f"  values: {flat}")
    if len(flat) >= 8:
        log("  Parsed as [x1,y1,x2,y2,conf,cls,kpt_x,kpt_y]:")
        log(f"    box=({flat[0]:.2f},{flat[1]:.2f})-({flat[2]:.2f},{flat[3]:.2f})")
        log(f"    conf={flat[4]:.4f}, cls={int(flat[5])}")
        log(f"    keypoint=({flat[6]:.2f},{flat[7]:.2f})")
        ox = (flat[6] - pad_x) / scale
        oy = (flat[7] - pad_y) / scale
        log(f"    keypoint in original image: ({ox:.2f},{oy:.2f})")

log("\n=== Ultralytics Comparison ===")
try:
    from ultralytics import YOLO
    model = YOLO("best.onnx", task="pose", verbose=False)
    results = model.predict("test.PNG", conf=0.1, max_det=1, device="cpu", verbose=False)
    r = results[0]
    if r.boxes is not None and len(r.boxes):
        log(f"boxes.xyxy: {r.boxes.xyxy.cpu().numpy()}")
        log(f"boxes.conf: {r.boxes.conf.cpu().numpy()}")
    if r.keypoints is not None:
        log(f"keypoints.xy: {r.keypoints.xy.cpu().numpy()}")
except Exception as e:
    log(f"ultralytics error: {e}")

OUT.write_text("\n".join(lines), encoding="utf-8")
log(f"\nSaved to {OUT}")
