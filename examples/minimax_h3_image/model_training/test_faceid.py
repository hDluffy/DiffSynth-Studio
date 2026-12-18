"""Validate FaceID detection, alignment and embedding on an image pair.

Saves annotated images, 112x112 aligned crops, embeddings and a JSON report.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from diffsynth.extensions.faceid.arcface import load_arcface, identity_embedding, file_sha256
from diffsynth.extensions.faceid.alignment import estimate_alignment, align_faces


def detect(detector, image, threshold, min_face_size):
    rgb = np.asarray(image.convert("RGB")).copy()
    boxes, points = detector.detect(rgb[:, :, ::-1].copy(), max_num=0)
    result = {"num_faces": 0, "box": None, "score": None, "matrix": None, "embedding": None}
    if points is None or len(boxes) != 1:
        return rgb, result
    box = boxes[0]
    size = min(float(box[2] - box[0]), float(box[3] - box[1]))
    result.update(num_faces=int(len(boxes)), box=[float(x) for x in box[:4]], score=float(box[4]), face_size=size)
    if size < min_face_size or float(box[4]) < threshold:
        return rgb, result
    matrix = estimate_alignment(points[0]).unsqueeze(0)
    result["matrix"] = matrix.tolist()
    return rgb, result


def save_annotated(rgb, info, path):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    if info["box"] is not None:
        x0, y0, x1, y1 = info["box"]
        draw.rectangle((x0, y0, x1, y1), outline=(255, 0, 0), width=max(2, image.width // 300))
        draw.text((x0, max(0, y0 - 18)), f"score={info['score']:.3f}", fill=(255, 0, 0))
    image.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="data/myset/src/ss_1.png")
    parser.add_argument("--target", default="data/myset/res/ss_1.jpg")
    parser.add_argument("--faceid_weights", default="models/arcface/backbone.pth")
    parser.add_argument("--detector", default="models/scrfd/det_10g.onnx")
    parser.add_argument("--output", default="models/train/faceid-test")
    parser.add_argument("--det_threshold", type=float, default=0.6)
    parser.add_argument("--min_face_size", type=int, default=48)
    args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    from insightface.model_zoo import get_model
    detector = get_model(args.detector, providers=["CPUExecutionProvider"])
    detector.prepare(ctx_id=-1, input_size=(640, 640), det_thresh=args.det_threshold)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    teacher = load_arcface(args.faceid_weights, device)
    images = {"reference": Image.open(args.reference).convert("RGB"), "target": Image.open(args.target).convert("RGB")}
    report = {"reference": args.reference, "target": args.target, "device": device,
              "arcface_sha256": file_sha256(args.faceid_weights), "detector": args.detector, "passed": True}
    tensors = {}
    for name, image in images.items():
        rgb, info = detect(detector, image, args.det_threshold, args.min_face_size)
        save_annotated(rgb, info, out / f"{name}_detected.jpg")
        if info["matrix"] is None:
            report["passed"] = False
            report[name] = info
            continue
        matrix = torch.tensor(info["matrix"], dtype=torch.float32, device=device)
        pixels = torch.from_numpy(rgb).permute(2, 0, 1).float().div(127.5).sub(1).unsqueeze(0).to(device)
        crop = align_faces(pixels, matrix)
        tensors[name] = crop
        crop_image = ((crop[0].detach().cpu().clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).numpy()
        Image.fromarray(crop_image).save(out / f"{name}_aligned_112.png")
        with torch.no_grad():
            emb = identity_embedding(teacher, crop)[0].detach().cpu()
        info["embedding_norm"] = float(emb.norm())
        info["embedding"] = emb.tolist()
        report[name] = info
    if "reference" in tensors and "target" in tensors:
        with torch.no_grad():
            ref = identity_embedding(teacher, tensors["reference"])
            tgt = identity_embedding(teacher, tensors["target"])
            cosine = float((ref * tgt).sum().item())
        report["cosine_similarity"] = cosine
        report["passed"] = report["passed"] and cosine >= 0.2
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: report[k] for k in ("passed", "cosine_similarity") if k in report}, indent=2))
    print(f"Saved FaceID test artifacts to: {out}")
    raise SystemExit(0 if report["passed"] else 2)

if __name__ == "__main__":
    main()
