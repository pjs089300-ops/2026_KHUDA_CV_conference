"""파이프라인 B(팀원 모델)의 웹용 모델 파일과 대조 정답 만들기.

    pip install torch transformers onnx onnxruntime mediapipe opencv-python pydantic
    python scripts/export_web_b.py                                   # web/model_b/ 만들기
    python scripts/export_web_b.py --ref-data <BIWI data> --ref-out <폴더>   # check_b.html 의 정답 만들기

팀원 모델 저장소에는 라이선스가 없어서 web/model_b/ 는 커밋하지 않는다.
정답 파일에는 얼굴 사진이 들어가므로 저장소 밖 폴더에 둔다.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_web import BLOCK, CHUNK, test_image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "model_b"
LOCAL = Path.home() / "khuda-local"


def pack(model, out: Path, name: str):
    """이미지 모델 → <name>_graph.onnx + <name>_weights.json + <name>_weights_*.bin. 줄인 가중치로 도는 세션을 돌려준다.

    export_web.py 와 같은 방식: 큰 행렬은 64개 묶음별 int8, 나머지 큰 값은 float32
    """
    import onnx
    import onnxruntime as ort
    import torch
    from onnx import numpy_helper as nh

    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        raw, basic, quant = (f"{td}/{n}.onnx" for n in ("raw", "basic", "quant"))
        torch.onnx.export(model, torch.rand(2, 3, 224, 224), raw, input_names=["x"], output_names=["e"],
                          dynamic_axes={"x": {0: "n"}, "e": {0: "n"}}, opset_version=17, dynamo=False)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = basic
        ort.InferenceSession(raw, so, providers=["CPUExecutionProvider"])

        g = onnx.load(basic)
        full = onnx.ModelProto()
        full.CopyFrom(g)
        buf, tensors, ext, dense, foff = bytearray(), [], [], [], 0
        for init in g.graph.initializer:
            a = nh.to_array(init)
            if a.dtype != np.float32 or a.size < 2048:
                ext.append(init)
                dense.append(init)
                continue
            rec = {"name": init.name, "off": len(buf), "foff": foff, "size": int(a.size)}
            if a.ndim == 1:
                rec["type"] = "f32"
                buf += a.astype("<f4").tobytes()
            else:
                rec["type"] = "i8"
                f = a.reshape(-1, BLOCK)
                s = np.maximum(np.abs(f).max(1, keepdims=True) / 127, 1e-12).astype("<f4")
                w = np.clip(np.rint(f / s), -127, 127).astype(np.int8)
                buf += s.tobytes() + w.tobytes()
                a = (w * s).astype(np.float32).reshape(a.shape)
            tensors.append(rec)
            t = onnx.TensorProto(name=init.name, data_type=onnx.TensorProto.FLOAT, dims=a.shape,
                                 data_location=onnx.TensorProto.EXTERNAL)
            for k, v in (("location", "weights.f32"), ("offset", foff), ("length", a.size * 4)):
                t.external_data.add(key=k, value=str(v))
            ext.append(t)
            dense.append(nh.from_array(a, init.name))
            foff += a.size * 4
        for m, inits in ((g, ext), (full, dense)):
            del m.graph.initializer[:]
            m.graph.initializer.extend(inits)
        (out / f"{name}_graph.onnx").write_bytes(g.SerializeToString())
        onnx.save(full, quant)
        sess = ort.InferenceSession(Path(quant).read_bytes(), providers=["CPUExecutionProvider"])

    for p in out.glob(f"{name}_weights_*.bin"):
        p.unlink()
    parts = []
    for i in range(0, len(buf), CHUNK):
        parts.append(f"{name}_weights_{i // CHUNK}.bin")
        (out / parts[-1]).write_bytes(buf[i:i + CHUNK])
    json.dump({"parts": parts, "bytes": len(buf), "float_bytes": foff, "tensors": tensors},
              open(out / f"{name}_weights.json", "w"))
    print(f"저장 {out}  가중치 {len(buf) / 1e6:.0f}MB")
    return sess


def export_model(args):
    import torch
    from transformers import SiglipVisionModel

    class Encoder(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(pixel_values=x).pooler_output

    cfg = json.loads((args.src / "artifacts/runs/v1/config.json").read_text(encoding="utf-8"))
    model = Encoder(SiglipVisionModel.from_pretrained(cfg["backbone_id"], attn_implementation="eager")).eval()
    sess = pack(model, OUT, "siglip")
    x = test_image().transpose(2, 0, 1)[None].astype(np.float32) / 255 * 2 - 1
    check = sess.run(None, {"x": x})[0][0]
    check /= np.linalg.norm(check)
    with torch.no_grad():
        orig = model(torch.from_numpy(x))[0].numpy()
    print(f"int8 임베딩 코사인(시험 그림) {float(check @ orig / np.linalg.norm(orig)):.5f}")
    json.dump({"check": [round(float(v), 7) for v in check]}, open(OUT / "meta.json", "w"))

    for name, src in (("v1", args.src / "artifacts/runs/v1"), ("human", args.human)):
        s = torch.load(src / "weights.pt", map_location="cpu", weights_only=True)["head"]
        r = lambda k: [float(v) for v in s[k].numpy().ravel()]  # noqa: E731
        json.dump({"ln_w": r("0.weight"), "ln_b": r("0.bias"), "w1": r("1.weight"), "b1": r("1.bias"),
                   "w2": r("4.weight"), "b2": r("4.bias")}, open(OUT / f"head_{name}.json", "w"))
    shutil.copyfile(args.detector, OUT / "blaze_face_short_range.tflite")


def biwi_yaw(path: Path) -> tuple[float, float]:
    """BIWI 자세 파일 → (yaw, pitch). yaw 양수 = 왼얼 (우리 규칙, eval_pose_biwi.py 와 같음)."""
    R = np.loadtxt(path.with_name(path.name.replace("_rgb.png", "_pose.txt")))[:3]
    return (float(np.degrees(np.arcsin(-np.clip(R[2, 0], -1, 1)))),
            float(np.degrees(np.arctan2(R[2, 1], R[2, 2]))))


def reference(args):
    """원본 코드 그대로 자르기 → 임베딩 → 각도별 점수 → 판정. 입력 각도만 부호를 바꿔 넣는다."""
    import cv2
    import torch

    sys.path.insert(0, str(args.src))
    from shared.features.face_crop import MediaPipeTasksFaceDetector, crop_square_with_padding
    from shared.model.siamese_ranker import SigLIPBackbone, YawSiameseRanker, rgb_numpy_batch_to_tensor
    from shared.schemas.api_v1 import CanonicalConfig
    from shared.scoring import build_yaw_grid, smooth_and_decide

    canon = CanonicalConfig.model_validate_json((args.src / "configs/canonical_v1.json").read_text(encoding="utf-8"))
    detector = MediaPipeTasksFaceDetector(args.detector)
    backbone = SigLIPBackbone()
    heads = {n: YawSiameseRanker.load_artifact(p, backbone=backbone, load_backbone=False)
             for n, p in (("v1", args.src / "artifacts/runs/v1"), ("human", args.human))}

    def raw_diff(yaws, scores):
        """scoring.py 안의 좌우 최고점 차이(정규화 전). 경계 사례를 가리는 데만 쓴다."""
        grid = build_yaw_grid(canon)
        w = np.exp(-0.5 * ((grid[:, None] - np.array(yaws)[None]) / canon.gaussian_sigma_deg) ** 2)
        sm = (w @ np.array(scores)) / np.maximum(w.sum(1), 1e-12)
        obs = (grid >= min(yaws) - 1e-6) & (grid <= max(yaws) + 1e-6)
        return float(abs(sm[obs & (grid <= -5)].max() - sm[obs & (grid >= 5)].max()))

    args.ref_out.mkdir(parents=True, exist_ok=True)
    targets = np.array([-28, -21, -14, -7, 0, 7, 14, 21, 28], float)  # 우리 부호
    cases = []
    for sub in sorted(p for p in args.ref_data.iterdir() if p.is_dir()):
        if len(cases) == args.cases:
            break
        poses = {f: biwi_yaw(f) for f in sorted(sub.glob("*_rgb.png"))}
        frames = []
        for t in targets:
            near = [f for f, (y, p) in poses.items() if abs(y - t) < 3 and abs(p) < 15]
            if not near:
                continue
            f = min(near, key=lambda f: abs(poses[f][0] - t) + abs(poses[f][1]) * 0.2)
            rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
            box = detector.detect_largest_face(rgb)
            if box is None:
                continue
            crop = crop_square_with_padding(rgb, box, canon.crop_margin, canon.image_size)
            name = f"{sub.name}_{f.name}"
            shutil.copyfile(f, args.ref_out / name)
            (args.ref_out / f"{name}.crop").write_bytes(crop.tobytes())
            frames.append({"file": name, "yaw": poses[f][0], "box": [box.x, box.y, box.w, box.h], "_crop": crop})
        if len(frames) < 7:
            continue
        crops = [fr.pop("_crop") for fr in frames]
        with torch.no_grad():
            x = rgb_numpy_batch_to_tensor(crops, torch.device("cpu"))
            emb = backbone.encode_images(x)
            flipped = backbone.encode_images(torch.flip(x, dims=[-1]))
            theirs = torch.tensor([-fr["yaw"] for fr in frames], dtype=torch.float32)
            case = {"name": sub.name, "frames": frames, "heads": {}}
            for i, fr in enumerate(frames):
                fr["emb"] = [round(float(v), 6) for v in emb[i]]
                fr["embFlip"] = [round(float(v), 6) for v in flipped[i]]
            for n, m in heads.items():
                scores = m.score_embeddings(emb, flipped, theirs).tolist()
                res = smooth_and_decide(theirs.tolist(), scores, canon)
                case["heads"][n] = {
                    "scores": scores,
                    "side": None if res.better_side == "symmetric" else res.better_side,
                    "bestYaw": -res.optimal_yaw_deg + 0.0,
                    "margin": res.side_margin,
                    "rawDiff": raw_diff(theirs.tolist(), scores),
                }
        cases.append(case)
        print(f"  {sub.name}: {len(frames)}장", {n: (h["side"], h["bestYaw"]) for n, h in case["heads"].items()},
              flush=True)
    json.dump({"cases": cases}, open(args.ref_out / "ref.json", "w"))
    print(f"저장 {args.ref_out}  {len(cases)}명 {sum(len(c['frames']) for c in cases)}장")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, default=LOCAL / "yaw-guide", help="팀원 모델 저장소 (읽기만 함)")
    ap.add_argument("--human", type=Path, default=LOCAL / "yaw-models/human_v1", help="사람 평점으로 다시 학습한 헤드")
    ap.add_argument("--detector", type=Path, default=LOCAL / "yaw-models/blaze_face_short_range.tflite")
    ap.add_argument("--ref-data", type=Path, help="BIWI data 폴더. 주면 정답만 만든다")
    ap.add_argument("--ref-out", type=Path, help="정답 저장 폴더 (저장소 밖)")
    ap.add_argument("--cases", type=int, default=12)
    args = ap.parse_args()
    if args.ref_data:
        if not args.ref_out or ROOT in args.ref_out.resolve().parents:
            ap.error("--ref-out 은 저장소 밖 폴더여야 합니다")
        reference(args)
    else:
        export_model(args)


if __name__ == "__main__":
    main()
