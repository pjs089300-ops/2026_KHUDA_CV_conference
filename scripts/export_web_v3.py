"""새 앱(pick/)의 가린 비교에 쓰는 팀원 모델 v3 를 브라우저용으로 바꾼다.

    pip install torch transformers onnx onnxruntime
    python scripts/export_web_v3.py        # pick/app/ai/ 만들기

pick/app/ai/ 는 만든 사람의 허락을 받아 커밋한다. 폴더가 없으면 앱은 비교 없이 돈다.
입력은 0~1 RGB 224x224, 출력 e 는 사진 한 장의 점수. 좌우로 뒤집은 사진과의 평균은 앱이 낸다.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_web import test_image  # noqa: E402
from export_web_b import LOCAL, ROOT, pack  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, default=LOCAL / "yaw-guide-v3", help="팀원 모델 v3 저장소 (읽기만 함)")
    ap.add_argument("--detector", type=Path, default=LOCAL / "yaw-models/blaze_face_short_range.tflite")
    ap.add_argument("--out", type=Path, default=ROOT / "pick/app/ai")
    a = ap.parse_args()
    import torch

    sys.path.insert(0, str(a.src))
    from shared.model.siamese_ranker import YawSiameseRanker

    ranker = YawSiameseRanker.load_artifact(a.src / "artifacts/runs/v3")
    vit = ranker.backbone.vision_model
    vit.set_attn_implementation("eager")
    # 224 크기에 맞춘 위치 값은 늘 같으므로 미리 계산해 넣는다
    with torch.no_grad():
        pos = vit.embeddings.interpolate_pos_encoding(torch.zeros(1, 257, vit.config.hidden_size), 224, 224)
    vit.embeddings.interpolate_pos_encoding = lambda *_: pos

    class Score(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.r = ranker

        def forward(self, x):
            return self.r.head(self.r.backbone.encode_images(x)).squeeze(-1)

    model = Score().eval()
    sess = pack(model, a.out, "v3")
    x = test_image().transpose(2, 0, 1)[None].astype(np.float32) / 255
    with torch.no_grad():
        print("시험 그림 점수: 원본", float(model(torch.from_numpy(x))[0]), "int8", float(sess.run(None, {"x": x})[0][0]))
    json.dump({"check": float(sess.run(None, {"x": x})[0][0])}, open(a.out / "v3.json", "w"))
    shutil.copyfile(a.detector, a.out / "blaze_face_short_range.tflite")
    for f in ("ort.webgpu.min.mjs", "ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.wasm", "LICENSE.onnxruntime"):
        shutil.copyfile(ROOT / "web/lib" / f, a.out / f)


if __name__ == "__main__":
    main()
