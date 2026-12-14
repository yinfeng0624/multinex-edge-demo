"""Export Multinex (.pth) weights to browser-compatible ONNX models and verify outputs."""

import argparse
from pathlib import Path
import numpy as np
import torch
import onnx
import onnxruntime as ort

from multinex_standalone import load_multinex


def export_and_verify(ckpt_path: Path, out_path: Path, opset: int = 17) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = load_multinex(weight_path=str(ckpt_path), device="cpu")
    model.eval()

    dummy = torch.rand(1, 3, 256, 256, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch", 2: "height", 3: "width"},
        },
        dynamo=False,
    )

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    for h, w in [(256, 256), (256, 320)]:
        test_in = torch.rand(1, 3, h, w, dtype=torch.float32)
        with torch.no_grad():
            pt_out = model(test_in).numpy()
        ort_out = sess.run(["output"], {"input": test_in.numpy()})[0]
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        assert max_diff < 1e-4, f"Mismatch at {h}x{w}: max_diff={max_diff}"

    size_kb = out_path.stat().st_size / 1024.0
    print(f"[OK] {ckpt_path.name} -> {out_path} ({size_kb:.1f} KB, opset={opset}, verified 256x256 & 256x320)")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Export Multinex .pth to ONNX for Web Demo")
    parser.add_argument("--ckpt", type=Path, help="Path to .pth checkpoint")
    parser.add_argument("--out", type=Path, help="Output .onnx path")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    args = parser.parse_args()

    if args.ckpt and args.out:
        export_and_verify(args.ckpt, args.out, opset=args.opset)
        return

    default_jobs = [
        (root / "weights" / "Multinex_LOL-v1.pth", root / "models" / "official.onnx"),
        (root / "weights" / "ours_det_v3.pth", root / "models" / "ours_det_v3.onnx"),
    ]
    visual_pth = root / "weights" / "ours_visual.pth"
    if visual_pth.exists():
        default_jobs.append((visual_pth, root / "models" / "ours_visual.onnx"))

    for ckpt, out in default_jobs:
        if ckpt.exists():
            export_and_verify(ckpt, out, opset=args.opset)
        else:
            print(f"[SKIP] Missing {ckpt}")


if __name__ == "__main__":
    main()
