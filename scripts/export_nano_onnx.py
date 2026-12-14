"""Export MultinexNano (.pth) to browser-compatible ONNX and verify outputs."""

from pathlib import Path
import numpy as np
import torch
import onnx
import onnxruntime as ort

from multinex_nano_standalone import load_multinex_nano


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ckpt_path = root / "weights" / "Multinex-Nano_LOL-v1.pth"
    out_path = root / "models" / "nano_official.onnx"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = load_multinex_nano(weight_path=str(ckpt_path), device="cpu")
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    dummy = torch.rand(1, 3, 256, 256, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        export_params=True,
        opset_version=17,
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
    print(f"[OK] {ckpt_path.name} -> {out_path.name} | params={n_params} | {size_kb:.1f} KB | verified 256x256 & 256x320")


if __name__ == "__main__":
    main()
