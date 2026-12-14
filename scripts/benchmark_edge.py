"""Benchmark Multinex Nano (0.7K) vs Standard (44.6K) ONNX models across resolutions on CPU."""

import time
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort


RESOLUTIONS = [(160, 128), (256, 192), (320, 256), (512, 384)]
RUNS = 10


def bench_model(onnx_path: Path, label: str) -> dict:
    model = onnx.load(str(onnx_path))
    node_count = len(model.graph.node)
    size_kb = onnx_path.stat().st_size / 1024.0

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    results = []
    for w, h in RESOLUTIONS:
        x = np.random.rand(1, 3, h, w).astype(np.float32)
        sess.run(["output"], {"input": x})  # warmup
        t0 = time.perf_counter()
        for _ in range(RUNS):
            sess.run(["output"], {"input": x})
        avg_ms = (time.perf_counter() - t0) * 1000.0 / RUNS
        fps = 1000.0 / avg_ms
        results.append((w, h, avg_ms, fps))
    return {
        "label": label,
        "file": onnx_path.name,
        "size_kb": size_kb,
        "nodes": node_count,
        "results": results,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    models = [
        (root / "models" / "nano_official.onnx", "Multinex Nano (0.7K params)"),
        (root / "models" / "official.onnx", "Multinex Standard Official (44.6K params)"),
        (root / "models" / "ours_det_v3.onnx", "Multinex Standard Ours v3 (44.6K params)"),
    ]

    rows = [bench_model(p, lbl) for p, lbl in models if p.exists()]

    lines = [
        "# Multinex Edge Deployment Benchmark Report (CPU ONNX Runtime)",
        "",
        f"> 測試環境：本機 Windows x64 CPU (`CPUExecutionProvider`)，每個解析度暖機 1 次後連測 {RUNS} 幀取平均。",
        "",
        "## 1. 模型大小與計算圖規模比較",
        "",
        "| 模型版本 | ONNX 檔案大小 | 計算圖節點數 (Nodes) | 160×128 | 256×192 | 320×256 | 512×384 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for r in rows:
        cells = " | ".join(f"{ms:.1f} ms ({fps:.1f} FPS)" for _, _, ms, fps in r["results"])
        lines.append(
            f"| **{r['label']}** | {r['size_kb']:.1f} KB | {r['nodes']} | {cells} |"
        )

    if len(rows) >= 2:
        nano_res = {f"{w}x{h}": ms for w, h, ms, _ in rows[0]["results"]}
        std_res = {f"{w}x{h}": ms for w, h, ms, _ in rows[1]["results"]}
        lines += [
            "",
            "## 2. 兩階段邊緣部署核心工程洞見（給 12/18 簡報 & 12/30 IEEE 報告）",
            "",
            "- **為什麼「44.6K 參數的 Standard」在手機瀏覽器仍然偏慢？**",
            f"  Multinex Standard 雖然權重極小（{rows[1]['size_kb']:.1f} KB），但為了保留完整細節而**不在網路內部做空間下採樣**，且含有 {rows[1]['nodes']} 個計算圖節點（包含大量 `LayerNormalization` 與全解析度特徵拼接）。在無獨立 GPU 或退回 CPU 的邊緣瀏覽器環境下，推論瓶頸在**記憶體頻寬與全解析度特徵圖運算量（FLOPs）**而非參數量。",
            f"- **Nano (0.7K) vs. Standard (44.6K) 實測加速比**：",
            f"  - `160×128`：Nano **{nano_res['160x128']:.1f} ms** vs. Standard **{std_res['160x128']:.1f} ms**（加速 **{std_res['160x128']/nano_res['160x128']:.1f}×**）",
            f"  - `256×192`：Nano **{nano_res['256x192']:.1f} ms** vs. Standard **{std_res['256x192']:.1f} ms**（加速 **{std_res['256x192']/nano_res['256x192']:.1f}×**）",
            f"  - `320×256`：Nano **{nano_res['320x256']:.1f} ms** vs. Standard **{std_res['320x256']:.1f} ms**（加速 **{std_res['320x256']/nano_res['320x256']:.1f}×**）",
            f"  - `512×384`：Nano **{nano_res['512x384']:.1f} ms** vs. Standard **{std_res['512x384']:.1f} ms**（加速 **{std_res['512x384']/nano_res['512x384']:.1f}×**）",
            "- **兩階段邊緣部署策略（Two-Stage Preview-and-Refine）**：",
            "  結合兩者優勢——即時鏡頭取景預覽採用 **Nano (0.7K) + Gain-EMA 防閃爍** 達成高 FPS 流暢取景；按下快門或單張檢視時，再由我們微調後的 **Standard (44.6K)** 於本機做高解析度精修（`384×288` / `512×384`），兼顧即時互動性與畫質／偵測表現。",
        ]

    out_md = root / "BENCHMARK_REPORT.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
