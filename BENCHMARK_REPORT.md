# Multinex Edge Deployment Benchmark Report (CPU ONNX Runtime)

> 測試環境：本機 Windows x64 CPU (`CPUExecutionProvider`)，每個解析度暖機 1 次後連測 10 幀取平均。

## 1. 模型大小與計算圖規模比較

| 模型版本 | ONNX 檔案大小 | 計算圖節點數 (Nodes) | 160×128 | 256×192 | 320×256 | 512×384 |
|---|---:|---:|---:|---:|---:|---:|
| **Multinex Nano (0.7K params)** | 28.6 KB | 127 | 2.8 ms (354.4 FPS) | 6.5 ms (153.2 FPS) | 11.8 ms (84.6 FPS) | 34.3 ms (29.2 FPS) |
| **Multinex Standard Official (44.6K params)** | 398.2 KB | 867 | 134.8 ms (7.4 FPS) | 511.7 ms (2.0 FPS) | 506.3 ms (2.0 FPS) | 1405.5 ms (0.7 FPS) |
| **Multinex Standard Ours v3 (44.6K params)** | 398.2 KB | 867 | 154.1 ms (6.5 FPS) | 416.8 ms (2.4 FPS) | 679.4 ms (1.5 FPS) | 1639.7 ms (0.6 FPS) |

## 2. 兩階段邊緣部署核心工程洞見（給 12/18 簡報 & 12/30 IEEE 報告）

- **為什麼「44.6K 參數的 Standard」在手機瀏覽器仍然偏慢？**
  Multinex Standard 雖然權重極小（398.2 KB），但為了保留完整細節而**不在網路內部做空間下採樣**，且含有 867 個計算圖節點（包含大量 `LayerNormalization` 與全解析度特徵拼接）。在無獨立 GPU 或退回 CPU 的邊緣瀏覽器環境下，推論瓶頸在**記憶體頻寬與全解析度特徵圖運算量（FLOPs）**而非參數量。
- **Nano (0.7K) vs. Standard (44.6K) 實測加速比**：
  - `160×128`：Nano **2.8 ms** vs. Standard **134.8 ms**（加速 **47.8×**）
  - `256×192`：Nano **6.5 ms** vs. Standard **511.7 ms**（加速 **78.4×**）
  - `320×256`：Nano **11.8 ms** vs. Standard **506.3 ms**（加速 **42.8×**）
  - `512×384`：Nano **34.3 ms** vs. Standard **1405.5 ms**（加速 **41.0×**）
- **兩階段邊緣部署策略（Two-Stage Preview-and-Refine）**：
  結合兩者優勢——即時鏡頭取景預覽採用 **Nano (0.7K) + Gain-EMA 防閃爍** 達成高 FPS 流暢取景；按下快門或單張檢視時，再由我們微調後的 **Standard (44.6K)** 於本機做高解析度精修（`384×288` / `512×384`），兼顧即時互動性與畫質／偵測表現。
