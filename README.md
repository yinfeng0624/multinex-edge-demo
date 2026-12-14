# Multinex Edge Web Demo（組員 D 完整專案）

純前端靜態網頁，使用 **ONNX Runtime Web** 直接在手機／電腦瀏覽器本機端執行 Multinex 低光增強（支援 **WebGPU / WebAssembly**），無需任何後端伺服器。

## 目錄結構

```text
memberD_web_demo/
├── index.html                  # 主網頁（手機 / 電腦響應式介面）
├── style.css                   # 深色介面樣式與左右拉桿樣式
├── app.js                      # ONNX Runtime Web 推論、Gain-EMA 防閃爍、FPS 監測
├── models/                     # 網頁載入的 ONNX 模型（每個約 200~300 KB）
│   ├── official.onnx           # 官方 Multinex_LOL-v1
│   ├── ours_det_v3.onnx        # 組員 B 偵測平衡版 (ours_det_v3)
│   └── ours_visual.onnx        # （收到組員 A 權重後放入或轉檔產生）
├── assets/                     # （選用）放入組員 C 的實拍暗景短片 demo_night.mp4
├── weights/                    # 原始 .pth 權重備份（轉完 ONNX 後可不上傳到 GitHub）
└── scripts/
    ├── multinex_standalone.py  # 獨立 Multinex Standard 模型定義
    └── export_onnx.py          # .pth 轉 .onnx 並驗證誤差的腳本
```

---

## 1. 收到組員 A 權重後怎麼轉檔？（`.pth` → `.onnx`）

如果組員 A 直接給你 `ours_visual.onnx`，只要放進 `models/ours_visual.onnx` 即可。  
如果組員 A 給你的是 `.pth`（例如 `ours_visual.pth`），放到 `weights/` 後執行：

```bash
python scripts/export_onnx.py --ckpt weights/ours_visual.pth --out models/ours_visual.onnx
```

腳本會自動檢查 ONNX 模型結構並比對 PyTorch 與 ONNX Runtime 的數值誤差（確保 `< 1e-4`）。

---

## 2. 影片／鏡頭「防閃爍」原理（已內建在 `app.js`）

對照組員 C 的 `memberC_video_demo.py`，網頁端在逐幀推論迴圈加入了免訓練的 **Gain-EMA（時序增益指數移動平均）**：

1. 計算當前幀逐像素增益：$G_t = \frac{\hat{I}_t}{I_t + 10^{-4}}$
2. 對增益場做指數移動平均：$G_{\text{smooth}, t} = \alpha \cdot G_t + (1 - \alpha) \cdot G_{\text{smooth}, t-1}$（預設 $\alpha = 0.75$）
3. 套回當前幀原圖：$\tilde{I}_t = \text{clamp}(I_t \cdot G_{\text{smooth}, t}, 0, 1)$

在網頁介面可直接開關或拖曳 $\alpha$ 滑桿比較效果。

---

## 3. 本機測試（電腦先測）

在 `memberD_web_demo/` 目錄下啟動靜態伺服器：

```bash
python -m http.server 8000
```

用瀏覽器打開 `http://localhost:8000` 即可測試（`localhost` 下瀏覽器允許開攝影機，也可用「模擬暗景影片」或上傳影片/圖片測試）。

---

## 4. 部署到 GitHub Pages（讓手機掃 QR Code 開後鏡頭）

> **注意**：手機瀏覽器規定只有 **HTTPS** 網址才能開啟後鏡頭（`getUserMedia`），所以一定要架在 GitHub Pages 上。

1. 到 GitHub 建立一個 **Public** Repository（例如 `multinex-edge-demo`）。
2. 將 `memberD_web_demo` 裡的 `index.html`、`style.css`、`app.js`、`models/`（以及若有 `assets/demo_night.mp4`）推到該 Repo 的 `main` 分支根目錄。
3. 進到 GitHub Repo 的 **Settings → Pages**：
   - **Source**：選擇 `Deploy from a branch`
   - **Branch**：選擇 `main` / `/ (root)` → 按 **Save**
4. 等約 1～2 分鐘，頁面會顯示你的 HTTPS 網址：  
   `https://<你的GitHub帳號>.github.io/multinex-edge-demo/`
5. 把這個網址轉成 QR Code 放進簡報，教授現場掃碼即可用手機實測！

---

## 5. 跨裝置效能實測表（報告用範本）

打開網頁點右下角 **「📋 複製目前實測數據」** 即可快速記錄並填入下表：

| 測試裝置 | 瀏覽器 / 後端 | 推論解析度 | 單幀延遲 (ms) | 即時 FPS | 備註 |
|---|---|---|---|---|---|
| 筆電 (PC / Mac) | Chrome (WebGPU / WASM) | 320 × 256 | | | |
| iPhone (iOS) | Safari | 320 × 256 | | | |
| Android 手機 | Chrome | 320 × 256 | | | |
