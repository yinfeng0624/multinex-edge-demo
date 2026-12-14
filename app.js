// Multinex Edge Web Demo (Member D)
// 100% client-side inference via ONNX Runtime Web + Gain-EMA anti-flicker

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
ort.env.wasm.numThreads = 1;

const MODEL_PATHS = {
  official: "models/official.onnx",
  ours_det_v3: "models/ours_det_v3.onnx",
  ours_visual: "models/ours_visual.onnx",
};

const MODEL_LABELS = {
  official: "Official (LOL-v1)",
  ours_det_v3: "Ours v3 增強",
  ours_visual: "Ours Visual (組員A)",
  custom: "Custom ONNX",
};

// DOM Elements
const statusPill = document.getElementById("statusPill");
const sideBySideView = document.getElementById("sideBySideView");
const rawCanvas = document.getElementById("rawCanvas");
const rawCtx = rawCanvas.getContext("2d");
const enhCanvas = document.getElementById("enhCanvas");
const enhCtx = enhCanvas.getContext("2d");
const displayCanvas = document.getElementById("displayCanvas");
const displayCtx = displayCanvas.getContext("2d");
const offscreenIn = document.getElementById("offscreenIn");
const offInCtx = offscreenIn.getContext("2d", { willReadFrequently: true });
const offscreenOut = document.getElementById("offscreenOut");
const offOutCtx = offscreenOut.getContext("2d");
const videoEl = document.getElementById("videoEl");
const emptyOverlay = document.getElementById("emptyOverlay");
const emptyOverlaySide = document.getElementById("emptyOverlaySide");
const afterLabel = document.getElementById("afterLabel");
const afterLabelSide = document.getElementById("afterLabelSide");
const viewBtns = document.querySelectorAll("#viewModeSelector .view-btn");

const viewerWrapper = document.getElementById("viewerWrapper");
const splitLine = document.getElementById("splitLine");

const metricLatency = document.getElementById("metricLatency");
const metricFps = document.getElementById("metricFps");
const metricBackend = document.getElementById("metricBackend");
const metricRes = document.getElementById("metricRes");
const deviceSummary = document.getElementById("deviceSummary");

const btnCamera = document.getElementById("btnCamera");
const btnFlipCam = document.getElementById("btnFlipCam");
const btnStop = document.getElementById("btnStop");
const btnDemoVideo = document.getElementById("btnDemoVideo");
const inputVideoFile = document.getElementById("inputVideoFile");
const inputImageFile = document.getElementById("inputImageFile");
const inputCustomOnnx = document.getElementById("inputCustomOnnx");
const resSelect = document.getElementById("resSelect");
const emaToggle = document.getElementById("emaToggle");
const emaAlphaSlider = document.getElementById("emaAlpha");
const emaAlphaVal = document.getElementById("emaAlphaVal");
const btnCopyBench = document.getElementById("btnCopyBench");
const modelBtns = document.querySelectorAll("#modelSelector .seg-btn");

// App State
let session = null;
let activeBackend = "--";
let currentModelKey = "ours_det_v3";
let viewMode = "side-by-side"; // "side-by-side" | "split"
let userPickedRes = false;
let inferW = 192;
let inferH = 160;
let splitRatio = 0.5;
let inputArr = null;
let outImgData = null;

let sourceMode = "none"; // "none" | "camera" | "video" | "synth" | "image"
let facingMode = "environment";
let mediaStream = null;
let staticImageEl = null;
let animFrameId = null;
let isInferring = false;

// Gain-EMA state
let prevGain = null;

// Telemetry state
let fpsSmooth = 0;
let latencySmooth = 0;
let lastFrameTime = performance.now();

// Synthetic dark scene canvas (fallback when assets/demo_night.mp4 is absent)
const synthCanvas = document.createElement("canvas");
const synthCtx = synthCanvas.getContext("2d");
let synthTick = 0;

function setStatus(text, type = "loading") {
  statusPill.textContent = text;
  statusPill.className = `status-pill ${type}`;
}

function detectDeviceSummary() {
  const ua = navigator.userAgent;
  let os = "Desktop";
  if (/iPhone|iPad|iPod/i.test(ua)) os = "iOS";
  else if (/Android/i.test(ua)) os = "Android";
  const cores = navigator.hardwareConcurrency || "?";
  const webgpu = "gpu" in navigator ? "支援" : "不支援";
  deviceSummary.textContent = `系統：${os} | 核心數：${cores} | WebGPU API：${webgpu}`;
}

async function createSessionFromSource(source) {
  const candidates = [];
  if ("gpu" in navigator) candidates.push("webgpu");
  candidates.push("webgl", "wasm");

  let lastErr = null;
  for (const ep of candidates) {
    try {
      const s = await ort.InferenceSession.create(source, {
        executionProviders: [ep],
        graphOptimizationLevel: "all",
      });
      // 1-frame warmup to ensure the execution provider runs all Multinex ops cleanly
      const warmIn = new ort.Tensor("float32", new Float32Array(1 * 3 * 128 * 160), [1, 3, 128, 160]);
      await s.run({ input: warmIn });
      activeBackend = ep.toUpperCase();
      metricBackend.textContent = activeBackend;
      return s;
    } catch (err) {
      lastErr = err;
      console.warn(`Backend ${ep} failed, trying fallback:`, err);
    }
  }
  throw lastErr || new Error("No ONNX Runtime backend available");
}

async function loadModel(key, customBuffer = null) {
  setStatus("載入模型中…", "loading");
  prevGain = null;
  try {
    if (customBuffer) {
      session = await createSessionFromSource(customBuffer);
      currentModelKey = "custom";
    } else {
      const url = MODEL_PATHS[key];
      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`找不到 ${url}（若為組員A模型，請放入 models/ours_visual.onnx）`);
      }
      const buf = await resp.arrayBuffer();
      session = await createSessionFromSource(buf);
      currentModelKey = key;
    }
    if (activeBackend === "WASM" && !userPickedRes) {
      resSelect.value = "160x128";
      updateResolution();
    }
    const labelText = MODEL_LABELS[currentModelKey] || "Enhanced";
    afterLabel.textContent = labelText;
    afterLabelSide.textContent = labelText;
    setStatus(`模型就緒 (${activeBackend})`, "ready");
    if (sourceMode === "image" && staticImageEl) {
      await runSingleFrame(staticImageEl, false);
    }
  } catch (err) {
    console.error(err);
    setStatus("模型載入失敗", "error");
    alert(err.message);
  }
}

function setEmptyOverlayVisible(visible) {
  const val = visible ? "flex" : "none";
  emptyOverlay.style.display = val;
  emptyOverlaySide.style.display = val;
}

function updateResolution() {
  const [w, h] = resSelect.value.split("x").map(Number);
  inferW = w;
  inferH = h;
  offscreenIn.width = inferW;
  offscreenIn.height = inferH;
  offscreenOut.width = inferW;
  offscreenOut.height = inferH;
  rawCanvas.width = inferW;
  rawCanvas.height = inferH;
  enhCanvas.width = inferW;
  enhCanvas.height = inferH;
  displayCanvas.width = inferW;
  displayCanvas.height = inferH;
  synthCanvas.width = inferW;
  synthCanvas.height = inferH;
  inputArr = new Float32Array(3 * inferW * inferH);
  outImgData = offOutCtx.createImageData(inferW, inferH);
  prevGain = null;
  fpsSmooth = 0;
  latencySmooth = 0;
  metricRes.textContent = `${inferW}×${inferH}`;
}

function stopCurrentSource() {
  if (animFrameId) {
    cancelAnimationFrame(animFrameId);
    animFrameId = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  videoEl.pause();
  videoEl.removeAttribute("src");
  sourceMode = "none";
  prevGain = null;
  btnFlipCam.disabled = true;
  btnStop.disabled = true;
  setEmptyOverlayVisible(true);
}

function drawSyntheticNightFrame() {
  synthTick += 1;
  const w = synthCanvas.width;
  const h = synthCanvas.height;
  // Very dark asphalt & sky
  const grad = synthCtx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, "#05070c");
  grad.addColorStop(0.55, "#0a0d14");
  grad.addColorStop(1, "#0d1017");
  synthCtx.fillStyle = grad;
  synthCtx.fillRect(0, 0, w, h);

  // Faint buildings in background
  synthCtx.fillStyle = "#111622";
  for (let i = 0; i < 6; i++) {
    const bw = w / 6;
    const bh = h * (0.22 + ((i * 17) % 20) / 100);
    synthCtx.fillRect(i * bw + 2, h * 0.55 - bh, bw - 4, bh);
  }

  // Moving car headlights
  const carX = ((synthTick * 2.2) % (w + 100)) - 50;
  synthCtx.fillStyle = "#1a202c";
  synthCtx.fillRect(carX - 24, h * 0.68, 48, 20);
  const beam = synthCtx.createRadialGradient(carX + 24, h * 0.72, 2, carX + 52, h * 0.72, 46);
  beam.addColorStop(0, "rgba(255, 240, 180, 0.85)");
  beam.addColorStop(1, "rgba(255, 240, 180, 0)");
  synthCtx.fillStyle = beam;
  synthCtx.beginPath();
  synthCtx.arc(carX + 34, h * 0.72, 46, 0, Math.PI * 2);
  synthCtx.fill();

  // Dark pedestrian silhouette
  const pedX = w * 0.32 + Math.sin(synthTick * 0.03) * 18;
  synthCtx.fillStyle = "#161b26";
  synthCtx.beginPath();
  synthCtx.arc(pedX, h * 0.62, 7, 0, Math.PI * 2);
  synthCtx.fill();
  synthCtx.fillRect(pedX - 6, h * 0.65, 12, 26);

  // Subtle flickering streetlamp glow (simulating real camera flicker)
  const flicker = 0.04 + 0.025 * Math.sin(synthTick * 0.45);
  synthCtx.fillStyle = `rgba(255, 200, 120, ${flicker})`;
  synthCtx.fillRect(0, 0, w, h);

  return synthCanvas;
}

async function runSingleFrame(drawSource, useTemporalEma) {
  if (!session || isInferring) return;
  isInferring = true;

  try {
    const tStart = performance.now();

    // 1. Draw input frame onto offscreenIn (inferW x inferH)
    offInCtx.drawImage(drawSource, 0, 0, inferW, inferH);
    const imgData = offInCtx.getImageData(0, 0, inferW, inferH);
    const rgba = imgData.data;
    const numPixels = inferW * inferH;

    // 2. Convert HWC RGBA uint8 -> NCHW RGB float32 [0, 1] (reuse pre-allocated inputArr)
    if (!inputArr || inputArr.length !== 3 * numPixels) {
      inputArr = new Float32Array(3 * numPixels);
    }
    for (let i = 0; i < numPixels; i++) {
      const idx4 = i * 4;
      inputArr[i] = rgba[idx4] / 255.0;
      inputArr[numPixels + i] = rgba[idx4 + 1] / 255.0;
      inputArr[2 * numPixels + i] = rgba[idx4 + 2] / 255.0;
    }

    const inputTensor = new ort.Tensor("float32", inputArr, [1, 3, inferH, inferW]);
    const tInfer0 = performance.now();
    const results = await session.run({ input: inputTensor });
    const inferMs = performance.now() - tInfer0;

    const rawOut = results.output.data;

    // 3. Gain-EMA Anti-Flicker (matches Member C's formula)
    const applyEma = useTemporalEma && emaToggle.checked;
    const alpha = parseFloat(emaAlphaSlider.value);
    const totalFloats = 3 * numPixels;

    if (applyEma) {
      if (!prevGain || prevGain.length !== totalFloats) {
        prevGain = new Float32Array(totalFloats);
        for (let j = 0; j < totalFloats; j++) {
          const outClamped = Math.min(1.0, Math.max(0.0, rawOut[j]));
          prevGain[j] = outClamped / (inputArr[j] + 1e-4);
        }
      } else {
        const oneMinusAlpha = 1.0 - alpha;
        for (let j = 0; j < totalFloats; j++) {
          const outClamped = Math.min(1.0, Math.max(0.0, rawOut[j]));
          const curGain = outClamped / (inputArr[j] + 1e-4);
          prevGain[j] = alpha * curGain + oneMinusAlpha * prevGain[j];
        }
      }
    } else {
      prevGain = null;
    }

    // 4. Convert NCHW float32 -> HWC RGBA uint8 on offscreenOut (reuse outImgData)
    if (!outImgData || outImgData.width !== inferW || outImgData.height !== inferH) {
      outImgData = offOutCtx.createImageData(inferW, inferH);
    }
    const outRgba = outImgData.data;
    for (let i = 0; i < numPixels; i++) {
      let r, g, b;
      if (applyEma && prevGain) {
        r = inputArr[i] * prevGain[i];
        g = inputArr[numPixels + i] * prevGain[numPixels + i];
        b = inputArr[2 * numPixels + i] * prevGain[2 * numPixels + i];
      } else {
        r = rawOut[i];
        g = rawOut[numPixels + i];
        b = rawOut[2 * numPixels + i];
      }
      const idx4 = i * 4;
      outRgba[idx4] = Math.min(255, Math.max(0, Math.round(r * 255)));
      outRgba[idx4 + 1] = Math.min(255, Math.max(0, Math.round(g * 255)));
      outRgba[idx4 + 2] = Math.min(255, Math.max(0, Math.round(b * 255)));
      outRgba[idx4 + 3] = 255;
    }
    offOutCtx.putImageData(outImgData, 0, 0);

    // 5. Render Side-by-Side or Split Before/After
    renderOutput();

    // 6. Telemetry update
    const now = performance.now();
    const dt = Math.max(1, now - lastFrameTime);
    lastFrameTime = now;
    const instFps = 1000.0 / dt;
    fpsSmooth = fpsSmooth === 0 ? instFps : 0.85 * fpsSmooth + 0.15 * instFps;
    latencySmooth = latencySmooth === 0 ? inferMs : 0.85 * latencySmooth + 0.15 * inferMs;

    metricLatency.textContent = `${latencySmooth.toFixed(1)} ms`;
    metricFps.textContent = useTemporalEma ? fpsSmooth.toFixed(1) : "靜態圖";
  } catch (err) {
    console.error("Inference error:", err);
  } finally {
    isInferring = false;
  }
}

function renderOutput() {
  if (viewMode === "side-by-side") {
    rawCtx.drawImage(offscreenIn, 0, 0, inferW, inferH);
    enhCtx.drawImage(offscreenOut, 0, 0, inferW, inferH);
  } else {
    renderSplitView();
  }
}

function renderSplitView() {
  const splitX = Math.round(inferW * splitRatio);
  // Left: Raw Dark Input
  displayCtx.drawImage(offscreenIn, 0, 0, splitX, inferH, 0, 0, splitX, inferH);
  // Right: Enhanced Output
  if (splitX < inferW) {
    displayCtx.drawImage(
      offscreenOut,
      splitX, 0, inferW - splitX, inferH,
      splitX, 0, inferW - splitX, inferH
    );
  }
}

function loopFrame() {
  if (sourceMode === "none" || sourceMode === "image") return;
  if (sourceMode === "camera" || sourceMode === "video") {
    if (videoEl.readyState >= 2) {
      runSingleFrame(videoEl, true);
    }
  } else if (sourceMode === "synth") {
    const frame = drawSyntheticNightFrame();
    runSingleFrame(frame, true);
  }
  animFrameId = requestAnimationFrame(loopFrame);
}

async function startCamera() {
  stopCurrentSource();
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: facingMode },
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });
    videoEl.srcObject = mediaStream;
    await videoEl.play();
    sourceMode = "camera";
    setEmptyOverlayVisible(false);
    btnFlipCam.disabled = false;
    btnStop.disabled = false;
    lastFrameTime = performance.now();
    loopFrame();
  } catch (err) {
    alert("無法開啟相機，請確認網址為 HTTPS 且已允許相機權限。\n錯誤：" + err.message);
  }
}

async function startDemoVideo() {
  stopCurrentSource();
  // Try loading assets/demo_night.mp4 if provided by Member C; otherwise run built-in night scene
  try {
    const resp = await fetch("assets/demo_night.mp4", { method: "HEAD" });
    if (resp.ok) {
      videoEl.srcObject = null;
      videoEl.src = "assets/demo_night.mp4";
      await videoEl.play();
      sourceMode = "video";
      setEmptyOverlayVisible(false);
      btnStop.disabled = false;
      lastFrameTime = performance.now();
      loopFrame();
      return;
    }
  } catch (_) {}

  sourceMode = "synth";
  setEmptyOverlayVisible(false);
  btnStop.disabled = false;
  lastFrameTime = performance.now();
  loopFrame();
}

// Event Listeners
btnCamera.addEventListener("click", startCamera);
btnFlipCam.addEventListener("click", () => {
  facingMode = facingMode === "environment" ? "user" : "environment";
  startCamera();
});
btnStop.addEventListener("click", stopCurrentSource);
btnDemoVideo.addEventListener("click", startDemoVideo);

inputVideoFile.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  stopCurrentSource();
  videoEl.srcObject = null;
  videoEl.src = URL.createObjectURL(file);
  await videoEl.play();
  sourceMode = "video";
  setEmptyOverlayVisible(false);
  btnStop.disabled = false;
  lastFrameTime = performance.now();
  loopFrame();
});

inputImageFile.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  stopCurrentSource();
  const img = new Image();
  img.onload = async () => {
    staticImageEl = img;
    sourceMode = "image";
    setEmptyOverlayVisible(false);
    btnStop.disabled = false;
    await runSingleFrame(img, false);
  };
  img.src = URL.createObjectURL(file);
});

inputCustomOnnx.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const buf = await file.arrayBuffer();
  modelBtns.forEach((b) => b.classList.remove("active"));
  await loadModel("custom", buf);
});

modelBtns.forEach((btn) => {
  btn.addEventListener("click", async () => {
    modelBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    await loadModel(btn.dataset.model);
  });
});

viewBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    viewBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    viewMode = btn.dataset.view;
    if (viewMode === "side-by-side") {
      sideBySideView.style.display = "grid";
      viewerWrapper.style.display = "none";
    } else {
      sideBySideView.style.display = "none";
      viewerWrapper.style.display = "block";
    }
    if (sourceMode !== "none") renderOutput();
  });
});

resSelect.addEventListener("change", async () => {
  userPickedRes = true;
  updateResolution();
  if (sourceMode === "image" && staticImageEl) {
    await runSingleFrame(staticImageEl, false);
  }
});

emaAlphaSlider.addEventListener("input", () => {
  emaAlphaVal.textContent = parseFloat(emaAlphaSlider.value).toFixed(2);
});

emaToggle.addEventListener("change", () => {
  prevGain = null;
});

// Split Slider Drag (Mouse + Touch)
let draggingSplit = false;
function updateSplitFromClientX(clientX) {
  const rect = viewerWrapper.getBoundingClientRect();
  splitRatio = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
  splitLine.style.left = `${(splitRatio * 100).toFixed(1)}%`;
  if (sourceMode === "image") renderSplitView();
}

viewerWrapper.addEventListener("pointerdown", (e) => {
  draggingSplit = true;
  viewerWrapper.setPointerCapture(e.pointerId);
  updateSplitFromClientX(e.clientX);
});
viewerWrapper.addEventListener("pointermove", (e) => {
  if (draggingSplit) updateSplitFromClientX(e.clientX);
});
viewerWrapper.addEventListener("pointerup", () => { draggingSplit = false; });
viewerWrapper.addEventListener("pointercancel", () => { draggingSplit = false; });

btnCopyBench.addEventListener("click", async () => {
  const text = [
    `模型: ${MODEL_LABELS[currentModelKey] || currentModelKey}`,
    `後端: ${activeBackend}`,
    `解析度: ${inferW}x${inferH}`,
    `推論延遲: ${metricLatency.textContent}`,
    `FPS: ${metricFps.textContent}`,
    `Gain-EMA: ${emaToggle.checked ? `ON (alpha=${emaAlphaSlider.value})` : "OFF"}`,
    `UA: ${navigator.userAgent}`,
  ].join(" | ");
  await navigator.clipboard.writeText(text);
  btnCopyBench.textContent = "✅ 已複製到剪貼簿！";
  setTimeout(() => {
    btnCopyBench.textContent = "📋 複製目前實測數據（填入報告表格）";
  }, 1800);
});

// Init
detectDeviceSummary();
updateResolution();
loadModel(currentModelKey);
