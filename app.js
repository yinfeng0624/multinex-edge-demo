// Multinex Edge Web Demo (Member D)
// 100% client-side inference via ONNX Runtime Web
// Uses Retinex Gain-Map Guided Upsampling (128x96 -> 320x240) + Fixed Gain-EMA (alpha=0.75)

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
ort.env.wasm.numThreads = 1;

const MODEL_URL = "models/official.onnx";
const MODEL_LABEL = "Official (LOL-v1) 增強";
const FIXED_EMA_ALPHA = 0.75;
const INFER_W = 128;
const INFER_H = 96;
const DISP_W = 320;
const DISP_H = 240;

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

const metricLatency = document.getElementById("metricLatency");
const metricFps = document.getElementById("metricFps");
const metricBackend = document.getElementById("metricBackend");
const metricRes = document.getElementById("metricRes");

const btnCamera = document.getElementById("btnCamera");
const btnFlipCam = document.getElementById("btnFlipCam");
const btnStop = document.getElementById("btnStop");
const btnDemoVideo = document.getElementById("btnDemoVideo");
const inputVideoFile = document.getElementById("inputVideoFile");
const inputImageFile = document.getElementById("inputImageFile");

// App State
let session = null;
let activeBackend = "--";
let viewMode = "side-by-side"; // "side-by-side" | "split"
let splitRatio = 0.5;

let sourceMode = "none"; // "none" | "camera" | "video" | "synth" | "image"
let facingMode = "environment";
let mediaStream = null;
let staticImageEl = null;
let animFrameId = null;
let isInferring = false;

// Pre-allocated frame buffers
const numPixels = INFER_W * INFER_H;
const totalFloats = 3 * numPixels;
const inputArr = new Float32Array(totalFloats);
const gainBuf = new Float32Array(totalFloats);
let prevGain = null;
let outImgData = null;

const dispInCanvas = document.createElement("canvas");
const dispInCtx = dispInCanvas.getContext("2d", { willReadFrequently: true });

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

function initCanvases() {
  dispInCanvas.width = DISP_W;
  dispInCanvas.height = DISP_H;
  offscreenIn.width = INFER_W;
  offscreenIn.height = INFER_H;
  offscreenOut.width = DISP_W;
  offscreenOut.height = DISP_H;
  rawCanvas.width = DISP_W;
  rawCanvas.height = DISP_H;
  enhCanvas.width = DISP_W;
  enhCanvas.height = DISP_H;
  displayCanvas.width = DISP_W;
  displayCanvas.height = DISP_H;
  synthCanvas.width = DISP_W;
  synthCanvas.height = DISP_H;
  outImgData = offOutCtx.createImageData(DISP_W, DISP_H);
  metricRes.textContent = `${INFER_W}×${INFER_H} → ${DISP_W}×${DISP_H}`;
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
      const warmIn = new ort.Tensor("float32", new Float32Array(1 * 3 * INFER_H * INFER_W), [1, 3, INFER_H, INFER_W]);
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

async function loadOfficialModel() {
  setStatus("載入模型中…", "loading");
  prevGain = null;
  try {
    const resp = await fetch(MODEL_URL);
    if (!resp.ok) {
      throw new Error(`找不到 ${MODEL_URL}`);
    }
    const buf = await resp.arrayBuffer();
    session = await createSessionFromSource(buf);
    afterLabel.textContent = MODEL_LABEL;
    afterLabelSide.textContent = MODEL_LABEL;
    setStatus(`模型就緒 (${activeBackend})`, "ready");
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

  const grad = synthCtx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, "#05070c");
  grad.addColorStop(0.55, "#0a0d14");
  grad.addColorStop(1, "#0d1017");
  synthCtx.fillStyle = grad;
  synthCtx.fillRect(0, 0, w, h);

  synthCtx.fillStyle = "#111622";
  for (let i = 0; i < 6; i++) {
    const bw = w / 6;
    const bh = h * (0.22 + ((i * 17) % 20) / 100);
    synthCtx.fillRect(i * bw + 2, h * 0.55 - bh, bw - 4, bh);
  }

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

  const pedX = w * 0.32 + Math.sin(synthTick * 0.03) * 18;
  synthCtx.fillStyle = "#161b26";
  synthCtx.beginPath();
  synthCtx.arc(pedX, h * 0.62, 7, 0, Math.PI * 2);
  synthCtx.fill();
  synthCtx.fillRect(pedX - 6, h * 0.65, 12, 26);

  const flicker = 0.04 + 0.025 * Math.sin(synthTick * 0.45);
  synthCtx.fillStyle = `rgba(255, 200, 120, ${flicker})`;
  synthCtx.fillRect(0, 0, w, h);

  return synthCanvas;
}

async function runSingleFrame(drawSource, useTemporalEma) {
  if (!session || isInferring) return;
  isInferring = true;

  try {
    // 1. Draw crisp frame onto dispInCanvas (DISP_W x DISP_H), then downscale to offscreenIn (INFER_W x INFER_H)
    dispInCtx.drawImage(drawSource, 0, 0, DISP_W, DISP_H);
    const dispRgba = dispInCtx.getImageData(0, 0, DISP_W, DISP_H).data;

    offInCtx.drawImage(dispInCanvas, 0, 0, INFER_W, INFER_H);
    const rgba = offInCtx.getImageData(0, 0, INFER_W, INFER_H).data;

    // 2. Convert HWC RGBA uint8 -> NCHW RGB float32 [0, 1]
    for (let i = 0; i < numPixels; i++) {
      const idx4 = i * 4;
      inputArr[i] = rgba[idx4] / 255.0;
      inputArr[numPixels + i] = rgba[idx4 + 1] / 255.0;
      inputArr[2 * numPixels + i] = rgba[idx4 + 2] / 255.0;
    }

    const inputTensor = new ort.Tensor("float32", inputArr, [1, 3, INFER_H, INFER_W]);
    const tInfer0 = performance.now();
    const results = await session.run({ input: inputTensor });
    const inferMs = performance.now() - tInfer0;

    const rawOut = results.output.data;

    // 3. Stabilized Retinex Gain Map + Fixed Gain-EMA Anti-Flicker (alpha = 0.75)
    const GAIN_EPS = 0.02;
    if (useTemporalEma) {
      if (!prevGain) {
        prevGain = new Float32Array(totalFloats);
        for (let j = 0; j < totalFloats; j++) {
          const outClamped = Math.min(1.0, Math.max(0.0, rawOut[j]));
          prevGain[j] = (outClamped + GAIN_EPS) / (inputArr[j] + GAIN_EPS);
        }
      } else {
        const oneMinusAlpha = 1.0 - FIXED_EMA_ALPHA;
        for (let j = 0; j < totalFloats; j++) {
          const outClamped = Math.min(1.0, Math.max(0.0, rawOut[j]));
          const curGain = (outClamped + GAIN_EPS) / (inputArr[j] + GAIN_EPS);
          prevGain[j] = FIXED_EMA_ALPHA * curGain + oneMinusAlpha * prevGain[j];
        }
      }
    } else {
      prevGain = null;
      for (let j = 0; j < totalFloats; j++) {
        const outClamped = Math.min(1.0, Math.max(0.0, rawOut[j]));
        gainBuf[j] = (outClamped + GAIN_EPS) / (inputArr[j] + GAIN_EPS);
      }
    }

    const activeGain = useTemporalEma && prevGain ? prevGain : gainBuf;

    // 4. Retinex Guided Upsampling onto crisp DISP_W x DISP_H input
    const outRgba = outImgData.data;
    const scaleX = INFER_W / DISP_W;
    const scaleY = INFER_H / DISP_H;
    const maxGX = INFER_W - 1;
    const maxGY = INFER_H - 1;
    const offG = numPixels;
    const offB = 2 * numPixels;

    for (let y = 0; y < DISP_H; y++) {
      const gy = Math.min(maxGY, Math.max(0, (y + 0.5) * scaleY - 0.5));
      const y0 = gy | 0;
      const y1 = y0 < maxGY ? y0 + 1 : maxGY;
      const fy = gy - y0;
      const wy0 = 1.0 - fy;
      const row0 = y0 * INFER_W;
      const row1 = y1 * INFER_W;

      for (let x = 0; x < DISP_W; x++) {
        const gx = Math.min(maxGX, Math.max(0, (x + 0.5) * scaleX - 0.5));
        const x0 = gx | 0;
        const x1 = x0 < maxGX ? x0 + 1 : maxGX;
        const fx = gx - x0;
        const wx0 = 1.0 - fx;

        const w00 = wx0 * wy0;
        const w10 = fx * wy0;
        const w01 = wx0 * fy;
        const w11 = fx * fy;

        const i00 = row0 + x0;
        const i10 = row0 + x1;
        const i01 = row1 + x0;
        const i11 = row1 + x1;

        const gR = activeGain[i00] * w00 + activeGain[i10] * w10 + activeGain[i01] * w01 + activeGain[i11] * w11;
        const gG = activeGain[offG + i00] * w00 + activeGain[offG + i10] * w10 + activeGain[offG + i01] * w01 + activeGain[offG + i11] * w11;
        const gB = activeGain[offB + i00] * w00 + activeGain[offB + i10] * w10 + activeGain[offB + i01] * w01 + activeGain[offB + i11] * w11;

        const p4 = (y * DISP_W + x) * 4;
        const inR = dispRgba[p4] / 255.0;
        const inG = dispRgba[p4 + 1] / 255.0;
        const inB = dispRgba[p4 + 2] / 255.0;

        const outR = (inR + GAIN_EPS) * gR - GAIN_EPS;
        const outG = (inG + GAIN_EPS) * gG - GAIN_EPS;
        const outB = (inB + GAIN_EPS) * gB - GAIN_EPS;

        outRgba[p4] = Math.min(255, Math.max(0, Math.round(outR * 255)));
        outRgba[p4 + 1] = Math.min(255, Math.max(0, Math.round(outG * 255)));
        outRgba[p4 + 2] = Math.min(255, Math.max(0, Math.round(outB * 255)));
        outRgba[p4 + 3] = 255;
      }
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
    rawCtx.drawImage(dispInCanvas, 0, 0, DISP_W, DISP_H);
    enhCtx.drawImage(offscreenOut, 0, 0, DISP_W, DISP_H);
  } else {
    renderSplitView();
  }
}

function renderSplitView() {
  const splitX = Math.round(DISP_W * splitRatio);
  displayCtx.drawImage(dispInCanvas, 0, 0, splitX, DISP_H, 0, 0, splitX, DISP_H);
  if (splitX < DISP_W) {
    displayCtx.drawImage(
      offscreenOut,
      splitX, 0, DISP_W - splitX, DISP_H,
      splitX, 0, DISP_W - splitX, DISP_H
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

// Split Slider Drag (Mouse + Touch)
const viewerWrapper = document.getElementById("viewerWrapper");
const splitLine = document.getElementById("splitLine");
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

// Init
initCanvases();
loadOfficialModel();
