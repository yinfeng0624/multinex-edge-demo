// Multinex Two-Stage Edge Web Demo (Member D)
// Stage 1 (Photo Refine): Standard (44.6K) at 384x288 for crisp visual comparison
// Stage 2 (Live Preview): Nano (0.7K) at 192x160 + Fixed Gain-EMA (alpha=0.75) for smooth real-time FPS

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
ort.env.wasm.numThreads = 1;

const MODELS = {
  official: { url: "models/official.onnx", label: "Official (LOL-v1)", scaleTag: "44.6K" },
  ours_det_v3: { url: "models/ours_det_v3.onnx", label: "Ours v3 (偵測平衡)", scaleTag: "44.6K" },
  nano_official: { url: "models/nano_official.onnx", label: "Nano (0.7K 即時預覽)", scaleTag: "0.7K" },
};

const PHOTO_W = 384;
const PHOTO_H = 288;
const LIVE_W = 256;
const LIVE_H = 192;
const FIXED_EMA_ALPHA = 0.75;

// DOM Elements
const statusPill = document.getElementById("statusPill");
const stageTabs = document.querySelectorAll("#stageTabs .stage-tab");
const panelPhoto = document.getElementById("panelPhoto");
const panelLive = document.getElementById("panelLive");

const viewBtns = document.querySelectorAll("#viewModeSelector .view-btn");
const sideBySideView = document.getElementById("sideBySideView");
const rawCanvas = document.getElementById("rawCanvas");
const rawCtx = rawCanvas.getContext("2d");
const enhCanvas = document.getElementById("enhCanvas");
const enhCtx = enhCanvas.getContext("2d");
const viewerWrapper = document.getElementById("viewerWrapper");
const displayCanvas = document.getElementById("displayCanvas");
const displayCtx = displayCanvas.getContext("2d");
const splitLine = document.getElementById("splitLine");

const offscreenIn = document.getElementById("offscreenIn");
const offInCtx = offscreenIn.getContext("2d", { willReadFrequently: true });
const offscreenOut = document.getElementById("offscreenOut");
const offOutCtx = offscreenOut.getContext("2d");
const videoEl = document.getElementById("videoEl");

const emptyOverlay = document.getElementById("emptyOverlay");
const emptyOverlaySide = document.getElementById("emptyOverlaySide");
const emptyTextSide = document.getElementById("emptyTextSide");
const emptyTextSplit = document.getElementById("emptyTextSplit");
const afterLabel = document.getElementById("afterLabel");
const afterLabelSide = document.getElementById("afterLabelSide");

const metricLatency = document.getElementById("metricLatency");
const metricFps = document.getElementById("metricFps");
const metricBackend = document.getElementById("metricBackend");
const metricRes = document.getElementById("metricRes");

const stdModelBtns = document.querySelectorAll("#stdModelSelector .seg-btn");
const btnSampleStreet = document.getElementById("btnSampleStreet");
const btnSampleIndoor = document.getElementById("btnSampleIndoor");
const inputCapturePhoto = document.getElementById("inputCapturePhoto");
const inputImageFile = document.getElementById("inputImageFile");

const btnCamera = document.getElementById("btnCamera");
const btnFlipCam = document.getElementById("btnFlipCam");
const btnDemoVideo = document.getElementById("btnDemoVideo");
const btnStop = document.getElementById("btnStop");
const btnCaptureRefine = document.getElementById("btnCaptureRefine");

// State
const sessionCache = {};
const backendCache = {};
let activeStage = "photo"; // "photo" | "live"
let activeStdModelKey = "official";
let viewMode = "side-by-side"; // "side-by-side" | "split"
let splitRatio = 0.5;

let curW = PHOTO_W;
let curH = PHOTO_H;
let inputArr = null;
let outImgData = null;
let prevGain = null;

let sourceMode = "none"; // "none" | "image" | "camera" | "synth"
let facingMode = "environment";
let mediaStream = null;
let staticImageSource = null;
let animFrameId = null;
let isInferring = false;

let fpsSmooth = 0;
let latencySmooth = 0;
let lastFrameTime = performance.now();

const synthCanvas = document.createElement("canvas");
const synthCtx = synthCanvas.getContext("2d");
let synthTick = 0;

const captureCanvas = document.createElement("canvas");
const captureCtx = captureCanvas.getContext("2d");

function setStatus(text, type = "loading") {
  statusPill.textContent = text;
  statusPill.className = `status-pill ${type}`;
}

function setEmptyOverlayVisible(visible) {
  const val = visible ? "flex" : "none";
  emptyOverlay.style.display = val;
  emptyOverlaySide.style.display = val;
}

function configureSize(w, h, scaleTag) {
  curW = w;
  curH = h;
  offscreenIn.width = w;
  offscreenIn.height = h;
  offscreenOut.width = w;
  offscreenOut.height = h;
  rawCanvas.width = w;
  rawCanvas.height = h;
  enhCanvas.width = w;
  enhCanvas.height = h;
  displayCanvas.width = w;
  displayCanvas.height = h;
  synthCanvas.width = w;
  synthCanvas.height = h;
  inputArr = new Float32Array(3 * w * h);
  outImgData = offOutCtx.createImageData(w, h);
  prevGain = null;
  fpsSmooth = 0;
  latencySmooth = 0;
  metricRes.textContent = `${scaleTag} · ${w}×${h}`;
}

async function getOrLoadSession(modelKey) {
  if (sessionCache[modelKey]) {
    const ep = backendCache[modelKey];
    metricBackend.textContent = ep;
    setStatus(`模型就緒 (${ep})`, "ready");
    return sessionCache[modelKey];
  }

  const info = MODELS[modelKey];
  setStatus(`載入 ${info.scaleTag} 模型中…`, "loading");
  const resp = await fetch(info.url);
  if (!resp.ok) throw new Error(`找不到 ${info.url}`);
  const buf = await resp.arrayBuffer();

  const candidates = [];
  if ("gpu" in navigator) candidates.push("webgpu");
  candidates.push("webgl", "wasm");

  let lastErr = null;
  for (const ep of candidates) {
    try {
      const s = await ort.InferenceSession.create(buf, {
        executionProviders: [ep],
        graphOptimizationLevel: "all",
      });
      // 1-frame warmup to verify op compatibility
      const warmIn = new ort.Tensor("float32", new Float32Array(1 * 3 * 96 * 128), [1, 3, 96, 128]);
      await s.run({ input: warmIn });
      sessionCache[modelKey] = s;
      backendCache[modelKey] = ep.toUpperCase();
      metricBackend.textContent = ep.toUpperCase();
      setStatus(`模型就緒 (${ep.toUpperCase()})`, "ready");
      return s;
    } catch (err) {
      lastErr = err;
      console.warn(`Backend ${ep} failed for ${modelKey}:`, err);
    }
  }
  throw lastErr || new Error("No ONNX Runtime backend available");
}

function stopLiveStream() {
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
  prevGain = null;
  btnFlipCam.disabled = true;
  btnStop.disabled = true;
  btnCaptureRefine.disabled = true;
  if (activeStage === "live") {
    sourceMode = "none";
    setEmptyOverlayVisible(true);
  }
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

  const carX = ((synthTick * 1.8) % (w + 80)) - 40;
  synthCtx.fillStyle = "#1a202c";
  synthCtx.fillRect(carX - 18, h * 0.68, 36, 15);
  const beam = synthCtx.createRadialGradient(carX + 18, h * 0.72, 2, carX + 40, h * 0.72, 34);
  beam.addColorStop(0, "rgba(255, 240, 180, 0.85)");
  beam.addColorStop(1, "rgba(255, 240, 180, 0)");
  synthCtx.fillStyle = beam;
  synthCtx.beginPath();
  synthCtx.arc(carX + 26, h * 0.72, 34, 0, Math.PI * 2);
  synthCtx.fill();

  const pedX = w * 0.32 + Math.sin(synthTick * 0.04) * 14;
  synthCtx.fillStyle = "#161b26";
  synthCtx.beginPath();
  synthCtx.arc(pedX, h * 0.62, 5, 0, Math.PI * 2);
  synthCtx.fill();
  synthCtx.fillRect(pedX - 4, h * 0.65, 9, 20);

  const flicker = 0.04 + 0.025 * Math.sin(synthTick * 0.45);
  synthCtx.fillStyle = `rgba(255, 200, 120, ${flicker})`;
  synthCtx.fillRect(0, 0, w, h);

  return synthCanvas;
}

async function runFrame(drawSource, modelKey, useTemporalEma) {
  if (isInferring) return;
  isInferring = true;

  try {
    const sess = await getOrLoadSession(modelKey);
    const numPixels = curW * curH;
    const totalFloats = 3 * numPixels;

    offInCtx.drawImage(drawSource, 0, 0, curW, curH);
    const rgba = offInCtx.getImageData(0, 0, curW, curH).data;

    for (let i = 0; i < numPixels; i++) {
      const idx4 = i * 4;
      inputArr[i] = rgba[idx4] / 255.0;
      inputArr[numPixels + i] = rgba[idx4 + 1] / 255.0;
      inputArr[2 * numPixels + i] = rgba[idx4 + 2] / 255.0;
    }

    const inputTensor = new ort.Tensor("float32", inputArr, [1, 3, curH, curW]);
    const t0 = performance.now();
    const results = await sess.run({ input: inputTensor });
    const inferMs = performance.now() - t0;
    const rawOut = results.output.data;

    if (useTemporalEma) {
      if (!prevGain || prevGain.length !== totalFloats) {
        prevGain = new Float32Array(totalFloats);
        for (let j = 0; j < totalFloats; j++) {
          const outClamped = Math.min(1.0, Math.max(0.0, rawOut[j]));
          prevGain[j] = outClamped / (inputArr[j] + 1e-4);
        }
      } else {
        const oneMinusAlpha = 1.0 - FIXED_EMA_ALPHA;
        for (let j = 0; j < totalFloats; j++) {
          const outClamped = Math.min(1.0, Math.max(0.0, rawOut[j]));
          const curGain = outClamped / (inputArr[j] + 1e-4);
          prevGain[j] = FIXED_EMA_ALPHA * curGain + oneMinusAlpha * prevGain[j];
        }
      }
    } else {
      prevGain = null;
    }

    const outRgba = outImgData.data;
    for (let i = 0; i < numPixels; i++) {
      let r, g, b;
      if (useTemporalEma && prevGain) {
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

    renderOutput();

    if (useTemporalEma) {
      const now = performance.now();
      const dt = Math.max(1, now - lastFrameTime);
      lastFrameTime = now;
      const instFps = 1000.0 / dt;
      fpsSmooth = fpsSmooth === 0 ? instFps : 0.85 * fpsSmooth + 0.15 * instFps;
      latencySmooth = latencySmooth === 0 ? inferMs : 0.85 * latencySmooth + 0.15 * inferMs;
      metricLatency.textContent = `${latencySmooth.toFixed(1)} ms`;
      metricFps.textContent = `${fpsSmooth.toFixed(1)} FPS`;
    } else {
      metricLatency.textContent = `${inferMs.toFixed(0)} ms`;
      metricFps.textContent = "高畫質單張";
    }
  } catch (err) {
    console.error("Inference error:", err);
    setStatus("推論錯誤", "error");
  } finally {
    isInferring = false;
  }
}

function renderOutput() {
  if (viewMode === "side-by-side") {
    rawCtx.drawImage(offscreenIn, 0, 0, curW, curH);
    enhCtx.drawImage(offscreenOut, 0, 0, curW, curH);
  } else {
    renderSplitView();
  }
}

function renderSplitView() {
  const splitX = Math.round(curW * splitRatio);
  displayCtx.drawImage(offscreenIn, 0, 0, splitX, curH, 0, 0, splitX, curH);
  if (splitX < curW) {
    displayCtx.drawImage(
      offscreenOut,
      splitX, 0, curW - splitX, curH,
      splitX, 0, curW - splitX, curH
    );
  }
}

function loopLiveFrame() {
  if (activeStage !== "live" || sourceMode === "none" || sourceMode === "image") return;
  if (sourceMode === "camera" && videoEl.readyState >= 2) {
    runFrame(videoEl, "nano_official", true);
  } else if (sourceMode === "synth") {
    const frame = drawSyntheticNightFrame();
    runFrame(frame, "nano_official", true);
  }
  animFrameId = requestAnimationFrame(loopLiveFrame);
}

async function refinePhotoSource(imgOrCanvas) {
  staticImageSource = imgOrCanvas;
  sourceMode = "image";
  setEmptyOverlayVisible(false);
  const info = MODELS[activeStdModelKey];
  afterLabel.textContent = info.label;
  afterLabelSide.textContent = info.label;
  configureSize(PHOTO_W, PHOTO_H, info.scaleTag);
  await runFrame(imgOrCanvas, activeStdModelKey, false);
}

async function loadSampleImage(url) {
  const img = new Image();
  img.onload = async () => {
    await refinePhotoSource(img);
  };
  img.src = url;
}

async function switchStage(stage) {
  if (activeStage === stage) return;
  stopLiveStream();
  activeStage = stage;

  stageTabs.forEach((t) => t.classList.toggle("active", t.dataset.stage === stage));

  if (stage === "photo") {
    panelPhoto.style.display = "flex";
    panelLive.style.display = "none";
    const info = MODELS[activeStdModelKey];
    afterLabel.textContent = info.label;
    afterLabelSide.textContent = info.label;
    emptyTextSide.innerHTML = '點下方 <strong>「暗景範例圖」</strong> 或 <strong>「拍一張暗照 / 上傳圖片」</strong> 立即本機增強';
    emptyTextSplit.innerHTML = emptyTextSide.innerHTML;
    configureSize(PHOTO_W, PHOTO_H, info.scaleTag);
    if (staticImageSource) {
      await refinePhotoSource(staticImageSource);
    } else {
      setEmptyOverlayVisible(true);
    }
  } else {
    panelPhoto.style.display = "none";
    panelLive.style.display = "flex";
    const info = MODELS.nano_official;
    afterLabel.textContent = info.label;
    afterLabelSide.textContent = info.label;
    emptyTextSide.innerHTML = '點下方 <strong>「開啟後鏡頭預覽」</strong> 或 <strong>「模擬暗景影片」</strong> 體驗 Nano (0.7K) 順跑';
    emptyTextSplit.innerHTML = emptyTextSide.innerHTML;
    configureSize(LIVE_W, LIVE_H, info.scaleTag);
    sourceMode = "none";
    setEmptyOverlayVisible(true);
    await getOrLoadSession("nano_official");
  }
}

async function startCamera() {
  stopLiveStream();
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
    btnCaptureRefine.disabled = false;
    lastFrameTime = performance.now();
    loopLiveFrame();
  } catch (err) {
    alert("無法開啟相機，請確認網址為 HTTPS 且已允許相機權限。\n錯誤：" + err.message);
  }
}

function startSynthLive() {
  stopLiveStream();
  sourceMode = "synth";
  setEmptyOverlayVisible(false);
  btnStop.disabled = false;
  btnCaptureRefine.disabled = false;
  lastFrameTime = performance.now();
  loopLiveFrame();
}

// Event Listeners
stageTabs.forEach((tab) => {
  tab.addEventListener("click", () => switchStage(tab.dataset.stage));
});

stdModelBtns.forEach((btn) => {
  btn.addEventListener("click", async () => {
    stdModelBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeStdModelKey = btn.dataset.model;
    if (staticImageSource) {
      await refinePhotoSource(staticImageSource);
    } else {
      const info = MODELS[activeStdModelKey];
      afterLabel.textContent = info.label;
      afterLabelSide.textContent = info.label;
      await getOrLoadSession(activeStdModelKey);
    }
  });
});

btnSampleStreet.addEventListener("click", () => loadSampleImage("samples/sample_dark_street.jpg"));
btnSampleIndoor.addEventListener("click", () => loadSampleImage("samples/sample_dark_indoor.jpg"));

function handlePhotoFile(e) {
  const file = e.target.files?.[0];
  if (!file) return;
  const img = new Image();
  img.onload = async () => {
    await refinePhotoSource(img);
  };
  img.src = URL.createObjectURL(file);
}
inputCapturePhoto.addEventListener("change", handlePhotoFile);
inputImageFile.addEventListener("change", handlePhotoFile);

btnCamera.addEventListener("click", startCamera);
btnFlipCam.addEventListener("click", () => {
  facingMode = facingMode === "environment" ? "user" : "environment";
  startCamera();
});
btnDemoVideo.addEventListener("click", startSynthLive);
btnStop.addEventListener("click", stopLiveStream);

btnCaptureRefine.addEventListener("click", async () => {
  captureCanvas.width = PHOTO_W;
  captureCanvas.height = PHOTO_H;
  if (sourceMode === "camera" && videoEl.readyState >= 2) {
    captureCtx.drawImage(videoEl, 0, 0, PHOTO_W, PHOTO_H);
  } else {
    captureCtx.drawImage(offscreenIn, 0, 0, PHOTO_W, PHOTO_H);
  }
  staticImageSource = captureCanvas;
  await switchStage("photo");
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

// Split Slider Drag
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

// Init: Stage 1 (Standard 44.6K) + auto-load first dark sample so page immediately shows comparison
configureSize(PHOTO_W, PHOTO_H, MODELS[activeStdModelKey].scaleTag);
loadSampleImage("samples/sample_dark_street.jpg");
