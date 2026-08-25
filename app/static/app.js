const $ = (selector) => document.querySelector(selector);

const ui = {
  fileInput: $("#fileInput"), fileLabel: $("#fileLabel"), rtspInput: $("#rtspInput"),
  connectRtsp: $("#connectRtsp"), connectCamera: $("#connectCamera"), runButton: $("#runButton"),
  resetCounts: $("#resetCounts"), stage: $("#stage"), status: $("#status"), sourceState: $("#sourceState"),
  sourceName: $("#sourceName"), systemStatus: $("#systemStatus"), systemStatusText: $("#systemStatusText"),
  featureArea: $("#featureArea"), featureTrack: $("#featureTrack"), featureLine: $("#featureLine"),
  areaGuideCard: $("#areaGuideCard"), lineGuideCard: $("#lineGuideCard"), areaGuideState: $("#areaGuideState"),
  lineGuideState: $("#lineGuideState"), areaList: $("#areaList"), areaEditorActions: $("#areaEditorActions"),
  addArea: $("#addArea"), undoPoint: $("#undoPoint"), clearArea: $("#clearArea"), fullFrameArea: $("#fullFrameArea"),
  drawLine: $("#drawLine"), clearLine: $("#clearLine"), advancedToggle: $("#advancedToggle"),
  advancedContent: $("#advancedContent"), confidenceInput: $("#confidenceInput"), confidenceValue: $("#confidenceValue"),
  areaMetricCard: $("#areaMetricCard"), trackMetricCard: $("#trackMetricCard"), lineMetricCard: $("#lineMetricCard"),
  trackMetric: $("#trackMetric"), lineMetric: $("#lineMetric"), areaResultList: $("#areaResultList"),
  trackBreakdown: $("#trackBreakdown"), lineBreakdown: $("#lineBreakdown"),
};

const FULL_FRAME_AREA = [{x: 0, y: 0}, {x: 1, y: 0}, {x: 1, y: 1}, {x: 0, y: 1}];
const AREA_COLORS = ["#48e2a5", "#64c8ff", "#ffbd59", "#b491ff", "#ff7f79", "#65d5c2"];
// The HEF input is 640×640. Sending larger browser-video frames adds JPEG,
// network, and decode work without adding information to Hailo inference.
const MAX_CAPTURE_SIDE = 640;

// crypto.randomUUID() is restricted to secure contexts in some browsers.
// The dashboard is normally opened over plain HTTP on the Pi's LAN address,
// so build the UUID from getRandomValues(), which is available there.
function createSessionId() {
  const bytes = new Uint8Array(16);
  if (globalThis.crypto?.getRandomValues) {
    globalThis.crypto.getRandomValues(bytes);
  } else {
    for (let index = 0; index < bytes.length; index += 1) bytes[index] = Math.floor(Math.random() * 256);
  }
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (value) => value.toString(16).padStart(2, "0"));
  return `${hex.slice(0, 4).join("")}-${hex.slice(4, 6).join("")}-${hex.slice(6, 8).join("")}-${hex.slice(8, 10).join("")}-${hex.slice(10).join("")}`;
}

let media = null;
let overlay = null;
let frameCanvas = null;
let frameContext = null;
let analysisFrameActive = false;
let resizeObserver = null;
let sourceType = null;
let sourceLabel = "";
let objectUrl = null;
let rtspStreamId = null;
let sessionId = createSessionId();
let running = false;
let requestInFlight = false;
let captureTimer = null;
let activeRunId = 0;
let lastFrameCompletedAt = 0;
let measuredFps = 0;
let lastPayload = null;
let previousDetections = [];
let targetDetections = [];
let detectionTransitionStartedAt = 0;
let detectionTransitionDuration = 100;
let overlayAnimationFrame = null;
let areas = [];
let activeAreaId = null;
let dragIndex = -1;
let line = [];
let lineDrawing = false;
const captureCanvas = document.createElement("canvas");
const captureContext = captureCanvas.getContext("2d", {alpha: false});

init();

function init() {
  ui.fileInput.addEventListener("change", onFileSelected);
  ui.connectRtsp.addEventListener("click", connectRtspSource);
  ui.connectCamera.addEventListener("click", connectUsbCamera);
  ui.rtspInput.addEventListener("keydown", (event) => { if (event.key === "Enter") connectRtspSource(); });
  ui.runButton.addEventListener("click", toggleAnalysis);
  ui.resetCounts.addEventListener("click", resetAnalysis);
  ui.addArea.addEventListener("click", addTrafficArea);
  ui.drawLine.addEventListener("click", beginLineDrawing);
  ui.clearLine.addEventListener("click", clearCountingLine);
  ui.undoPoint.addEventListener("click", undoAreaPoint);
  ui.clearArea.addEventListener("click", clearActiveArea);
  ui.fullFrameArea.addEventListener("click", fillActiveArea);
  ui.stage.addEventListener("pointerdown", editorPointerDown);
  ui.stage.addEventListener("pointermove", editorPointerMove);
  ui.stage.addEventListener("pointerup", editorPointerUp);
  ui.stage.addEventListener("pointercancel", editorPointerUp);
  ui.advancedToggle.addEventListener("click", toggleAdvanced);
  ui.confidenceInput.addEventListener("input", () => { ui.confidenceValue.value = Number(ui.confidenceInput.value).toFixed(2); });
  [ui.featureArea, ui.featureTrack, ui.featureLine].forEach((checkbox) => checkbox.addEventListener("change", () => onFeatureChanged(checkbox)));
  window.addEventListener("beforeunload", () => stopLive({pauseVideo: true, quiet: true}));
  updateFeatureUI();
  updateGuideUI();
  renderAreaList();
  checkHealth();
}

async function checkHealth() {
  try {
    const response = await fetch("/api/health", {cache: "no-store"});
    const health = await response.json();
    if (!response.ok) throw new Error("Service unavailable");
    const ready = health.model_exists && health.hailo_platform_importable;
    ui.systemStatus.className = `system-status ${ready ? "ready" : "error"}`;
    ui.systemStatusText.textContent = ready ? "Hailo ready" : health.model_exists ? "HailoRT not installed" : "Model missing";
  } catch {
    ui.systemStatus.className = "system-status error";
    ui.systemStatusText.textContent = "Service unavailable";
  }
}

function onFileSelected() {
  const file = ui.fileInput.files[0];
  if (!file) return;
  const isVideo = file.type.startsWith("video/") || /\.(mp4|mov|avi|mkv|webm)$/i.test(file.name);
  prepareNewSource(isVideo ? "video" : "image", file.name);
  ui.fileLabel.textContent = file.name;
  showFile(file);
}

async function connectRtspSource() {
  const source = ui.rtspInput.value.trim();
  if (!/^rtsps?:\/\/[^/]+/i.test(source)) {
    setNotice("Enter a complete RTSP URL beginning with rtsp:// or rtsps://.", "error");
    ui.rtspInput.focus();
    return;
  }
  setBusy(ui.connectRtsp, true, "Connecting…");
  setNotice("Connecting to the IP camera…");
  try {
    const form = new FormData();
    form.append("source", source);
    const response = await fetch("/api/rtsp-connect", {method: "POST", body: form});
    const payload = await readJson(response);
    if (!response.ok) throw new Error(payload.detail || "Could not connect to the RTSP camera.");
    prepareNewSource("rtsp", safeCameraName(source));
    rtspStreamId = payload.stream_id;
    showLiveStream(`/api/rtsp-stream/${rtspStreamId}`, sourceLabel);
    setNotice("IP camera connected. Draw and save the required guides.", "success");
  } catch (error) {
    setNotice(error.message, "error");
  } finally {
    setBusy(ui.connectRtsp, false, "Connect");
  }
}

async function connectUsbCamera() {
  setBusy(ui.connectCamera, true, "Opening camera…");
  setNotice("Opening the configured USB camera…");
  try {
    const response = await fetch("/api/camera-frame", {cache: "no-store"});
    if (!response.ok) {
      const payload = await readJson(response);
      throw new Error(payload.detail || "Could not open the USB camera.");
    }
    prepareNewSource("camera", "USB camera");
    showLiveStream("/api/camera-stream", sourceLabel);
    setNotice("USB camera connected. Draw and save the required guides.", "success");
  } catch (error) {
    setNotice(error.message, "error");
  } finally {
    setBusy(ui.connectCamera, false, "USB camera");
  }
}

function prepareNewSource(type, label) {
  stopLive({pauseVideo: true, quiet: true});
  sourceType = type;
  sourceLabel = label;
  rtspStreamId = type === "rtsp" ? rtspStreamId : null;
  sessionId = createSessionId();
  lastPayload = null;
  previousDetections = [];
  targetDetections = [];
  detectionTransitionStartedAt = 0;
  resetGuidesForSource();
  resetMetricValues();
  ui.sourceName.textContent = label;
  ui.sourceState.className = "source-badge ready";
  ui.sourceState.innerHTML = `<i></i>${type === "image" ? "Image ready" : type === "video" ? "Video ready" : type === "camera" ? "USB ready" : "RTSP ready"}`;
  ui.runButton.disabled = false;
  ui.resetCounts.disabled = false;
  setRunButton(type === "image" ? "Analyze image" : "Start analysis", false);
}

function showFile(file) {
  clearViewer();
  objectUrl = URL.createObjectURL(file);
  media = sourceType === "video" ? document.createElement("video") : document.createElement("img");
  media.className = "media";
  media.src = objectUrl;
  media.alt = sourceType === "image" ? `Uploaded source: ${file.name}` : "";
  if (sourceType === "video") {
    media.controls = true;
    media.muted = true;
    media.playsInline = true;
    media.preload = "metadata";
    media.addEventListener("loadedmetadata", onMediaReady, {once: true});
    media.addEventListener("ended", () => stopLive({pauseVideo: false}));
    media.addEventListener("error", () => setNotice("This browser could not play the selected video format.", "error"), {once: true});
  } else {
    media.addEventListener("load", onMediaReady, {once: true});
    media.addEventListener("error", () => setNotice("This browser could not read the selected image.", "error"), {once: true});
  }
  mountMedia();
  setNotice("Source ready. Draw and save the required guides.", "success");
}

function showLiveStream(path, alt) {
  clearViewer();
  media = document.createElement("img");
  media.className = "media";
  media.alt = alt || sourceLabel;
  media.addEventListener("load", onMediaReady, {once: true});
  media.addEventListener("error", () => setNotice("The live preview stream stopped.", "error"), {once: true});
  mountMedia();
  media.src = `${path}${path.includes("?") ? "&" : "?"}t=${Date.now()}`;
}

function mountMedia() {
  const wrap = document.createElement("div");
  wrap.className = "media-wrap";
  frameCanvas = document.createElement("canvas");
  frameCanvas.className = "analysis-frame";
  frameContext = frameCanvas.getContext("2d", {alpha: false});
  overlay = document.createElement("canvas");
  overlay.className = "overlay";
  wrap.append(media, frameCanvas, overlay);
  ui.stage.replaceChildren(wrap);
  resizeObserver?.disconnect();
  resizeObserver = new ResizeObserver(resizeOverlay);
  resizeObserver.observe(wrap);
  updateFeatureUI();
  renderAreaList();
  updateEditorMode();
}

function onMediaReady() {
  resizeOverlay();
  drawOverlay();
}

function clearViewer() {
  resizeObserver?.disconnect();
  resizeObserver = null;
  if (media) {
    if (media.tagName === "VIDEO") media.pause();
    media.removeAttribute("src");
    media.load?.();
  }
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
  media = null;
  frameCanvas = null;
  frameContext = null;
  analysisFrameActive = false;
  overlay = null;
  if (overlayAnimationFrame !== null) {
    cancelAnimationFrame(overlayAnimationFrame);
    overlayAnimationFrame = null;
  }
}

async function toggleAnalysis() {
  if (running) {
    stopLive({pauseVideo: true});
    return;
  }
  const validation = validateConfiguration();
  if (validation) {
    setNotice(validation, "error");
    return;
  }
  if (sourceType === "image") {
    await analyzeImage();
  } else {
    await startLive();
  }
}

async function analyzeImage() {
  setRunBusy(true, "Analyzing…");
  setNotice("Running vehicle detection on the image…");
  try {
    const result = await sendCurrentFrame();
    await displayAnalysisFrame(result.frame);
    applyPayload(result.payload);
    setNotice(`Analysis complete. ${result.payload.detections.length} vehicle${result.payload.detections.length === 1 ? "" : "s"} detected.`, "success");
  } catch (error) {
    setNotice(error.message, "error");
  } finally {
    setRunBusy(false, "Analyze image");
  }
}

async function startLive() {
  if (sourceType === "video") {
    try {
      await media.play();
    } catch {
      setNotice("Press Play in the video, then start analysis again.", "error");
      return;
    }
  }
  running = true;
  activeRunId += 1;
  const runId = activeRunId;
  lastFrameCompletedAt = 0;
  measuredFps = 0;
  sessionId = createSessionId();
  setRunButton("Stop analysis", true);
  ui.sourceState.className = "source-badge live";
  ui.sourceState.innerHTML = "<i></i>Live";
  setNotice("Live analysis is running. Line totals accumulate until reset.", "success");
  scheduleNextFrame(0, runId);
}

function stopLive({pauseVideo = true, quiet = false} = {}) {
  running = false;
  activeRunId += 1;
  requestInFlight = false;
  if (captureTimer) window.clearTimeout(captureTimer);
  captureTimer = null;
  if (pauseVideo && sourceType === "video" && media && !media.paused) media.pause();
  hideAnalysisFrame();
  if (sourceType) {
    setRunButton(sourceType === "image" ? "Analyze image" : "Start analysis", false);
    ui.sourceState.className = "source-badge ready";
    ui.sourceState.innerHTML = `<i></i>${sourceType === "image" ? "Image ready" : sourceType === "video" ? "Video ready" : sourceType === "camera" ? "USB ready" : "RTSP ready"}`;
  }
  if (!quiet && sourceType && sourceType !== "image") setNotice("Analysis stopped. Counts are preserved until reset.");
}

function scheduleNextFrame(delay, runId) {
  if (!running || runId !== activeRunId) return;
  captureTimer = window.setTimeout(() => processLiveFrame(runId), delay);
}

async function processLiveFrame(runId) {
  if (!running || runId !== activeRunId || requestInFlight) return;
  requestInFlight = true;
  const started = performance.now();
  try {
    let result;
    if (sourceType === "rtsp" || sourceType === "camera") {
      result = await sendSourceFrame(sourceType);
    } else {
      result = await sendCurrentFrame();
    }
    if (!running || runId !== activeRunId) return;
    await displayAnalysisFrame(result.frame);
    if (!running || runId !== activeRunId) return;
    applyPayload(result.payload);
  } catch (error) {
    stopLive({pauseVideo: true, quiet: true});
    setNotice(error.message, "error");
    return;
  } finally {
    requestInFlight = false;
  }
  const targetPeriod = 1000 / Math.max(1, window.TRAFFIC_CONFIG.targetFps || 15);
  scheduleNextFrame(Math.max(0, targetPeriod - (performance.now() - started)), runId);
}

async function sendCurrentFrame() {
  const blob = await captureFrame();
  const payload = await sendFrameBlob(blob);
  return {payload, frame: blob};
}

async function sendSourceFrame(type) {
  const endpoint = type === "rtsp" ? `/api/rtsp-frame/${encodeURIComponent(rtspStreamId)}` : "/api/camera-frame";
  const response = await fetch(endpoint, {cache: "no-store"});
  if (!response.ok) {
    const payload = await readJson(response);
    throw new Error(payload.detail || "Could not read the latest camera frame.");
  }
  const blob = await response.blob();
  const payload = await sendFrameBlob(blob);
  return {payload, frame: blob};
}

async function sendFrameBlob(blob) {
  const form = new FormData();
  form.append("frame", blob, "frame.jpg");
  appendAnalysisFields(form);
  const response = await fetch("/api/detect-frame", {method: "POST", body: form});
  const payload = await readJson(response);
  if (!response.ok) throw new Error(payload.detail || "Detection failed.");
  return payload;
}

function appendAnalysisFields(form) {
  form.append("session_id", sessionId);
  form.append("features", JSON.stringify(enabledFeatures()));
  form.append("areas", JSON.stringify(savedAreas().map((area) => ({id: area.id, name: area.name, points: area.savedPoints}))));
  form.append("line", JSON.stringify(line));
  form.append("conf_threshold", ui.confidenceInput.value);
}

async function captureFrame() {
  const sourceWidth = media?.videoWidth || media?.naturalWidth;
  const sourceHeight = media?.videoHeight || media?.naturalHeight;
  if (!sourceWidth || !sourceHeight) throw new Error("The source has not produced a readable frame yet.");
  const scale = Math.min(1, MAX_CAPTURE_SIDE / Math.max(sourceWidth, sourceHeight));
  captureCanvas.width = Math.max(1, Math.round(sourceWidth * scale));
  captureCanvas.height = Math.max(1, Math.round(sourceHeight * scale));
  captureContext.drawImage(media, 0, 0, captureCanvas.width, captureCanvas.height);
  const blob = await new Promise((resolve) => captureCanvas.toBlob(resolve, "image/jpeg", .84));
  if (!blob) throw new Error("Could not capture the current frame.");
  return blob;
}

async function displayAnalysisFrame(blob) {
  if (!frameCanvas || !frameContext) return;
  let source;
  let closeSource = false;
  if (globalThis.createImageBitmap) {
    source = await createImageBitmap(blob);
    closeSource = true;
  } else {
    const url = URL.createObjectURL(blob);
    source = new Image();
    source.src = url;
    await source.decode();
    URL.revokeObjectURL(url);
  }
  frameCanvas.width = source.width || source.naturalWidth;
  frameCanvas.height = source.height || source.naturalHeight;
  frameContext.clearRect(0, 0, frameCanvas.width, frameCanvas.height);
  frameContext.drawImage(source, 0, 0, frameCanvas.width, frameCanvas.height);
  if (closeSource) source.close();
  frameCanvas.classList.add("active");
  media?.classList.add("analysis-hidden");
  analysisFrameActive = true;
  resizeOverlay();
}

function hideAnalysisFrame() {
  analysisFrameActive = false;
  frameCanvas?.classList.remove("active");
  media?.classList.remove("analysis-hidden");
}

function applyPayload(payload) {
  const now = performance.now();
  previousDetections = smoothDetectionsAt(now);
  targetDetections = payload.detections || [];
  detectionTransitionStartedAt = now;
  detectionTransitionDuration = Math.max(
    80,
    Math.min(220, 1000 / Math.max(1, window.TRAFFIC_CONFIG.targetFps || 15) * 1.25),
  );
  lastPayload = payload;
  if (running) {
    if (lastFrameCompletedAt) {
      const instantFps = 1000 / Math.max(1, now - lastFrameCompletedAt);
      measuredFps = measuredFps ? measuredFps * .82 + instantFps * .18 : instantFps;
      ui.sourceState.innerHTML = `<i></i>Live · analysis ${measuredFps.toFixed(1)} FPS`;
    }
    lastFrameCompletedAt = now;
  }
  updateMetrics(payload);
  drawOverlay();
  scheduleOverlayAnimation();
}

function scheduleOverlayAnimation() {
  if (overlayAnimationFrame === null) {
    overlayAnimationFrame = requestAnimationFrame(renderOverlayFrame);
  }
}

function renderOverlayFrame(now) {
  overlayAnimationFrame = null;
  if (!overlay) return;
  drawOverlay(now);
  const transitionActive = now - detectionTransitionStartedAt < detectionTransitionDuration;
  if (running || transitionActive) scheduleOverlayAnimation();
}

function detectionKey(item, index) {
  return item.track_id !== null && item.track_id !== undefined
    ? `track:${item.track_id}`
    : `detection:${item.label || "unknown"}:${index}`;
}

function smoothDetectionsAt(now) {
  if (!targetDetections.length) return [];
  // During live analysis the displayed canvas is the exact frame submitted to
  // Hailo, so detections must remain locked to that frame rather than being
  // animated independently of the image.
  if (analysisFrameActive) return targetDetections;
  if (!previousDetections.length || !detectionTransitionStartedAt) return targetDetections;
  const progress = clamp((now - detectionTransitionStartedAt) / detectionTransitionDuration, 0, 1);
  const previousByKey = new Map(previousDetections.map((item, index) => [detectionKey(item, index), item]));
  return targetDetections.map((target, index) => {
    const previous = previousByKey.get(detectionKey(target, index));
    if (!previous) return target;
    return {
      ...target,
      xyxy: target.xyxy.map((value, coordinate) => previous.xyxy[coordinate] + (value - previous.xyxy[coordinate]) * progress),
      trail: interpolateTrail(previous.trail, target.trail, progress),
    };
  });
}

function interpolateTrail(previousTrail = [], targetTrail = [], progress) {
  if (!targetTrail.length || !previousTrail.length) return targetTrail;
  const previousLast = previousTrail.length - 1;
  const targetLast = Math.max(1, targetTrail.length - 1);
  return targetTrail.map((point, index) => {
    const previousIndex = Math.min(previousLast, Math.round(index * previousLast / targetLast));
    const previousPoint = previousTrail[previousIndex];
    return [
      previousPoint[0] + (point[0] - previousPoint[0]) * progress,
      previousPoint[1] + (point[1] - previousPoint[1]) * progress,
    ];
  });
}

function enabledFeatures() {
  return [
    ui.featureArea.checked && "area",
    ui.featureTrack.checked && "track",
    ui.featureLine.checked && "line",
  ].filter(Boolean);
}

function validateConfiguration() {
  const features = enabledFeatures();
  if (!features.length) return "Enable at least one analytics function.";
  if (!media || !sourceType) return "Choose an image, video, USB camera, or RTSP stream first.";
  const editingArea = areas.find((area) => area.editing || area.dirty);
  if (features.includes("area") && editingArea) return `Save ${editingArea.name} before starting analysis.`;
  if (features.includes("area") && !savedAreas().length) return "Save at least one traffic count area before starting analysis.";
  if (features.includes("line") && line.length !== 2) return "Draw exactly two points to finish the crossing line.";
  return null;
}

function onFeatureChanged(changed) {
  if (!enabledFeatures().length) {
    changed.checked = true;
    setNotice("At least one analytics function must stay enabled.", "error");
  } else {
    stopLive({pauseVideo: true, quiet: true});
    if (!ui.featureLine.checked) lineDrawing = false;
    resetSessionState();
    setNotice("Analytics selection updated. Tracking and counts were reset.");
  }
  updateFeatureUI();
  renderAreaList();
  updateEditorMode();
  drawOverlay();
}

function updateFeatureUI() {
  ui.areaMetricCard.classList.toggle("disabled", !ui.featureArea.checked);
  ui.trackMetricCard.classList.toggle("disabled", !ui.featureTrack.checked);
  ui.lineMetricCard.classList.toggle("disabled", !ui.featureLine.checked);
  ui.areaGuideCard.classList.toggle("disabled", !ui.featureArea.checked);
  ui.lineGuideCard.classList.toggle("disabled", !ui.featureLine.checked);
  ui.addArea.disabled = !ui.featureArea.checked || !media || areas.some((area) => area.editing);
  ui.drawLine.disabled = !ui.featureLine.checked || !media;
  ui.clearLine.disabled = !ui.featureLine.checked || !media || !line.length;
  ui.areaEditorActions.hidden = !ui.featureArea.checked;
  ui.areaList.hidden = !ui.featureArea.checked;
  if (!ui.featureTrack.checked) { ui.trackMetric.textContent = "—"; ui.trackBreakdown.textContent = "Vehicle tracking disabled"; }
  if (!ui.featureLine.checked) { ui.lineMetric.textContent = "—"; ui.lineBreakdown.textContent = "Line crossing disabled"; }
  if (lastPayload) {
    updateMetrics(lastPayload);
  } else {
    if (ui.featureTrack.checked) { ui.trackMetric.textContent = sourceType ? "0" : "—"; ui.trackBreakdown.textContent = sourceType ? "No active tracks" : "Vehicle tracking enabled"; }
    if (ui.featureLine.checked) { ui.lineMetric.textContent = sourceType ? "0" : "—"; ui.lineBreakdown.textContent = "A→B 0 · B→A 0"; }
  }
}

function resetGuidesForSource() {
  areas = [];
  activeAreaId = null;
  dragIndex = -1;
  line = [];
  lineDrawing = false;
  addTrafficArea({quiet: true});
  updateGuideUI();
}

function addTrafficArea({quiet = false} = {}) {
  if (!media && sourceType === null) {
    if (!quiet) setNotice("Choose a source before adding an area.", "error");
    return;
  }
  const editingArea = areas.find((area) => area.editing);
  if (editingArea) {
    if (!quiet) setNotice(`Save ${editingArea.name} before adding another area.`, "error");
    return;
  }
  stopLive({pauseVideo: true, quiet: true});
  lineDrawing = false;
  const number = areas.length + 1;
  const area = {
    id: `area-${Date.now()}-${number}`,
    name: `Area ${number}`,
    points: [],
    savedPoints: [],
    dirty: true,
    editing: true,
  };
  areas.push(area);
  activeAreaId = area.id;
  invalidateAnalysis();
  renderAreaList();
  updateGuideUI();
  updateEditorMode();
  drawOverlay();
  if (!quiet) setAreaNotice();
}

function activeArea() {
  return areas.find((area) => area.id === activeAreaId) || null;
}

function savedAreas() {
  return areas.filter((area) => area.savedPoints.length >= 3 && !area.dirty && !area.editing);
}

function areaStateLabel(area) {
  if (area.editing) return area.points.length ? `Editing · ${area.points.length} point${area.points.length === 1 ? "" : "s"}` : "Editing · empty";
  return area.savedPoints.length >= 3 ? `Saved · ${area.savedPoints.length} points` : "Draft";
}

function renderAreaList() {
  ui.areaList.replaceChildren();
  const editingArea = areas.find((area) => area.editing);
  ui.addArea.disabled = !ui.featureArea.checked || !media || Boolean(editingArea);
  const current = activeArea();
  const editable = Boolean(current?.editing && ui.featureArea.checked && media);
  ui.undoPoint.disabled = !editable || !current.points.length;
  ui.clearArea.disabled = !editable || !current.points.length;
  ui.fullFrameArea.disabled = !editable;
  if (!areas.length) {
    const empty = document.createElement("p");
    empty.textContent = "No areas yet.";
    ui.areaList.append(empty);
    renderAreaResults();
    return;
  }
  areas.forEach((area, index) => {
    const card = document.createElement("article");
    card.className = `area-row${area.id === activeAreaId ? " active" : ""}`;
    card.style.setProperty("--area-color", AREA_COLORS[index % AREA_COLORS.length]);

    const header = document.createElement("button");
    header.type = "button";
    header.className = "area-select";
    const headerName = document.createElement("span");
    headerName.textContent = area.name;
    const headerState = document.createElement("small");
    headerState.textContent = areaStateLabel(area);
    header.append(headerName, headerState);
    header.addEventListener("click", () => {
      activeAreaId = area.id;
      renderAreaList();
      updateEditorMode();
      drawOverlay();
      setAreaNotice();
    });

    const name = document.createElement("input");
    name.className = "area-name";
    name.value = area.name;
    name.maxLength = 80;
    name.readOnly = !area.editing;
    name.setAttribute("aria-label", `${area.name} name`);
    name.addEventListener("focus", () => { activeAreaId = area.id; drawOverlay(); });
    name.addEventListener("input", () => {
      area.name = name.value.trim() || `Area ${index + 1}`;
      area.dirty = true;
      invalidateAnalysis();
      updateGuideUI();
      renderAreaResults();
      drawOverlay();
    });

    const actions = document.createElement("div");
    actions.className = "area-row-actions";
    const edit = document.createElement("button");
    edit.type = "button";
    edit.textContent = "Edit";
    edit.disabled = area.editing || Boolean(editingArea && editingArea.id !== area.id);
    edit.addEventListener("click", () => editArea(area.id));
    const save = document.createElement("button");
    save.type = "button";
    save.className = "primary";
    save.textContent = "Save";
    save.disabled = !area.editing;
    save.addEventListener("click", () => saveArea(area.id));
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Remove";
    remove.addEventListener("click", () => removeArea(area.id));
    actions.append(edit, save, remove);
    card.append(header, name, actions);
    ui.areaList.append(card);
  });
  renderAreaResults();
}

// Match the RK3576 traffic-combination result logic: keep one visible result
// for every saved area and join incoming counts by the area's stable ID.
function renderAreaResults() {
  ui.areaResultList.replaceChildren();
  if (!ui.featureArea.checked) {
    const empty = document.createElement("span");
    empty.className = "area-result-empty";
    empty.textContent = "Area occupancy disabled";
    ui.areaResultList.append(empty);
    return;
  }

  const saved = savedAreas();
  if (!saved.length) {
    const empty = document.createElement("span");
    empty.className = "area-result-empty";
    empty.textContent = "No saved areas";
    ui.areaResultList.append(empty);
    return;
  }

  const countById = new Map((lastPayload?.area_counts || []).map((area) => [area.id, area.count]));
  saved.forEach((area) => {
    const index = areas.findIndex((candidate) => candidate.id === area.id);
    const item = document.createElement("div");
    item.className = "area-result-item";
    item.style.setProperty("--area-color", AREA_COLORS[Math.max(0, index) % AREA_COLORS.length]);

    const label = document.createElement("span");
    label.className = "area-result-name";
    label.textContent = area.name;
    const value = document.createElement("div");
    value.className = "area-result-value";
    if (countById.has(area.id)) {
      const count = countById.get(area.id);
      const number = document.createElement("strong");
      number.textContent = count;
      const unit = document.createElement("small");
      unit.textContent = count === 1 ? "vehicle" : "vehicles";
      value.setAttribute("aria-label", `${area.name}: ${count} ${unit.textContent}`);
      value.append(number, unit);
    } else {
      const waiting = document.createElement("span");
      waiting.className = "area-result-waiting";
      waiting.textContent = "Waiting";
      value.append(waiting);
    }
    item.append(label, value);
    ui.areaResultList.append(item);
  });
}

function editArea(id) {
  const area = areas.find((item) => item.id === id);
  const editingArea = areas.find((item) => item.editing && item.id !== id);
  if (!area || editingArea) {
    if (editingArea) setNotice(`Save ${editingArea.name} before editing another area.`, "error");
    return;
  }
  stopLive({pauseVideo: true, quiet: true});
  lineDrawing = false;
  activeAreaId = id;
  area.points = clonePoints(area.savedPoints);
  area.editing = true;
  area.dirty = false;
  invalidateAnalysis();
  renderAreaList();
  updateEditorMode();
  drawOverlay();
  setAreaNotice();
}

function saveArea(id) {
  const area = areas.find((item) => item.id === id);
  if (!area) return;
  if (area.points.length < 3) return setNotice(`${area.name} needs at least three points before saving.`, "error");
  if (polygonArea(area.points) < .00001) return setNotice(`${area.name} is too small or has invalid points.`, "error");
  area.savedPoints = clonePoints(area.points);
  area.dirty = false;
  area.editing = false;
  resetSessionState();
  renderAreaList();
  updateGuideUI();
  updateEditorMode();
  drawOverlay();
  setNotice(`${area.name} saved.`, "success");
}

function removeArea(id) {
  const area = areas.find((item) => item.id === id);
  areas = areas.filter((item) => item.id !== id);
  if (activeAreaId === id) activeAreaId = areas[0]?.id || null;
  invalidateAnalysis();
  renderAreaList();
  updateGuideUI();
  updateEditorMode();
  drawOverlay();
  setNotice(`${area?.name || "Area"} removed.`);
}

function undoAreaPoint() {
  const area = activeArea();
  if (!area?.editing) return setAreaNotice();
  area.points.pop();
  markAreaDirty(area);
  invalidateAnalysis();
  renderAreaList();
  updateGuideUI();
  drawOverlay();
  setAreaNotice();
}

function clearActiveArea() {
  const area = activeArea();
  if (!area?.editing) return setAreaNotice();
  area.points = [];
  markAreaDirty(area);
  invalidateAnalysis();
  renderAreaList();
  updateGuideUI();
  drawOverlay();
  setAreaNotice();
}

function fillActiveArea() {
  const area = activeArea();
  if (!area?.editing) return setAreaNotice();
  area.points = clonePoints(FULL_FRAME_AREA);
  markAreaDirty(area);
  invalidateAnalysis();
  renderAreaList();
  updateGuideUI();
  drawOverlay();
  setAreaNotice();
}

function beginLineDrawing() {
  if (!media) return setNotice("Choose a source before drawing the counting line.", "error");
  stopLive({pauseVideo: true, quiet: true});
  line = [];
  lineDrawing = true;
  invalidateAnalysis();
  updateGuideUI();
  updateEditorMode();
  drawOverlay();
  setNotice("Click two points on the video to place the counting line.");
}

function clearCountingLine() {
  stopLive({pauseVideo: true, quiet: true});
  line = [];
  lineDrawing = false;
  resetSessionState();
  updateGuideUI();
  updateEditorMode();
  setNotice("Counting line cleared.");
}

function editorPointerDown(event) {
  if (!overlay || event.target !== overlay) return;
  const point = eventPoint(event);
  if (lineDrawing) {
    event.preventDefault();
    line.push(point);
    if (line.length === 2) {
      lineDrawing = false;
      resetSessionState();
      setNotice("Counting line ready. Line totals were reset.", "success");
    }
    updateGuideUI();
    updateEditorMode();
    drawOverlay();
    return;
  }
  const area = activeArea();
  if (!ui.featureArea.checked || !area?.editing) return;
  event.preventDefault();
  dragIndex = nearestPoint(area.points, point);
  if (dragIndex === -1) {
    area.points.push(point);
    dragIndex = area.points.length - 1;
  }
  overlay.setPointerCapture?.(event.pointerId);
  updateAreaPoint(area, dragIndex, point, false);
}

function editorPointerMove(event) {
  if (dragIndex < 0) return;
  const area = activeArea();
  if (!area?.editing) return;
  updateAreaPoint(area, dragIndex, eventPoint(event), false);
}

function editorPointerUp(event) {
  if (dragIndex < 0) return;
  const area = activeArea();
  dragIndex = -1;
  if (overlay?.hasPointerCapture?.(event.pointerId)) overlay.releasePointerCapture(event.pointerId);
  if (area) {
    renderAreaList();
    updateGuideUI();
    setAreaNotice();
  }
}

function updateAreaPoint(area, index, point, render = true) {
  area.points[index] = point;
  markAreaDirty(area);
  invalidateAnalysis();
  if (render) renderAreaList();
  drawOverlay();
}

function eventPoint(event) {
  const rect = overlay.getBoundingClientRect();
  return {x: clamp((event.clientX - rect.left) / rect.width), y: clamp((event.clientY - rect.top) / rect.height)};
}

function nearestPoint(points, point) {
  let nearest = -1;
  let distance = 18;
  points.forEach((candidate, index) => {
    const next = Math.hypot((candidate.x - point.x) * overlay.width, (candidate.y - point.y) * overlay.height);
    if (next < distance) { nearest = index; distance = next; }
  });
  return nearest;
}

function setAreaNotice() {
  const area = activeArea();
  if (!area) return setNotice("Add a traffic count area.");
  if (!area.editing) return setNotice(`${area.name} is saved. Click Edit to change it.`);
  if (!area.points.length) return setNotice(`Click the video to start drawing ${area.name}.`);
  if (area.points.length < 3) return setNotice(`${area.name} needs ${3 - area.points.length} more point${area.points.length === 2 ? "" : "s"}.`);
  setNotice(`${area.name} draft has ${area.points.length} points. Save it before analysis.`);
}

function markAreaDirty(area) {
  area.dirty = !samePoints(area.points, area.savedPoints);
}

function invalidateAnalysis() {
  lastPayload = null;
  previousDetections = [];
  targetDetections = [];
  detectionTransitionStartedAt = 0;
  resetMetricValues();
}

function updateEditorMode() {
  const areaEditing = ui.featureArea.checked && Boolean(activeArea()?.editing);
  const editing = Boolean(media && (lineDrawing || areaEditing));
  ui.stage.classList.toggle("drawing", editing);
  ui.areaGuideCard.classList.toggle("active", areaEditing && !lineDrawing);
  ui.lineGuideCard.classList.toggle("active", lineDrawing);
}

function updateGuideUI() {
  const saved = savedAreas().length;
  const editing = areas.find((area) => area.editing);
  ui.areaGuideState.textContent = editing ? `${saved} saved · editing ${editing.name}` : saved ? `${saved} saved area${saved === 1 ? "" : "s"}` : "No saved areas";
  ui.lineGuideState.textContent = lineDrawing ? `${line.length} of 2 points` : line.length === 2 ? "2-point line ready" : "Line not set";
  updateFeatureUI();
}

async function resetAnalysis() {
  stopLive({pauseVideo: true, quiet: true});
  try {
    const form = new FormData(); form.append("session_id", sessionId);
    await fetch("/api/reset", {method: "POST", body: form});
  } catch { /* A new session below still guarantees local reset. */ }
  resetSessionState();
  setNotice("Tracking IDs and line totals reset.", "success");
}

function resetSessionState() {
  sessionId = createSessionId();
  lastPayload = null;
  previousDetections = [];
  targetDetections = [];
  detectionTransitionStartedAt = 0;
  resetMetricValues();
  drawOverlay();
}

function resetMetricValues() {
  ui.trackMetric.textContent = ui.featureTrack.checked ? "0" : "—";
  ui.lineMetric.textContent = ui.featureLine.checked ? "0" : "—";
  ui.trackBreakdown.textContent = ui.featureTrack.checked ? "No active tracks" : "Vehicle tracking disabled";
  ui.lineBreakdown.textContent = ui.featureLine.checked ? "A→B 0 · B→A 0" : "Line crossing disabled";
  renderAreaResults();
}

function updateMetrics(payload) {
  if (ui.featureArea.checked) {
    renderAreaResults();
  }
  if (ui.featureTrack.checked) {
    ui.trackMetric.textContent = payload.detections?.length ?? 0;
    ui.trackBreakdown.textContent = payload.detections?.length ? "Active vehicle tracks" : "No active tracks";
  }
  if (ui.featureLine.checked) {
    ui.lineMetric.textContent = payload.line_count?.total ?? 0;
    ui.lineBreakdown.textContent = `A→B ${payload.line_count?.forward ?? 0} · B→A ${payload.line_count?.reverse ?? 0}`;
  }
}

function resizeOverlay() {
  if (!media || !overlay) return;
  const rect = media.getBoundingClientRect();
  const width = Math.round(rect.width);
  const height = Math.round(rect.height);
  if (!width || !height) return;
  if (overlay.width !== width || overlay.height !== height) {
    overlay.width = width;
    overlay.height = height;
    overlay.style.width = `${width}px`;
    overlay.style.height = `${height}px`;
  }
  drawOverlay();
}

function drawOverlay(now = performance.now()) {
  if (!overlay) return;
  const ctx = overlay.getContext("2d");
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (ui.featureArea.checked) areas.forEach((area, index) => drawAreaGuide(ctx, area, index));
  if (ui.featureLine.checked) drawLineGuide(ctx);
  if (lastPayload && !lineDrawing && !areas.some((area) => area.editing)) drawDetections(ctx, smoothDetectionsAt(now));
}

function drawAreaGuide(ctx, area, index) {
  if (!area.points.length) return;
  const color = AREA_COLORS[index % AREA_COLORS.length];
  const active = area.id === activeAreaId;
  ctx.save();
  ctx.beginPath();
  area.points.forEach((point, pointIndex) => pointIndex ? ctx.lineTo(point.x * overlay.width, point.y * overlay.height) : ctx.moveTo(point.x * overlay.width, point.y * overlay.height));
  if (area.points.length >= 3) ctx.closePath();
  if (area.points.length >= 3) { ctx.fillStyle = hexToRgba(color, active ? .18 : .10); ctx.fill(); }
  ctx.strokeStyle = color; ctx.lineWidth = active ? 3 : 2; ctx.stroke();
  const first = area.points[0];
  drawPill(ctx, area.name, first.x * overlay.width, Math.max(11, first.y * overlay.height - 13), color);
  area.points.forEach((point, pointIndex) => drawHandle(ctx, point, color, active && area.editing ? pointIndex + 1 : null));
  ctx.restore();
}

function drawLineGuide(ctx) {
  if (!line.length) return;
  ctx.save();
  ctx.strokeStyle = "#ffbd59"; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(line[0].x * overlay.width, line[0].y * overlay.height);
  if (line.length === 2) ctx.lineTo(line[1].x * overlay.width, line[1].y * overlay.height);
  ctx.stroke();
  line.forEach((point, index) => drawHandle(ctx, point, "#ffbd59", index + 1));
  if (line.length === 2) drawLineSides(ctx);
  ctx.restore();
}

function drawLineSides(ctx) {
  const a = {x: line[0].x * overlay.width, y: line[0].y * overlay.height};
  const b = {x: line[1].x * overlay.width, y: line[1].y * overlay.height};
  const length = Math.hypot(b.x - a.x, b.y - a.y) || 1;
  const normal = {x: -(b.y - a.y) / length, y: (b.x - a.x) / length};
  const middle = {x: (a.x + b.x) / 2, y: (a.y + b.y) / 2};
  drawPill(ctx, "A", middle.x - normal.x * 18, middle.y - normal.y * 18, "#ffbd59");
  drawPill(ctx, "B", middle.x + normal.x * 18, middle.y + normal.y * 18, "#ffbd59");
}

function drawHandle(ctx, point, color, label) {
  const x = point.x * overlay.width, y = point.y * overlay.height;
  ctx.beginPath(); ctx.arc(x, y, 5, 0, Math.PI * 2); ctx.fillStyle = "#08110f"; ctx.fill(); ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.stroke();
  if (label) drawPill(ctx, String(label), x + 8, y - 8, color);
}

function drawPill(ctx, text, x, y, color) {
  ctx.font = "700 10px system-ui";
  const width = ctx.measureText(text).width + 10;
  ctx.fillStyle = color; ctx.fillRect(x - width / 2, y - 8, width, 16);
  ctx.fillStyle = "#07110e"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(text, x, y); ctx.textAlign = "start";
}

function drawDetections(ctx, detections) {
  for (const item of detections) {
    const [x1, y1, x2, y2] = item.xyxy.map((value, index) => value * (index % 2 ? overlay.height : overlay.width));
    if (item.trail?.length > 1) {
      ctx.beginPath();
      item.trail.forEach(([x, y], index) => index ? ctx.lineTo(x * overlay.width, y * overlay.height) : ctx.moveTo(x * overlay.width, y * overlay.height));
      ctx.strokeStyle = "#64c8ff"; ctx.lineWidth = 2; ctx.stroke();
    }
    ctx.strokeStyle = "#eef8f4"; ctx.lineWidth = 2; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = `${item.track_id ? `#${item.track_id} ` : ""}${titleCase(item.label)} ${Math.round(item.score * 100)}%`;
    ctx.font = "700 10px system-ui";
    const labelWidth = ctx.measureText(label).width + 10;
    const labelY = Math.max(0, y1 - 19);
    ctx.fillStyle = "rgba(7, 16, 14, .9)"; ctx.fillRect(x1, labelY, labelWidth, 19);
    ctx.fillStyle = "#f1f7f4"; ctx.textBaseline = "middle"; ctx.fillText(label, x1 + 5, labelY + 10);
  }
}

function toggleAdvanced() {
  const open = ui.advancedToggle.getAttribute("aria-expanded") === "true";
  ui.advancedToggle.setAttribute("aria-expanded", String(!open));
  ui.advancedContent.hidden = open;
}

function setRunButton(label, isRunning) {
  ui.runButton.classList.toggle("running", isRunning);
  ui.runButton.querySelector("span").textContent = label;
  ui.runButton.disabled = !sourceType;
}

function setRunBusy(busy, label) {
  ui.runButton.disabled = busy;
  ui.runButton.querySelector("span").textContent = label;
}

function setBusy(button, busy, label) {
  button.disabled = busy;
  const strong = button.querySelector("strong");
  if (strong) strong.textContent = label;
  else button.textContent = label;
}

function setNotice(message, type = "info") {
  ui.status.className = `notice ${type === "info" ? "" : type}`.trim();
  ui.status.querySelector("span").textContent = message;
}

async function readJson(response) {
  try { return await response.json(); }
  catch { return {}; }
}

function safeCameraName(source) {
  try { return `RTSP · ${new URL(source).hostname}`; }
  catch { return "RTSP camera"; }
}

function clonePoints(points) { return points.map((point) => ({...point})); }
function samePoints(left, right) {
  return left.length === right.length && left.every((point, index) => {
    const candidate = right[index];
    return candidate && Math.abs(point.x - candidate.x) < .0001 && Math.abs(point.y - candidate.y) < .0001;
  });
}
function polygonArea(points) {
  if (points.length < 3) return 0;
  return Math.abs(points.reduce((sum, point, index) => {
    const next = points[(index + 1) % points.length];
    return sum + point.x * next.y - next.x * point.y;
  }, 0)) / 2;
}
function clamp(value) { return Math.min(1, Math.max(0, value)); }
function hexToRgba(hex, alpha) {
  const value = hex.replace("#", "");
  return `rgba(${parseInt(value.slice(0, 2), 16)}, ${parseInt(value.slice(2, 4), 16)}, ${parseInt(value.slice(4, 6), 16)}, ${alpha})`;
}
function titleCase(value) { return String(value || "vehicle").replace(/\b\w/g, (letter) => letter.toUpperCase()); }
