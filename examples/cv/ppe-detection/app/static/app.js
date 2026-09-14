const $ = (selector) => document.querySelector(selector);
const ui = {
  file: $("#fileInput"), camera: $("#cameraButton"), rtspInput: $("#rtspInput"), rtspButton: $("#rtspButton"),
  run: $("#runButton"), stage: $("#stage"),
  notice: $("#notice"), source: $("#sourceName"), health: $("#health"), pointCount: $("#pointCount"),
  areaState: $("#areaState"), editArea: $("#editArea"), saveArea: $("#saveArea"),
  undo: $("#undoArea"), clear: $("#clearArea"), full: $("#fullArea"),
  confidence: $("#confidence"), confidenceValue: $("#confidenceValue"), inside: $("#insideMetric"),
  compliant: $("#compliantMetric"), violation: $("#violationMetric"), outside: $("#outsideMetric"),
};
const FULL_AREA = [{x: 0, y: 0}, {x: 1, y: 0}, {x: 1, y: 1}, {x: 0, y: 1}];
const capture = document.createElement("canvas");
const captureContext = capture.getContext("2d", {alpha: false});
let media = null, overlay = null, sourceType = null, objectUrl = null, running = false, requestPending = false;
let mediaReady = false, area = [], draftArea = [], editMode = false, payload = null, dragIndex = -1, runToken = 0, rtspStreamId = null;

ui.file.addEventListener("change", chooseFile);
ui.camera.addEventListener("click", connectCamera);
ui.rtspButton.addEventListener("click", connectRtsp);
ui.rtspInput.addEventListener("keydown", (event) => { if (event.key === "Enter") connectRtsp(); });
ui.run.addEventListener("click", toggleRun);
ui.editArea.addEventListener("click", beginAreaEdit);
ui.saveArea.addEventListener("click", saveAreaEdit);
ui.undo.addEventListener("click", () => { if (editMode) { draftArea.pop(); changedArea(); } });
ui.clear.addEventListener("click", () => { if (editMode) { draftArea = []; changedArea(); } });
ui.full.addEventListener("click", () => { if (editMode) { draftArea = FULL_AREA.map((point) => ({...point})); changedArea(); } });
ui.confidence.addEventListener("input", () => { ui.confidenceValue.value = Number(ui.confidence.value).toFixed(2); });
document.querySelectorAll("input[name=ppe]").forEach((input) => input.addEventListener("change", draw));
window.addEventListener("beforeunload", stop);
checkHealth();

async function checkHealth() {
  try {
    const response = await fetch("/api/health", {cache: "no-store"});
    const data = await response.json();
    const ready = data.model_exists && data.hailo_platform_importable;
    ui.health.textContent = ready ? "Hailo ready" : data.model_exists ? "HailoRT not installed" : "PPE model missing";
    ui.health.className = `health ${ready ? "ready" : "error"}`;
  } catch { ui.health.textContent = "Service unavailable"; ui.health.className = "health error"; }
}

function chooseFile() {
  const file = ui.file.files[0];
  if (!file) return;
  const video = file.type.startsWith("video/") || /\.(mp4|mov|avi|mkv|webm)$/i.test(file.name);
  sourceType = video ? "video" : "image";
  mountMedia(video ? document.createElement("video") : document.createElement("img"));
  objectUrl = URL.createObjectURL(file);
  media.src = objectUrl;
  if (video) { media.controls = true; media.muted = true; media.playsInline = true; media.addEventListener("loadedmetadata", ready); media.addEventListener("ended", stop); }
  else media.addEventListener("load", ready);
  ui.source.textContent = file.name;
  ui.run.textContent = video ? "Start analysis" : "Analyze image";
  setNotice("Source ready. Draw a PPE detection area.");
}

function connectCamera() {
  sourceType = "camera";
  mountMedia(document.createElement("img"));
  media.addEventListener("load", ready, {once: true});
  media.addEventListener("error", () => setNotice("Could not open the USB camera. Start the app with --camera-id 0.", true), {once: true});
  media.src = `/api/camera-stream?t=${Date.now()}`;
  ui.source.textContent = "USB camera";
  ui.run.textContent = "Start analysis";
  setNotice("Connecting to USB camera…");
}

async function connectRtsp() {
  const source = ui.rtspInput.value.trim();
  if (!/^rtsps?:\/\/[^/]+/i.test(source)) { setNotice("Enter a complete RTSP URL beginning with rtsp:// or rtsps://.", true); ui.rtspInput.focus(); return; }
  ui.rtspButton.disabled = true; ui.rtspButton.textContent = "Connecting…"; setNotice("Connecting to the RTSP camera…");
  try {
    const form = new FormData(); form.append("source", source);
    const response = await fetch("/api/rtsp-connect", {method: "POST", body: form});
    const data = await response.json(); if (!response.ok) throw new Error(data.detail || "Could not connect to the RTSP camera.");
    sourceType = "rtsp"; rtspStreamId = data.stream_id; mountMedia(document.createElement("img"));
    media.addEventListener("load", ready, {once: true});
    media.addEventListener("error", () => { setNotice("The RTSP preview stream stopped. Connect again.", true); stop(); }, {once: true});
    media.src = `/api/rtsp-stream/${encodeURIComponent(rtspStreamId)}?t=${Date.now()}`;
    ui.source.textContent = safeRtspName(source); ui.run.textContent = "Start analysis";
  } catch (error) { setNotice(error.message, true); }
  finally { ui.rtspButton.disabled = false; ui.rtspButton.textContent = "Connect RTSP"; }
}

function safeRtspName(source) {
  try { const url = new URL(source); return `${url.protocol}//${url.hostname}${url.port ? `:${url.port}` : ""}${url.pathname}`; }
  catch { return "RTSP camera"; }
}

function mountMedia(element) {
  stop();
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null; payload = null; area = []; draftArea = []; editMode = false; mediaReady = false; media = element; media.className = "media"; ui.run.disabled = true;
  overlay = document.createElement("canvas"); overlay.className = "overlay";
  const wrap = document.createElement("div"); wrap.className = "media-wrap"; wrap.append(media, overlay); ui.stage.replaceChildren(wrap);
  overlay.addEventListener("pointerdown", pointerDown); overlay.addEventListener("pointermove", pointerMove);
  overlay.addEventListener("pointerup", pointerUp); overlay.addEventListener("pointercancel", pointerUp);
  new ResizeObserver(resize).observe(wrap); changedArea(); resetMetrics();
}

function ready() { mediaReady = true; resize(); ui.run.disabled = false; updateAreaControls(); setNotice("Source ready. Click Edit area to configure the PPE detection zone."); }
function resize() {
  if (!overlay || !media) return;
  const rect = media.getBoundingClientRect();
  const ratio = devicePixelRatio || 1; overlay.width = Math.max(1, Math.round(rect.width * ratio));
  overlay.height = Math.max(1, Math.round(rect.height * ratio)); overlay.style.width = `${rect.width}px`; overlay.style.height = `${rect.height}px`; draw();
}
function pointFromEvent(event) {
  const rect = overlay.getBoundingClientRect();
  return {x: Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)), y: Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height))};
}
function pointerDown(event) {
  if (!editMode || running) return;
  const point = pointFromEvent(event); const w = overlay.clientWidth, h = overlay.clientHeight;
  dragIndex = draftArea.findIndex((item) => Math.hypot((item.x - point.x) * w, (item.y - point.y) * h) < 14);
  if (dragIndex < 0) { draftArea.push(point); dragIndex = draftArea.length - 1; }
  overlay.setPointerCapture(event.pointerId); changedArea();
}
function pointerMove(event) { if (!editMode || dragIndex < 0) return; draftArea[dragIndex] = pointFromEvent(event); changedArea(); }
function pointerUp(event) { dragIndex = -1; try { overlay.releasePointerCapture(event.pointerId); } catch {} }

function beginAreaEdit() {
  if (!mediaReady || running || editMode) return;
  draftArea = area.map((point) => ({...point})); editMode = true; payload = null;
  changedArea();
  setNotice(area.length ? "Editing the saved area. Click Save area when finished." : "Edit mode active. Click the image to draw at least three points, then save.");
}

function saveAreaEdit() {
  if (!editMode) return;
  if (draftArea.length < 3) { setNotice("Draw at least three points before saving the area.", true); return; }
  area = draftArea.map((point) => ({...point})); editMode = false; dragIndex = -1;
  changedArea(); setNotice("Detection area saved. PPE analysis will use this polygon.");
}

function changedArea() {
  const visibleArea = editMode ? draftArea : area; const count = visibleArea.length;
  ui.pointCount.textContent = `${count} point${count === 1 ? "" : "s"}`;
  ui.areaState.textContent = editMode ? "Editing" : count >= 3 ? "Saved" : "Not configured";
  ui.areaState.className = editMode ? "editing-text" : count >= 3 ? "ready-text" : "";
  updateAreaControls(); draw();
}

function updateAreaControls() {
  ui.editArea.disabled = !mediaReady || editMode || running || requestPending;
  ui.saveArea.disabled = !editMode || draftArea.length < 3;
  ui.undo.disabled = !editMode || draftArea.length === 0;
  ui.clear.disabled = !editMode || draftArea.length === 0;
  ui.full.disabled = !editMode;
  overlay?.classList.toggle("editing", editMode && !running);
}

function requiredPpe() { return [...document.querySelectorAll("input[name=ppe]:checked")].map((item) => item.value); }
function validation() {
  if (!media) return "Select a source first.";
  if (editMode) return "Save the detection area before starting analysis.";
  if (area.length < 3) return "Draw an area with at least three points.";
  if (!requiredPpe().length) return "Select at least one required PPE item.";
  return null;
}
async function toggleRun() {
  if (running) { stop(); return; }
  const error = validation(); if (error) { setNotice(error, true); return; }
  if (sourceType === "image") { ui.run.disabled = true; ui.run.textContent = "Analyzing…"; await analyzeOnce(); ui.run.disabled = false; ui.run.textContent = "Analyze image"; return; }
  if (sourceType === "video") { try { await media.play(); } catch { setNotice("Press play on the video, then try again.", true); return; } }
  running = true; runToken += 1; ui.run.textContent = "Stop analysis"; ui.run.classList.add("stop"); updateAreaControls(); analyzeLoop(runToken);
}
function stop() { running = false; runToken += 1; if (ui.run) { ui.run.classList.remove("stop"); ui.run.textContent = sourceType === "image" ? "Analyze image" : "Start analysis"; } updateAreaControls(); }
async function analyzeLoop(token) {
  while (running && token === runToken) { await analyzeOnce(); if (!running) break; await new Promise((resolve) => setTimeout(resolve, 20)); }
}
async function analyzeOnce() {
  if (requestPending) return; requestPending = true; updateAreaControls();
  try {
    const form = new FormData(); form.append("area", JSON.stringify(area)); form.append("required", JSON.stringify(requiredPpe())); form.append("conf_threshold", ui.confidence.value);
    let response;
    if (sourceType === "camera") response = await fetch("/api/detect-camera-frame", {method: "POST", body: form});
    else if (sourceType === "rtsp") { form.append("stream_id", rtspStreamId); response = await fetch("/api/detect-rtsp-frame", {method: "POST", body: form}); }
    else { const blob = await captureFrame(); form.append("frame", blob, "frame.jpg"); response = await fetch("/api/detect-frame", {method: "POST", body: form}); }
    const data = await response.json(); if (!response.ok) throw new Error(data.detail || "Detection failed.");
    payload = data; applyMetrics(data.summary); draw();
    setNotice(data.summary.violations ? `${data.summary.violations} PPE violation${data.summary.violations === 1 ? "" : "s"} inside the area.` : "No PPE violations inside the area.", data.summary.violations > 0);
  } catch (error) { setNotice(error.message, true); if (running) stop(); }
  finally { requestPending = false; updateAreaControls(); }
}
function captureFrame() {
  const width = sourceType === "video" ? media.videoWidth : media.naturalWidth;
  const height = sourceType === "video" ? media.videoHeight : media.naturalHeight;
  const scale = Math.min(1, 1280 / Math.max(width, height)); capture.width = Math.round(width * scale); capture.height = Math.round(height * scale);
  captureContext.drawImage(media, 0, 0, capture.width, capture.height);
  return new Promise((resolve, reject) => capture.toBlob((blob) => blob ? resolve(blob) : reject(new Error("Could not capture the frame.")), "image/jpeg", 0.86));
}
function applyMetrics(summary) { ui.inside.textContent = summary.in_area; ui.compliant.textContent = summary.compliant; ui.violation.textContent = summary.violations; ui.outside.textContent = summary.outside; }
function resetMetrics() { applyMetrics({in_area: 0, compliant: 0, violations: 0, outside: 0}); }
function setNotice(message, error = false) { ui.notice.textContent = message; ui.notice.className = `notice ${error ? "error" : ""}`; }

function draw() {
  if (!overlay) return; const ctx = overlay.getContext("2d"); const ratio = devicePixelRatio || 1;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0); ctx.clearRect(0, 0, overlay.width / ratio, overlay.height / ratio);
  const width = overlay.clientWidth, height = overlay.clientHeight;
  const visibleArea = editMode ? draftArea : area;
  if (visibleArea.length) {
    const guideColor = editMode ? "#ffbd59" : "#21d99c";
    ctx.beginPath(); visibleArea.forEach((point, index) => index ? ctx.lineTo(point.x * width, point.y * height) : ctx.moveTo(point.x * width, point.y * height));
    if (visibleArea.length >= 3) ctx.closePath(); ctx.fillStyle = editMode ? "rgba(255, 189, 89, .13)" : "rgba(31, 217, 156, .13)"; ctx.fill(); ctx.strokeStyle = guideColor; ctx.lineWidth = 2; ctx.stroke();
    if (editMode && !running) visibleArea.forEach((point, index) => { ctx.beginPath(); ctx.arc(point.x * width, point.y * height, 6, 0, Math.PI * 2); ctx.fillStyle = "#071312"; ctx.fill(); ctx.strokeStyle = guideColor; ctx.stroke(); ctx.fillStyle = "#dffcf3"; ctx.font = "11px sans-serif"; ctx.fillText(String(index + 1), point.x * width + 9, point.y * height - 8); });
  }
  if (!payload) return;
  for (const item of payload.equipment) {
    const [x1, y1, x2, y2] = item.xyxy; ctx.strokeStyle = "rgba(250,250,250,.58)"; ctx.lineWidth = 1; ctx.strokeRect(x1 * width, y1 * height, (x2 - x1) * width, (y2 - y1) * height);
    ctx.fillStyle = "rgba(7,19,18,.8)"; ctx.font = "11px sans-serif"; ctx.fillText(item.label, x1 * width + 3, y1 * height + 12);
  }
  for (const person of payload.people) {
    const [x1, y1, x2, y2] = person.xyxy; const color = person.status === "compliant" ? "#21d99c" : person.status === "violation" ? "#ff5c68" : "#99a5a2";
    ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.strokeRect(x1 * width, y1 * height, (x2 - x1) * width, (y2 - y1) * height);
    const label = person.status === "violation" ? `Missing: ${person.missing.join(", ")}` : person.status === "compliant" ? "PPE compliant" : "Outside · ignored";
    ctx.font = "bold 12px sans-serif"; const labelWidth = ctx.measureText(label).width + 12; ctx.fillStyle = color; ctx.fillRect(x1 * width, Math.max(0, y1 * height - 22), labelWidth, 22); ctx.fillStyle = "#071312"; ctx.fillText(label, x1 * width + 6, Math.max(15, y1 * height - 7));
  }
}
