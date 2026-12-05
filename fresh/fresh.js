import {drawDetections, FrameRecognition} from "./fresh-media.js?v=4";
import {createChecklist} from "./fresh-checklist.js?v=1";
import {attachAccounts} from "./fresh-account-ui.js?v=8";
import {attachStatistics} from "./fresh-statistics.js";
import {attachAnnotations, trackHiddenDetections, trackLiveDetections} from "./fresh-annotations.js?v=1";
import {attachCalorieCalculator, estimateNutrition} from "./fresh-calories.js?v=4";

function readPreference(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}

function savePreference(key, value) {
  try { localStorage.setItem(key, value); } catch { /* The preference still applies for this visit. */ }
}

const themeButtons = document.querySelectorAll(".theme-options button");
const themeColor = document.querySelector('meta[name="theme-color"]');

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  themeColor.content = theme === "dark" ? "#303e2a" : "#95a26c";
  for (const button of themeButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.theme === theme));
  }
}

applyTheme(readPreference("fresh-theme") === "dark" ? "dark" : "light");
for (const button of themeButtons) {
  button.addEventListener("click", () => {
    applyTheme(button.dataset.theme);
    savePreference("fresh-theme", button.dataset.theme);
  });
}

const {text, detectionCount, fruitName} = freshLanguage;
const card = document.querySelector("#recognition-card");
const photoIntro = document.querySelector("#photo-intro");
const modeIntro = document.querySelector("#mode-intro");
const modeOptions = card.querySelectorAll('input[name="recognition-mode"]');
const mediaStart = document.querySelector("#media-start");
const dropCopy = document.querySelector("#drop-copy");
const chooseMedia = document.querySelector("#choose-media");
const useExample = document.querySelector("#use-example");
const mediaInput = document.querySelector("#media-input");
const uploadError = document.querySelector("#upload-error");
const analysis = document.querySelector("#analysis");
const analysisTitle = document.querySelector("#analysis-title");
const preview = document.querySelector("#analysis-preview");
const imageWrap = document.querySelector("#analysis-image-wrap");
const analysisImage = document.querySelector("#analysis-image");
const annotatedFrame = document.querySelector("#annotated-frame");
const analysisNote = document.querySelector("#analysis-note");
const videoFallback = document.querySelector("#video-fallback");
const analysisVideo = document.querySelector("#analysis-video");
const analysisCamera = document.querySelector("#analysis-camera");
const videoControls = document.querySelector("#video-controls");
const playVideo = document.querySelector("#play-video");
const seekVideo = document.querySelector("#seek-video");
const videoTime = document.querySelector("#video-time");
const frameRate = document.querySelector("#frame-rate");
const freezeFrame = document.querySelector("#live-freeze");
const replaceMedia = document.querySelector("#replace-media");
const replaceLabel = document.querySelector("#replace-label");
const replaceHint = document.querySelector("#replace-hint");
const overlayOptions = document.querySelector("#overlay-options");
const overlayInputs = overlayOptions.querySelectorAll("input");
const analysisStatus = document.querySelector("#analysis-status");
const resultsList = document.querySelector(".results-list");
const resultCounts = new Map(Array.from(resultsList.querySelectorAll("dd"), cell => [cell.dataset.class, cell]));
const extraResultRows = new Map();
const restoreAnnotations = document.querySelector("#restore-annotations");
const retryAnalysis = document.querySelector("#retry-analysis");
const fruitFilterGroup = document.querySelector("#fruit-filters");
const allFruits = document.querySelector("#all-fruits");
const otherFruits = document.querySelector("#other-fruits");
const fruitFilters = Array.from(fruitFilterGroup.querySelectorAll("[data-fruit]"));
const fruitCheckboxes = [...fruitFilters, otherFruits];
const previewFilters = document.querySelector("#preview-filters");

const maxBytes = 12 * 1024 * 1024;
const overlayLifetime = 1500;
const liveOverlayLifetime = 2500;
const legacyUrl = "/detect/predict?model=medium-new";
const recognitionUrl = `${legacyUrl}&format=geometry`;
const exampleImage = "assets/analysis-example.webp";
const fruitColors = {apple: "#ff80bd", banana: "#ffffff", pear: "#bb8bff", orange: "#58a6ff"};
const extraFruitColors = ["#a3c77a", "#e9b05e", "#74c5b5", "#e38182", "#b3a5e0", "#d2c767"];
const renamedFruits = new Map([
  ["common fig", "fig"], ["lemon (plant)", "lemon"], ["grapes", "grape"], ["kiwifruit", "kiwi"],
  ["apples", "apple"], ["bananas", "banana"], ["pears", "pear"], ["oranges", "orange"]
]);
const fileMode = {
  photo: {
    accept: "image/jpeg,image/png,.jpg,.jpeg,.png",
    types: ["image/jpeg", "image/png"],
    extensions: /\.(jpe?g|png)$/i,
    select: "selectPhoto", drop: "dropPhoto", replace: "replacePhoto", hint: "photoHint", invalid: "choosePhotoType"
  },
  video: {
    accept: "video/*,.mp4,.webm,.mov,.m4v",
    extensions: /\.(mp4|webm|mov|m4v)$/i,
    select: "selectVideo", drop: "dropVideo", replace: "replaceVideo", hint: "videoHint", invalid: "chooseVideoType"
  }
};

let mode = "photo";
const photo = {id: "", url: "", source: null, result: null, status: "", request: null, hasPreview: false};
let videoUrl = "";
let videoTitle = "";
let videoId = "";
let cameraStream = null;
let cameraId = "";
let frozenId = "";
let frameRecognition;
let mediaFrame;
let hiddenTracks = [];
let overlayTimer;
let fps;
let liveDetectionAvailable = true;
let videoDetectionAvailable = true;
let mediaAction = 0;
let openingCamera = false;
let cameraNotice = "";
let errorMessage = "";
let saveableFrame = null;

function showError(key = "") {
  errorMessage = key;
  const notice = key || (mode === "live" && cameraNotice);
  if (!notice) uploadError.textContent = "";
  else uploadError.textContent = text(notice);
}

function fruitKey(value) {
  if (typeof value !== "string") return "";
  const key = value.trim().toLowerCase().replace(/[_-]+/g, " ");
  return renamedFruits.get(key) || key;
}

function fruitColor(name, colors) {
  if (colors && Object.hasOwn(colors, name) && typeof colors[name] === "string") return colors[name];
  if (Object.hasOwn(fruitColors, name)) return fruitColors[name];
  const sum = Array.from(name).reduce((total, char) => total + char.codePointAt(0), 0);
  return extraFruitColors[sum % extraFruitColors.length];
}

function updateCount(cell, value, color) {
  cell.toggleAttribute("data-pending", value === undefined);
  const caption = value === undefined ? "—" : String(value);
  if (cell.textContent !== caption) cell.textContent = caption;
  if (cell.parentElement.style.getPropertyValue("--fruit-color") !== color) {
    cell.parentElement.style.setProperty("--fruit-color", color);
  }
}

function showCounts(counts, activeClasses, colors) {
  for (const [name, cell] of resultCounts) {
    cell.parentElement.hidden = !activeClasses.has(name);
    updateCount(cell, counts ? counts.get(name) || 0 : undefined, fruitColor(name, colors));
  }

  // Extra classes are shown as they are detected, including on video and live frames.
  for (const [name, row] of extraResultRows) {
    if (counts?.has(name)) continue;
    row.remove();
    extraResultRows.delete(name);
  }
  for (const [name, count] of counts || []) {
    if (resultCounts.has(name)) continue;
    let row = extraResultRows.get(name);
    if (!row) {
      row = document.createElement("div");
      const label = document.createElement("dt");
      const cell = document.createElement("dd");
      cell.dataset.class = name;
      row.append(label, cell);
      resultsList.append(row);
      extraResultRows.set(name, row);
    }
    const [label, cell] = row.children;
    const caption = fruitName(name);
    if (label.textContent !== caption) label.textContent = caption;
    updateCount(cell, count, fruitColor(name, colors));
  }
}

function imageDataUrl(value) {
  return typeof value === "string" && /^data:image\/(?:jpeg|png|webp);base64,/i.test(value);
}

async function loadImage(url) {
  const image = new Image();
  image.src = url;
  await image.decode();
  return image;
}

function boxCoordinates(entry) {
  const box = entry?.display_box || entry?.box;
  if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite) || box[2] <= box[0] || box[3] <= box[1]) return null;
  return box;
}

async function preparePrediction(payload, original) {
  if (imageDataUrl(payload.frame) && Array.isArray(payload.detections)) {
    const source = await loadImage(payload.frame);
    if (source.naturalWidth !== payload.width || source.naturalHeight !== payload.height) {
      throw new Error("Unexpected photo geometry");
    }
    return {source, result: payload};
  }
  const boxes = Array.isArray(payload.box_detections) && payload.box_detections.every(boxCoordinates);
  const masks = Array.isArray(payload.detections) && imageDataUrl(payload.image);
  if (!boxes && !masks) throw new Error("Missing detector output");

  const source = await loadImage(original);
  const geometryImage = boxes && imageDataUrl(payload.box_image) ? await loadImage(payload.box_image) : source;
  return {
    source,
    result: {
      width: geometryImage.naturalWidth,
      height: geometryImage.naturalHeight,
      colors: fruitColors,
    },
    legacy: {
      boxes: boxes ? payload.box_detections.map(entry => ({...entry, box: boxCoordinates(entry)})) : null,
      masks: masks ? payload.detections : null,
      maskImage: masks ? payload.image : "",
    }
  };
}

function renderDetections() {
  const isPhoto = mode === "photo";
  const video = mode === "live" && cameraStream ? analysisCamera : mode === "video" ? analysisVideo : null;
  const frame = isPhoto ? photo.result : mediaFrame;
  const frozen = mode === "live" && Boolean(frozenId);
  freezeFrame.hidden = mode !== "live" || !frame;
  freezeFrame.disabled = openingCamera;
  freezeFrame.dataset.copy = frozen ? "resumeCamera" : "freezeFrame";
  const freezeCaption = text(freezeFrame.dataset.copy);
  if (freezeFrame.textContent !== freezeCaption) freezeFrame.textContent = freezeCaption;
  freezeFrame.setAttribute("aria-pressed", String(frozen));
  const activeClasses = new Set(fruitFilters.filter(input => input.checked).map(input => input.dataset.fruit));
  const hasSelection = activeClasses.size > 0 || otherFruits.checked;
  const requested = Array.from(overlayInputs).find(input => input.checked).value;
  const view = frame?.legacy && !frame.legacy[requested] ? (requested === "boxes" ? "masks" : "boxes") : requested;
  for (const input of overlayInputs) input.disabled = Boolean(frame?.legacy && !frame.legacy[input.value]);
  analysisNote.hidden = true;
  analysisNote.textContent = "";
  retryAnalysis.hidden = !isPhoto || photo.status !== "recognitionError";
  annotatedFrame.hidden = !frame;
  imageWrap.hidden = !isPhoto || Boolean(frame);
  preview.toggleAttribute("data-media", Boolean(video));
  preview.toggleAttribute("data-loading", Boolean(video && !video.videoWidth));
  frameRate.hidden = !frame || fps === undefined || isPhoto || frozen || (mode === "video" && analysisVideo.paused);
  if (!frameRate.hidden) frameRate.textContent = `${text("overlayRate")} · ${Math.round(fps)} FPS`;

  if (!frame) {
    saveableFrame = null;
    annotations.render(null);
    restoreAnnotations.hidden = true;
    checklist.update(null);
    accounts.resultAvailable("");
    showCounts(null, activeClasses);
    calories.setAvailable(false);
    const hasDetector = mode === "video" ? videoDetectionAvailable : liveDetectionAvailable;
    const message = isPhoto ? photo.status : hasDetector ? "recognizing" : mode === "video" ? "videoReady" : "cameraPreview";
    const status = message ? text(message) : "";
    if (analysisStatus.textContent !== status) analysisStatus.textContent = status;
    if (isPhoto && photo.url) {
      if (analysisImage.getAttribute("src") !== photo.url) analysisImage.src = photo.url;
      analysisImage.alt = text("selectedPhoto");
    }
    return;
  }

  const {source, result} = frame;
  const hidden = frame.hidden ??= new Set();
  restoreAnnotations.hidden = !hidden.size;
  const detections = frame.legacy?.[view] || result.detections;
  const visible = [];
  const actual = new Map();
  const counts = new Map();
  const colors = Object.assign(Object.create(null), result.colors);
  for (const [objectId, entry] of detections.entries()) {
    if (hidden.has(objectId)) continue;
    const original = entry?.class;
    const name = fruitKey(original);
    if (!name) continue;
    if (!frame.legacy && (!boxCoordinates(entry) || (view === "masks" && !entry.mask?.length))) continue;
    actual.set(name, (actual.get(name) || 0) + 1);
    if (resultCounts.has(name) ? !activeClasses.has(name) : !otherFruits.checked) continue;
    const colorName = result.colors && Object.hasOwn(result.colors, original) ? original : name;
    colors[name] = fruitColor(colorName, result.colors);
    visible.push({...entry, class: name, objectId});
    counts.set(name, (counts.get(name) || 0) + 1);
  }
  const drawing = {...result, colors};
  let marked = isPhoto ? annotatedFrame : null;
  let layout;
  if (frame.legacy && view === "masks") {
    const canShowMaskImage = hasSelection && visible.length === detections.length;
    const image = canShowMaskImage ? frame.legacy.maskImage : photo.url;
    if (analysisImage.getAttribute("src") !== image) analysisImage.src = image;
    analysisImage.alt = text(canShowMaskImage ? "photoWithMasks" : "selectedPhoto");
    annotatedFrame.hidden = true;
    imageWrap.hidden = false;
    marked = canShowMaskImage ? analysisImage : null;
    if (!canShowMaskImage && visible.length) {
      analysisNote.textContent = text("unavailableFilter");
      analysisNote.hidden = false;
    }
  } else {
    layout = drawDetections(annotatedFrame, isPhoto || frozen ? source : null, drawing, visible, view, fruitName, video);
  }
  annotations.render(layout);
  checklist.update(actual);
  const id = isPhoto ? photo.id : mode === "video" ? videoId : frozenId || cameraId;
  saveableFrame = {id, frame, source, marked, view, counts: actual, shown: counts, drawing, visible};
  accounts.resultAvailable(id, mode, !isPhoto && actual.size > 0);
  showCounts(counts, activeClasses, colors);
  calories.setAvailable(visible.length > 0);
  const videoStatus = analysisVideo.paused ? "videoPaused" : "videoAnalyzing";
  const status = !hasSelection ? text("noClasses") :
    isPhoto ? detectionCount(visible.length) : text(frozen ? "freezeFrame" : mode === "live" ? "cameraOn" : videoStatus);
  if (analysisStatus.textContent !== status) analysisStatus.textContent = status;
}

function hideAnnotation(objectId) {
  const frame = mode === "photo" ? photo.result : mediaFrame;
  const detection = saveableFrame?.visible.find(item => item.objectId === objectId);
  if (!frame || saveableFrame?.frame !== frame || !detection) return;
  frame.hidden.add(objectId);
  if (mode !== "photo") {
    hiddenTracks.push({class: detection.class, box: detection.box, seen: performance.now()});
  }
  renderDetections();
}

restoreAnnotations.addEventListener("click", () => {
  const frame = mode === "photo" ? photo.result : mediaFrame;
  frame?.hidden?.clear();
  if (mode !== "photo") hiddenTracks = [];
  renderDetections();
});

function makeResultId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), value => value.toString(16).padStart(2, "0")).join("");
}

function captureDetections(frame) {
  const {width, height} = frame.result;
  const entries = frame.legacy?.boxes || frame.result.detections || [];
  const detections = [];
  for (const entry of entries.slice(0, 100)) {
    const name = fruitKey(entry?.class);
    const box = boxCoordinates(entry);
    if (!name || !box || !Number.isFinite(entry.confidence)) continue;
    const normalized = box.map((point, index) => {
      const ratio = Math.min(1, Math.max(0, point / (index % 2 ? height : width)));
      return Number(ratio.toFixed(7));
    });
    if (normalized[2] > normalized[0] && normalized[3] > normalized[1]) {
      detections.push({class: name, confidence: entry.confidence, box: normalized});
    }
  }
  return detections;
}

function captureResult() {
  if (!saveableFrame) return null;
  const {id, frame, source, view, counts, shown, drawing, visible} = saveableFrame;
  let {marked} = saveableFrame;
  if (mode !== "photo") {
    marked = document.createElement("canvas");
    drawDetections(marked, source, drawing, visible, view, fruitName);
  }
  const savedCounts = Object.fromEntries([...counts].slice(0, 80));
  return {
    id,
    kind: mode,
    mode: view,
    title: mode === "photo" ? photo.source?.name || "" : mode === "video" ? videoTitle : frozenId ? text("freezeFrame") : "",
    counts: savedCounts,
    detections: captureDetections(frame),
    nutrition: estimateNutrition(visible),
    shown: [...shown.keys()].filter(name => Object.hasOwn(savedCounts, name)),
    targets: checklist.snapshot(),
    original: source,
    marked,
  };
}

function render() {
  const isPhoto = mode === "photo";
  const isVideo = mode === "video";
  const isLive = mode === "live";
  const hasPreview = Boolean(isPhoto ? photo.hasPreview : isVideo ? videoUrl : cameraStream || frozenId);
  card.dataset.mode = mode;
  for (const input of modeOptions) input.checked = input.value === mode;
  photoIntro.hidden = !isPhoto;
  modeIntro.hidden = isPhoto;
  if (!isPhoto) modeIntro.textContent = text(isVideo ? "videoIntro" : "liveIntro");
  mediaStart.hidden = hasPreview;
  analysis.hidden = !hasPreview;
  useExample.hidden = !isPhoto;
  if (hasPreview && fruitFilterGroup.parentElement !== previewFilters) previewFilters.append(fruitFilterGroup);
  if (!hasPreview && fruitFilterGroup.parentElement !== card) card.append(fruitFilterGroup);

  if (isLive) {
    const canUseCamera = Boolean(navigator.mediaDevices?.getUserMedia);
    const instruction = canUseCamera ? "enableCamera" : window.isSecureContext ? "cameraUnavailable" : "secureCamera";
    dropCopy.textContent = text(instruction);
    chooseMedia.textContent = text(openingCamera ? "openingCamera" : "startCamera");
    chooseMedia.disabled = openingCamera || !canUseCamera;
  } else {
    const config = fileMode[mode];
    dropCopy.textContent = text(config.drop);
    chooseMedia.textContent = text(config.select);
    chooseMedia.disabled = false;
    mediaInput.accept = config.accept;
  }

  analysisVideo.hidden = !isVideo;
  analysisVideo.controls = isVideo && !videoDetectionAvailable;
  analysisCamera.hidden = !isLive || !cameraStream;
  videoControls.hidden = !isVideo || !videoDetectionAvailable;
  overlayOptions.hidden = (isVideo && !videoDetectionAvailable) || (isLive && !liveDetectionAvailable);
  resultsList.hidden = overlayOptions.hidden;
  videoFallback.hidden = isPhoto || (isVideo ? videoDetectionAvailable : liveDetectionAvailable);
  videoFallback.dataset.copy = isVideo ? "videoPending" : "livePending";
  videoFallback.textContent = text(videoFallback.dataset.copy);
  preview.setAttribute("aria-busy", String(isPhoto && Boolean(photo.request)));
  replaceLabel.textContent = text(isLive ? "stopCamera" : fileMode[mode].replace);
  replaceHint.textContent = isLive ? "" : text(fileMode[mode].hint);
  replaceHint.hidden = isLive;

  renderDetections();
  updateVideoControls();
  showError(errorMessage);
}

function revealAnalysis() {
  analysisTitle.focus({preventScroll: true});
  const region = analysisTitle.getBoundingClientRect();
  if (region.top < 0 || region.bottom > window.innerHeight) {
    analysisTitle.scrollIntoView({block: "nearest"});
  }
}

async function recognizePhoto() {
  if (!photo.source) return;
  photo.request?.abort();
  const request = new AbortController();
  const source = photo.source;
  const original = photo.url;
  photo.request = request;
  const timeout = setTimeout(() => {
    if (photo.request !== request) return;
    photo.status = "recognitionError";
    request.abort();
  }, 30000);
  photo.result = null;
  photo.status = "recognizing";
  if (mode === "photo") render();

  try {
    const options = {method: "POST", body: source, signal: request.signal};
    let response = await fetch(recognitionUrl, options);
    if (response.status === 404) response = await fetch(legacyUrl, options);
    if (!response.ok) throw new Error("Recognition failed");
    const result = await preparePrediction(await response.json(), original);
    if (request.signal.aborted) return;
    photo.result = result;
    photo.status = "";
  } catch {
    if (!request.signal.aborted) photo.status = "recognitionError";
  } finally {
    clearTimeout(timeout);
    if (photo.request === request) {
      photo.request = null;
      if (mode === "photo") render();
    }
  }
}

function setPhoto(url, source) {
  const oldUrl = photo.url;
  photo.request?.abort();
  photo.request = null;
  photo.id = makeResultId();
  photo.url = url;
  photo.source = source;
  photo.result = null;
  photo.status = source ? "recognizing" : "loadingExample";
  photo.hasPreview = true;
  if (oldUrl.startsWith("blob:")) URL.revokeObjectURL(oldUrl);
  render();
  revealAnalysis();
}

async function checkMedia(url, kind) {
  if (kind === "photo") {
    const image = new Image();
    image.src = url;
    await image.decode();
    return;
  }
  const video = document.createElement("video");
  video.preload = "metadata";
  try {
    await new Promise((resolve, reject) => {
      video.addEventListener("loadedmetadata", resolve, {once: true});
      video.addEventListener("error", reject, {once: true});
      video.src = url;
    });
    if (!video.videoWidth) throw new Error("No video track");
  } finally {
    video.removeAttribute("src");
    video.load();
  }
}

async function selectFile(file, kind) {
  if (!file || mode !== kind || !fileMode[kind]) return;
  const attempt = ++mediaAction;
  const config = fileMode[kind];
  showError();
  const validType = kind === "video" ? file.type.startsWith("video/") : config.types.includes(file.type);
  if (!validType && !config.extensions.test(file.name)) {
    showError(config.invalid);
    return;
  }
  if (kind === "photo" && file.size > maxBytes) {
    showError("tooLarge");
    return;
  }
  const url = URL.createObjectURL(file);
  try {
    await checkMedia(url, kind);
  } catch {
    URL.revokeObjectURL(url);
    if (attempt === mediaAction) showError("fileError");
    return;
  }
  if (attempt !== mediaAction) {
    URL.revokeObjectURL(url);
    return;
  }

  if (kind === "photo") {
    setPhoto(url, file);
    recognizePhoto();
  } else {
    analysisVideo.pause();
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    videoUrl = url;
    videoTitle = file.name;
    videoId = makeResultId();
    analysisVideo.src = url;
    startFrames(analysisVideo);
    render();
    revealAnalysis();
  }
}

function stopFrames() {
  frameRecognition?.stop();
  frameRecognition = undefined;
  clearTimeout(overlayTimer);
  mediaFrame = undefined;
  hiddenTracks = [];
  fps = undefined;
}

function clearMediaFrame() {
  clearTimeout(overlayTimer);
  mediaFrame = undefined;
  renderDetections();
}

function startFrames(video) {
  stopFrames();
  const live = video === analysisCamera;
  if (live) liveDetectionAvailable = true;
  else videoDetectionAvailable = true;
  let liveTracks = [];
  const clearTracks = () => {
    liveTracks = [];
    hiddenTracks = [];
    clearMediaFrame();
  };
  frameRecognition = new FrameRecognition(
    video,
    (source, result, rate) => {
      clearTimeout(overlayTimer);
      if (live) {
        liveTracks = trackLiveDetections(liveTracks, result.detections, fruitKey);
        result = {...result, detections: liveTracks.map(track => track.detection)};
      }
      const tracked = trackHiddenDetections(hiddenTracks, result.detections, fruitKey);
      hiddenTracks = tracked.tracks;
      mediaFrame = {source, result, hidden: tracked.hidden};
      if (rate !== undefined) fps = rate;
      renderDetections();
      if (!video.paused) {
        overlayTimer = setTimeout(() => {
          if (!video.paused) clearTracks();
        }, live ? liveOverlayLifetime : overlayLifetime);
      }
    },
    (error) => {
      stopFrames();
      if (error.status === 404 || error.status === 501 || error.status === 503) {
        if (mode === "video") videoDetectionAvailable = false;
        else liveDetectionAvailable = false;
        render();
        return;
      }
      showError("recognitionError");
      render();
    },
    clearTracks,
  );
}

function formatTime(seconds) {
  const whole = Math.max(0, Math.floor(seconds));
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

function updateVideoControls() {
  const duration = Number.isFinite(analysisVideo.duration) ? analysisVideo.duration : 0;
  playVideo.disabled = !duration;
  seekVideo.disabled = !duration;
  seekVideo.max = String(duration);
  seekVideo.value = String(analysisVideo.currentTime);
  playVideo.dataset.copy = analysisVideo.paused || analysisVideo.ended ? "playVideo" : "pauseVideo";
  playVideo.textContent = text(playVideo.dataset.copy);
  videoTime.textContent = `${formatTime(analysisVideo.currentTime)} / ${formatTime(duration)}`;
}

function stopCamera(keepFrozen = false) {
  const stream = cameraStream;
  cameraStream = null;
  if (!keepFrozen || !frozenId) {
    if (stream || frozenId) stopFrames();
    frozenId = "";
  }
  if (!stream) return;
  analysisCamera.srcObject = null;
  for (const track of stream.getTracks()) track.stop();
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) return;
  const attempt = ++mediaAction;
  openingCamera = true;
  cameraNotice = "";
  showError();
  render();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {facingMode: {ideal: "environment"}, width: {ideal: 1280}, height: {ideal: 960}, frameRate: {ideal: 30}},
      audio: false,
    });
    if (attempt !== mediaAction) {
      for (const track of stream.getTracks()) track.stop();
      return;
    }
    cameraStream = stream;
    cameraId = makeResultId();
    analysisCamera.srcObject = stream;
    for (const track of stream.getVideoTracks()) {
      track.addEventListener("ended", () => {
        if (cameraStream !== stream) return;
        stopCamera(true);
        cameraNotice = "cameraOff";
        render();
      }, {once: true});
    }
    render();
    revealAnalysis();
    await analysisCamera.play();
    if (attempt === mediaAction && cameraStream === stream) {
      frozenId = "";
      startFrames(analysisCamera);
    }
  } catch (error) {
    if (attempt === mediaAction) {
      stopCamera(true);
      showError(error.name === "NotAllowedError" ? "cameraDenied" : "cameraError");
    }
  } finally {
    if (attempt === mediaAction) {
      openingCamera = false;
      render();
    }
  }
}

for (const input of modeOptions) {
  input.addEventListener("change", () => {
    if (!input.checked || input.value === mode) return;
    ++mediaAction;
    openingCamera = false;
    cameraNotice = "";
    stopCamera();
    stopFrames();
    analysisVideo.pause();
    card.classList.remove("is-dragging");
    showError();
    mode = input.value;
    const url = new URL(location.href);
    if (mode === "photo") url.searchParams.delete("source");
    else url.searchParams.set("source", mode);
    history.replaceState(history.state, "", url);
    if (mode === "video" && videoUrl) startFrames(analysisVideo);
    render();
  });
}

overlayOptions.addEventListener("change", renderDetections);
function syncAllFruits() {
  const selected = fruitCheckboxes.filter(input => input.checked).length;
  allFruits.checked = selected === fruitCheckboxes.length;
  allFruits.indeterminate = selected > 0 && !allFruits.checked;
}

fruitFilterGroup.addEventListener("change", event => {
  if (event.target === allFruits) {
    for (const input of fruitCheckboxes) input.checked = allFruits.checked;
  }
  syncAllFruits();
  renderDetections();
});
syncAllFruits();

chooseMedia.addEventListener("click", () => {
  if (mode === "live") startCamera();
  else mediaInput.click();
});
freezeFrame.addEventListener("click", async () => {
  if (mode !== "live" || !mediaFrame || openingCamera) return;
  if (frozenId) {
    if (!cameraStream) {
      startCamera();
      return;
    }
    const stream = cameraStream;
    try {
      if (analysisCamera.paused) await analysisCamera.play();
      if (cameraStream !== stream || !frozenId) return;
      frozenId = "";
      startFrames(analysisCamera);
    } catch {
      if (cameraStream !== stream) return;
      stopCamera(true);
      showError("cameraError");
      render();
      return;
    }
  } else {
    frozenId = makeResultId();
    frameRecognition?.stop();
    frameRecognition = undefined;
    clearTimeout(overlayTimer);
  }
  renderDetections();
});
replaceMedia.addEventListener("click", () => {
  if (mode === "live") {
    ++mediaAction;
    openingCamera = false;
    stopCamera();
    cameraNotice = "cameraOff";
    render();
    chooseMedia.focus({preventScroll: true});
  } else {
    mediaInput.click();
  }
});
mediaInput.addEventListener("change", () => {
  selectFile(mediaInput.files[0], mode);
  mediaInput.value = "";
});
retryAnalysis.addEventListener("click", recognizePhoto);

useExample.addEventListener("click", async () => {
  ++mediaAction;
  showError();
  setPhoto(exampleImage, null);
  const exampleRequest = new AbortController();
  photo.request = exampleRequest;
  try {
    // Send the example as JPEG, just like a photo chosen from the device.
    const image = new Image();
    image.src = exampleImage;
    await image.decode();
    const canvas = document.createElement("canvas");
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    canvas.getContext("2d").drawImage(image, 0, 0);
    const source = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.94));
    if (photo.request !== exampleRequest) return;
    if (!source) throw new Error("Missing example image");
    photo.source = source;
    recognizePhoto();
  } catch {
    if (photo.request !== exampleRequest) return;
    photo.request = null;
    photo.status = "exampleError";
    if (mode === "photo") render();
  }
});

card.addEventListener("dragover", event => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = mode === "live" ? "none" : "copy";
  card.classList.toggle("is-dragging", mode !== "live");
});
card.addEventListener("dragleave", event => {
  if (!card.contains(event.relatedTarget)) card.classList.remove("is-dragging");
});
card.addEventListener("drop", event => {
  event.preventDefault();
  card.classList.remove("is-dragging");
  if (mode !== "live") selectFile(event.dataTransfer.files[0], mode);
});

new ResizeObserver(renderDetections).observe(preview);
window.addEventListener("resize", renderDetections);
analysisVideo.addEventListener("loadedmetadata", () => {
  if (mode === "video") renderDetections();
});
analysisCamera.addEventListener("loadedmetadata", () => {
  if (mode === "live") renderDetections();
});
for (const event of ["loadedmetadata", "durationchange", "timeupdate", "play", "pause", "ended"]) {
  analysisVideo.addEventListener(event, updateVideoControls);
}
for (const event of ["play", "pause", "ended"]) {
  analysisVideo.addEventListener(event, () => {
    if (mode === "video") renderDetections();
  });
}
playVideo.addEventListener("click", async () => {
  if (analysisVideo.paused || analysisVideo.ended) {
    try {
      showError();
      if (!frameRecognition) startFrames(analysisVideo);
      await analysisVideo.play();
    } catch {
      showError("videoError");
    }
  } else {
    analysisVideo.pause();
  }
});
seekVideo.addEventListener("input", () => {
  analysisVideo.currentTime = Number(seekVideo.value);
});
analysisVideo.addEventListener("error", () => {
  if (mode !== "video") return;
  stopFrames();
  showError("videoError");
  render();
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden || mode !== "live" || (!cameraStream && !openingCamera)) return;
  ++mediaAction;
  openingCamera = false;
  stopCamera(true);
  cameraNotice = "cameraOff";
  render();
});
window.addEventListener("pagehide", () => {
  ++mediaAction;
  openingCamera = false;
  stopCamera(true);
  if (!frozenId) stopFrames();
  analysisVideo.pause();
});
window.addEventListener("pageshow", () => {
  if (mode === "video" && videoUrl && !frameRecognition) startFrames(analysisVideo);
  render();
});

const pageQuery = new URLSearchParams(location.search);
const requestedLanguage = pageQuery.get("lang");
freshLanguage.set(requestedLanguage || readPreference("fresh-language"));
const checklist = createChecklist(freshLanguage);
const statistics = attachStatistics(freshLanguage);
const accounts = attachAccounts(freshLanguage, captureResult, statistics.setHistory);
const annotations = attachAnnotations(annotatedFrame, freshLanguage, hideAnnotation);
const calories = attachCalorieCalculator(freshLanguage, () => saveableFrame, accounts.saveNutrition);
for (const button of document.querySelectorAll("[data-language]")) {
  button.addEventListener("click", () => {
    const language = button.dataset.language;
    freshLanguage.set(language);
    savePreference("fresh-language", language);
    const url = new URL(location.href);
    url.searchParams.set("lang", language);
    history.replaceState(null, "", url);
    checklist.translate();
    accounts.translate();
    statistics.translate();
    render();
  });
}
if (location.hash === "#analysis") {
  const url = new URL(location.href);
  url.hash = "quick-start";
  history.replaceState(null, "", url);
  document.getElementById("quick-start").scrollIntoView();
}
const requestedMode = pageQuery.get("source");
if (["video", "live", "camera"].includes(requestedMode)) {
  mode = requestedMode === "camera" ? "live" : requestedMode;
}
render();
