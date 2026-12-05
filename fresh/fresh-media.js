const FRAME_EDGE = 960;
const FRAME_INTERVAL = 1000 / 15;
const OUTLINE = "#101711";

export class FrameRecognition {
  constructor(video, onFrame, onError, onClear) {
    this.video = video;
    this.onFrame = onFrame;
    this.onError = onError;
    this.capture = document.createElement("canvas");
    this.presented = document.createElement("canvas");
    this.events = new AbortController();
    this.lastTime = -1;
    this.frames = 0;
    this.rateAt = performance.now();

    const options = {signal: this.events.signal};
    for (const event of ["loadeddata", "play", "pause", "ended", "seeked"]) {
      video.addEventListener(event, () => this.schedule(), options);
    }
    const reset = () => {
      this.cancel();
      this.lastTime = -1;
      onClear();
    };
    video.addEventListener("seeking", reset, options);
    video.addEventListener("resize", () => {
      reset();
      this.schedule();
    }, options);
    this.schedule();
  }

  schedule(delay = 0) {
    if (this.timer || this.request || this.events.signal.aborted) return;
    this.timer = setTimeout(() => {
      this.timer = undefined;
      this.sample();
    }, delay);
  }

  cancel() {
    clearTimeout(this.timer);
    this.timer = undefined;
    this.request?.abort();
    this.request = undefined;
  }

  stop() {
    this.events.abort();
    this.cancel();
  }

  async sample() {
    const video = this.video;
    if (video.readyState < 2 || !video.videoWidth || video.seeking) return;
    const time = video.currentTime;
    if (time === this.lastTime) {
      if (!video.paused && !video.ended) this.schedule(FRAME_INTERVAL);
      return;
    }
    const start = performance.now();
    const request = new AbortController();
    const timeout = setTimeout(() => request.abort(), 12000);
    this.request = request;
    let retry = false;
    try {
      const capture = this.capture;
      const scale = Math.min(1, FRAME_EDGE / Math.max(video.videoWidth, video.videoHeight));
      const width = Math.max(1, Math.round(video.videoWidth * scale));
      const height = Math.max(1, Math.round(video.videoHeight * scale));
      if (capture.width !== width || capture.height !== height) {
        capture.width = width;
        capture.height = height;
      }
      capture.getContext("2d").drawImage(video, 0, 0, width, height);
      const jpeg = await new Promise(resolve => capture.toBlob(resolve, "image/jpeg", .82));
      if (this.request !== request) return;
      if (!jpeg) throw new Error("Could not encode the video frame.");
      const response = await fetch("/detect/frame", {method: "POST", body: jpeg, signal: request.signal});
      if (response.status === 429) {
        retry = true;
        return;
      }
      if (!response.ok) {
        const error = new Error("Frame recognition failed.");
        error.status = response.status;
        throw error;
      }
      const result = await response.json();
      if (this.request !== request) return;
      if (result.width !== width || result.height !== height || !Array.isArray(result.detections)) {
        throw new Error("Unexpected frame geometry.");
      }

      // Saving a result uses this frame with the detections computed for it.
      this.capture = this.presented;
      this.presented = capture;
      this.lastTime = time;
      this.frames++;
      const now = performance.now();
      let fps;
      if (now - this.rateAt >= 1000) {
        fps = this.frames * 1000 / (now - this.rateAt);
        this.frames = 0;
        this.rateAt = now;
      }
      this.onFrame(capture, result, fps, start);
    } catch (error) {
      if (this.request !== request) return;
      this.stop();
      this.onError(error);
    } finally {
      clearTimeout(timeout);
      if (this.request === request) {
        this.request = undefined;
        if (retry || video.currentTime !== time || (!video.paused && !video.ended)) {
          this.schedule(retry ? 120 : Math.max(0, FRAME_INTERVAL - (performance.now() - start)));
        }
      }
    }
  }
}

function strokeShape(context, color, width, path) {
  context.strokeStyle = OUTLINE;
  context.lineWidth = width + 2;
  context.stroke(path);
  context.strokeStyle = color;
  context.lineWidth = width;
  context.stroke(path);
}

function paintLabels(context, objects, width, height) {
  const fontSize = width < 380 ? 15 : 17;
  const labelHeight = fontSize + 10;
  const placed = [];
  let labelArea = width * height * .22;
  context.font = `700 ${fontSize}px Helvetica, Arial, sans-serif`;
  context.textBaseline = "middle";
  for (const object of objects) {
    const {box, color, label} = object;
    const [left, top, right, bottom] = box;
    const labelWidth = Math.ceil(context.measureText(label).width) + 14;
    const area = labelWidth * labelHeight;
    if (labelWidth > width - 4 || labelHeight > height - 4 || (placed.length && area > labelArea)) continue;
    for (const [x, y] of [[left, top - labelHeight - 3], [left, top + 3], [right - labelWidth, bottom + 3]]) {
      const x1 = Math.max(2, Math.min(x, width - labelWidth - 2));
      const y1 = Math.max(2, Math.min(y, height - labelHeight - 2));
      const x2 = x1 + labelWidth;
      const y2 = y1 + labelHeight;
      if (placed.some(([l, t, r, b]) => x1 < r && x2 > l && y1 < b && y2 > t)) continue;
      placed.push([x1, y1, x2, y2]);
      object.labelRect = [x1, y1, x2, y2];
      labelArea -= area;
      context.fillStyle = OUTLINE;
      context.fillRect(x1 - 1, y1 - 1, labelWidth + 2, labelHeight + 2);
      context.fillStyle = color;
      context.fillRect(x1, y1, labelWidth, labelHeight);
      context.fillStyle = OUTLINE;
      context.fillText(label, x1 + 7, y1 + labelHeight / 2);
      break;
    }
  }
}

export function drawDetections(canvas, source, result, detections, view, className, video = null) {
  const videoRect = video?.getBoundingClientRect();
  const maxWidth = videoRect?.width ?? canvas.parentElement?.clientWidth ?? result.width;
  const maxHeight = videoRect?.height ?? (
    canvas.parentElement ? Math.min(760, Math.max(240, window.innerHeight * .69)) : result.height
  );
  if (!maxWidth || !maxHeight) return;
  const frameWidth = video?.videoWidth || result.width;
  const frameHeight = video?.videoHeight || result.height;
  const scale = Math.min(maxWidth / frameWidth, maxHeight / frameHeight);
  const width = Math.max(1, Math.round(frameWidth * scale));
  const height = Math.max(1, Math.round(frameHeight * scale));
  const ratio = canvas.parentElement ? Math.min(window.devicePixelRatio || 1, 2) : 1;
  const pixelWidth = Math.round(width * ratio);
  const pixelHeight = Math.round(height * ratio);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight || canvas.style.width !== `${width}px`) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
  }
  const context = canvas.getContext("2d");
  context.setTransform(pixelWidth / width, 0, 0, pixelHeight / height, 0, 0);
  context.clearRect(0, 0, width, height);
  if (source) context.drawImage(source, 0, 0, width, height);
  context.lineJoin = "round";
  const scaleX = width / result.width;
  const scaleY = height / result.height;
  const objects = detections.map(detection => {
    const [left, top, right, bottom] = detection.box;
    return {
      detection,
      box: [left * scaleX, top * scaleY, right * scaleX, bottom * scaleY],
      color: result.colors[detection.class] || "#fff",
      label: `${className(detection.class)} ${Math.round(detection.confidence * 100)}%`,
    };
  });
  for (const object of [...objects].reverse()) {
    const {detection, box, color} = object;
    const path = new Path2D();
    if (view === "masks") {
      for (const polygon of detection.mask) {
        const [first, ...rest] = polygon;
        path.moveTo(first[0] * scaleX, first[1] * scaleY);
        for (const [x, y] of rest) path.lineTo(x * scaleX, y * scaleY);
        path.closePath();
      }
      context.globalAlpha = .32;
      context.fillStyle = color;
      context.fill(path, "evenodd");
      context.globalAlpha = 1;
      strokeShape(context, color, 1.8, path);
      object.path = path;
    } else {
      const [left, top, right, bottom] = box;
      // A box that touches the source edge remains visible inside the preview.
      const x = Math.min(width - 1, Math.max(1, left));
      const y = Math.min(height - 1, Math.max(1, top));
      path.rect(x, y, Math.max(1, Math.min(width - 1, right) - x), Math.max(1, Math.min(height - 1, bottom) - y));
      strokeShape(context, color, 2.7, path);
    }
  }
  paintLabels(context, objects, width, height);
  return {width, height, objects};
}
