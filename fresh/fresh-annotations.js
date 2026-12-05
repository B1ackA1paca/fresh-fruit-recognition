function intersectionOverUnion(a, b) {
  const width = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const height = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const intersection = width * height;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection;
  return intersection / union;
}

export function trackHiddenDetections(tracks, detections, fruitKey) {
  const hidden = new Set();
  const nextTracks = [];
  const now = performance.now();
  for (const track of tracks) {
    if (now - track.seen > 1000) continue;
    let bestIndex = -1;
    let bestOverlap = .25;
    for (const [index, detection] of detections.entries()) {
      if (hidden.has(index) || !detection.box || fruitKey(detection.class) !== track.class) continue;
      const overlap = intersectionOverUnion(track.box, detection.box);
      if (!(overlap >= bestOverlap)) continue;
      bestIndex = index;
      bestOverlap = overlap;
    }
    if (bestIndex === -1) {
      nextTracks.push(track);
    } else {
      hidden.add(bestIndex);
      nextTracks.push({...track, box: detections[bestIndex].box, seen: now});
    }
  }
  return {hidden, tracks: nextTracks};
}

export function attachAnnotations(canvas, language, hide) {
  const layer = document.querySelector("#annotation-labels");
  const extra = document.querySelector("#extra-annotation-labels");
  const extraButtons = document.querySelector("#extra-annotation-buttons");
  let maskTargets = [];

  function setButtons(container, objects, positioned) {
    for (const [index, object] of objects.entries()) {
      let button = container.children[index];
      if (!button) {
        button = document.createElement("button");
        button.type = "button";
        container.append(button);
      }
      button.dataset.objectId = object.detection.objectId;
      const title = `${language.text("hideAnnotation")} · ${object.label}`;
      button.setAttribute("aria-label", title);
      button.title = title;
      if (positioned) {
        const [left, top, right, bottom] = object.labelRect;
        Object.assign(button.style, {
          left: `${left}px`, top: `${top}px`, width: `${right - left}px`, height: `${bottom - top}px`,
        });
      } else {
        button.textContent = object.label;
        button.style.backgroundColor = object.color;
      }
    }
    while (container.children.length > objects.length) container.lastElementChild.remove();
  }

  for (const container of [layer, extraButtons]) {
    container.addEventListener("click", event => {
      const button = event.target.closest("button[data-object-id]");
      if (button) hide(Number(button.dataset.objectId));
    });
  }

  canvas.addEventListener("click", event => {
    if (!maskTargets.length) return;
    const rect = canvas.getBoundingClientRect();
    const x = (event.clientX - rect.left) * canvas.width / rect.width;
    const y = (event.clientY - rect.top) * canvas.height / rect.height;
    const context = canvas.getContext("2d");
    context.save();
    context.lineWidth = 6;
    const target = maskTargets.find(({path}) =>
      context.isPointInPath(path, x, y, "evenodd") || context.isPointInStroke(path, x, y));
    context.restore();
    if (target) hide(target.detection.objectId);
  });

  return {
    render(layout) {
      const objects = layout?.objects ?? [];
      const labels = objects.filter(object => object.labelRect);
      const withoutLabels = objects.filter(object => !object.labelRect);
      maskTargets = objects.filter(object => object.path);
      canvas.classList.toggle("mask-action", maskTargets.length > 0);
      layer.hidden = !labels.length;
      if (layout) {
        layer.style.width = `${layout.width}px`;
        layer.style.height = `${layout.height}px`;
      }
      extra.hidden = !withoutLabels.length;
      setButtons(layer, labels, true);
      setButtons(extraButtons, withoutLabels, false);
    },
  };
}
