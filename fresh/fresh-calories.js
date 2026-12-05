// USDA SR28 energy and macronutrients per 100 g, plus the edible weight of a medium raw fruit.
const nutrition = new Map([
  ["apple", {kcal: 52, protein: 0.26, fat: 0.17, carbs: 13.81, grams: 182}],
  ["banana", {kcal: 89, protein: 1.09, fat: 0.33, carbs: 22.84, grams: 118}],
  ["pear", {kcal: 57, protein: 0.36, fat: 0.14, carbs: 15.23, grams: 178}],
  ["orange", {kcal: 47, protein: 0.94, fat: 0.12, carbs: 11.75, grams: 131}],
]);

const macroNames = ["protein", "fat", "carbs"];

function addNutrition(total, nutrients, grams) {
  const portion = grams / 100;
  const calories = portion * nutrients.kcal;
  total.grams += grams;
  total.kcal += calories;
  for (const macro of macroNames) total[macro] += portion * nutrients[macro];
  return calories;
}

export function estimateNutrition(detections) {
  const total = {mode: "estimate", grams: 0, kcal: 0, protein: 0, fat: 0, carbs: 0};
  for (const detection of detections) {
    const nutrients = nutrition.get(detection.class);
    if (nutrients) addNutrition(total, nutrients, nutrients.grams);
  }
  return total.grams ? total : null;
}

function thumbnail(source, box, drawing) {
  const canvas = document.createElement("canvas");
  canvas.className = "calorie-thumbnail";
  canvas.width = canvas.height = 96;
  canvas.setAttribute("aria-hidden", "true");
  if (!box) return canvas;
  const x = (source.naturalWidth || source.width) / drawing.width;
  const y = (source.naturalHeight || source.height) / drawing.height;
  const [left, top, right, bottom] = box;
  const width = (right - left) * x;
  const height = (bottom - top) * y;
  if (!(width > 0 && height > 0)) return canvas;
  const scale = canvas.width / Math.max(width, height);
  const targetWidth = width * scale;
  const targetHeight = height * scale;
  canvas.getContext("2d").drawImage(
    source, left * x, top * y, width, height,
    (canvas.width - targetWidth) / 2, (canvas.height - targetHeight) / 2, targetWidth, targetHeight,
  );
  return canvas;
}

export function attachCalorieCalculator(language, getResult, saveNutrition) {
  const openButton = document.querySelector("#calorie-open");
  const dialog = document.querySelector("#calorie-dialog");
  const items = document.querySelector("#calorie-items");
  const total = document.querySelector("#calorie-value");
  const macros = Array.from(dialog.querySelectorAll("[data-macro]"));
  const note = document.querySelector("#calorie-note");
  const dishWeight = document.querySelector("#calorie-dish-weight");
  const dishWeightLabel = dishWeight.closest("label");
  const modes = Array.from(dialog.querySelectorAll('[name="calorie-mode"]'));
  const saved = new WeakMap();
  let state;
  let rows = [];
  let sceneId = "";
  let calculated = null;

  function render() {
    const format = new Intl.NumberFormat(document.documentElement.lang, {maximumFractionDigits: 1});
    const unit = language.text("calorieUnit");
    const gramsUnit = language.text("gramsUnit");
    const manual = state.mode === "manual";
    const dish = state.mode === "dish";
    dishWeightLabel.hidden = !dish;
    dishWeight.disabled = !dish;
    const referenceWeight = rows.reduce((sum, {entry, nutrients}) =>
      sum + (entry.included && nutrients ? nutrients.grams : 0), 0);
    const totals = {mode: state.mode, grams: 0, kcal: 0, protein: 0, fat: 0, carbs: 0};
    let missingWeight = false;
    for (const row of rows) {
      const {nutrients, entry, weight, estimate, value} = row;
      weight.parentElement.hidden = !manual || !nutrients;
      weight.disabled = !entry.included || !manual || !nutrients;
      estimate.hidden = true;
      value.textContent = nutrients ? "—" : language.text("calorieNoReference");
      if (!entry.included || !nutrients) continue;
      let grams = manual ? weight.valueAsNumber : nutrients.grams;
      if (dish) grams = dishWeight.valueAsNumber * (nutrients.grams / referenceWeight);
      if (!Number.isFinite(grams) || grams <= 0) {
        missingWeight = true;
        continue;
      }
      if (!manual) {
        estimate.textContent = `≈ ${format.format(grams)} ${gramsUnit}`;
        estimate.hidden = false;
      }
      const amount = addNutrition(totals, nutrients, grams);
      value.textContent = `${format.format(Math.round(amount))} ${unit}`;
    }
    const hasTotal = !missingWeight && (!dish || referenceWeight > 0);
    calculated = hasTotal ? totals : null;
    total.textContent = hasTotal ? `≈ ${format.format(Math.round(totals.kcal))} ${unit}` : "—";
    for (const output of macros) {
      output.textContent = hasTotal ? `${format.format(totals[output.dataset.macro])} ${gramsUnit}` : "—";
    }
    let message = "calorieEstimateNote";
    if (manual) message = missingWeight ? "calorieWeightRequired" : "calorieManualNote";
    if (dish) {
      if (!referenceWeight) message = "calorieDishSelect";
      else message = missingWeight ? "calorieDishRequired" : "calorieDishNote";
    }
    const caption = language.text(message);
    if (note.textContent !== caption) note.textContent = caption;
  }

  function fruitRow(detection, snapshot, entry) {
    const nutrients = nutrition.get(detection.class);
    const name = language.fruitName(detection.class);
    const row = document.createElement("li");
    row.className = "calorie-fruit";
    const controls = document.createElement("div");
    controls.className = "calorie-fruit-controls";
    const label = document.createElement("label");
    label.className = "calorie-fruit-label";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = entry.included;
    checkbox.disabled = !nutrients;
    const caption = document.createElement("span");
    caption.textContent = Number.isFinite(detection.confidence)
      ? `${name} · ${Math.round(detection.confidence * 100)}%` : name;
    label.append(checkbox, caption);

    const weightLabel = document.createElement("label");
    weightLabel.className = "calorie-weight";
    const weight = document.createElement("input");
    weight.type = "number";
    weight.inputMode = "decimal";
    weight.min = "0";
    weight.step = "any";
    weight.placeholder = "—";
    weight.value = entry.weight;
    weight.setAttribute("aria-label", `${language.text("fruitWeight")} · ${name}`);
    weightLabel.append(weight, language.text("gramsUnit"));

    const estimate = document.createElement("span");
    estimate.className = "calorie-estimate";
    const value = document.createElement("span");
    value.className = "calorie-fruit-value";
    controls.append(label, weightLabel, estimate);
    row.append(thumbnail(snapshot.source, detection.box, snapshot.drawing), controls, value);
    checkbox.addEventListener("change", () => {
      entry.included = checkbox.checked;
      render();
    });
    weight.addEventListener("input", () => {
      entry.weight = weight.value;
      render();
    });
    return {row, entry, nutrients, weight, estimate, value};
  }

  openButton.addEventListener("click", () => {
    const snapshot = getResult();
    if (!snapshot?.visible.length) return;
    sceneId = snapshot.id;
    state = saved.get(snapshot.frame);
    if (!state) {
      state = {mode: "estimate", dishWeight: "", fruits: new Map()};
      saved.set(snapshot.frame, state);
    }
    rows = snapshot.visible.map(detection => {
      if (!state.fruits.has(detection.objectId)) {
        state.fruits.set(detection.objectId, {included: nutrition.has(detection.class), weight: ""});
      }
      return fruitRow(detection, snapshot, state.fruits.get(detection.objectId));
    });
    items.replaceChildren(...rows.map(entry => entry.row));
    dishWeight.value = state.dishWeight;
    for (const mode of modes) mode.checked = mode.value === state.mode;
    render();
    dialog.showModal();
  });
  dialog.addEventListener("close", () => {
    if (sceneId && calculated) saveNutrition(sceneId, calculated);
  });

  for (const mode of modes) {
    mode.addEventListener("change", () => {
      state.mode = mode.value;
      render();
    });
  }
  dishWeight.addEventListener("input", () => {
    state.dishWeight = dishWeight.value;
    render();
  });

  return {
    setAvailable(available) {
      openButton.hidden = !available;
    },
  };
}
