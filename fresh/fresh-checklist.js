export function createChecklist(language) {
  const {text, fruitName, resolveFruit} = language;
  const panel = document.querySelector("#checklist");
  const trigger = document.querySelector("#checklist-open");
  const rows = document.querySelector("#checklist-rows");
  const suggestions = document.querySelector("#checklist-suggestions");
  const entry = document.querySelector("#checklist-fruit");
  const message = document.querySelector("#checklist-message");
  const defaults = ["apple", "banana", "pear", "orange"];
  const items = new Map();
  const targets = new Map(defaults.map(name => [name, 0]));
  let actual = null;
  let notice = "";

  const isFruit = value => Boolean(value && value.length <= 64 && /\p{L}/u.test(value) && /^[\p{L}\p{M}\p{N} ()_-]+$/u.test(value));

  try {
    const stored = JSON.parse(localStorage.getItem("fresh-checklist") || "{}");
    for (const [name, amount] of Object.entries(stored).slice(0, 30)) {
      if (isFruit(name) && Number.isInteger(amount) && amount >= 1 && amount <= 99999) targets.set(name, amount);
    }
  } catch { /* The checklist is usable even when browser storage is disabled. */ }

  function snapshot() {
    return Object.fromEntries([...targets].filter(([, quantity]) => quantity > 0));
  }

  function saveTargets() {
    try { localStorage.setItem("fresh-checklist", JSON.stringify(snapshot())); } catch { /* Keep this visit's values in memory. */ }
  }

  function showMessage(key = "") {
    notice = key;
    message.textContent = key ? text(key) : "";
    message.toggleAttribute("data-error", Boolean(key));
  }

  function updateRow(name) {
    const {fact, delta} = items.get(name);
    const found = actual && (actual.get(name) || 0);
    const difference = found !== null && targets.get(name) ? found - targets.get(name) : null;
    const factText = found === null ? "—" : String(found);
    const deltaText = difference === null ? "—" : difference > 0 ? `+${difference}` : String(difference);
    const deltaState = difference === null ? "" : difference < 0 ? "below" : difference === 0 ? "exact" : "above";
    if (fact.textContent !== factText) fact.textContent = factText;
    if (delta.textContent !== deltaText) delta.textContent = deltaText;
    if (delta.dataset.delta !== deltaState) delta.dataset.delta = deltaState;
  }

  function addRow(name) {
    const row = document.createElement("tr");
    const label = document.createElement("th");
    label.scope = "row";
    const plan = document.createElement("td");
    const input = document.createElement("input");
    input.type = "number";
    input.min = "0";
    input.max = "99999";
    input.step = "1";
    input.inputMode = "numeric";
    const fact = document.createElement("td");
    const delta = document.createElement("td");
    plan.append(input);
    row.append(label, plan, fact, delta);
    rows.append(row);
    input.value = targets.get(name) || "";
    input.addEventListener("input", () => {
      if (!input.validity.valid) {
        showMessage("targetLimit");
        return;
      }
      targets.set(name, Number(input.value));
      saveTargets();
      showMessage();
      updateRow(name);
    });
    items.set(name, {row, label, input, fact, delta});
  }

  function translate() {
    const names = new Set([...defaults, ...targets.keys(), ...(actual?.keys() || [])]);
    suggestions.replaceChildren(...Array.from(names, name => {
      const option = document.createElement("option");
      option.value = fruitName(name);
      return option;
    }));
    for (const [name, item] of items) {
      item.label.textContent = fruitName(name);
      item.input.setAttribute("aria-label", `${text("target")} — ${fruitName(name)}`);
    }
    showMessage(notice);
  }

  function showRows() {
    for (const name of targets.keys()) {
      if (!items.has(name)) addRow(name);
      updateRow(name);
    }
    translate();
  }

  function addCustom() {
    const name = resolveFruit(entry.value);
    if (!isFruit(name)) return showMessage("invalidFruit");
    if (!targets.has(name)) {
      if (targets.size >= 30) return showMessage("checklistFull");
      targets.set(name, 0);
      showRows();
    }
    entry.value = "";
    showMessage();
    items.get(name).input.focus();
  }

  function update(counts) {
    actual = counts;
    if (!panel.hidden) for (const name of items.keys()) updateRow(name);
  }

  trigger.addEventListener("click", () => {
    panel.hidden = !panel.hidden;
    trigger.setAttribute("aria-expanded", String(!panel.hidden));
    if (!panel.hidden) showRows();
  });
  document.querySelector("#checklist-add").addEventListener("click", addCustom);
  entry.addEventListener("keydown", event => {
    if (event.key === "Enter") {
      event.preventDefault();
      addCustom();
    }
  });
  document.querySelector("#checklist-reset").addEventListener("click", () => {
    for (const [name, {row}] of items) {
      if (defaults.includes(name)) continue;
      row.remove();
      items.delete(name);
      targets.delete(name);
    }
    for (const name of defaults) {
      targets.set(name, 0);
      items.get(name).input.value = "";
    }
    saveTargets();
    showMessage();
    showRows();
  });
  showRows();
  return {update, snapshot, translate};
}
