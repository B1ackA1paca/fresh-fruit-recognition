function fileSnapshot(source) {
  if (!source) return null;
  const width = source.naturalWidth || source.videoWidth || source.width;
  const height = source.naturalHeight || source.videoHeight || source.height;
  if (!width || !height) return null;
  const canvas = document.createElement("canvas");
  const scale = Math.min(1, 960 / Math.max(width, height));
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  const context = canvas.getContext("2d", {alpha: false});
  context.fillStyle = "#fff";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas;
}

async function encode(canvas) {
  for (const quality of [0.86, 0.64, 0.46]) {
    const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", quality));
    if (blob?.size && blob.size <= 512 * 1024) return blob;
  }
  throw new Error("invalidImage");
}

async function recordBody(record) {
  if (!record.original) throw new Error("invalidImage");
  const [original, marked] = await Promise.all([encode(record.original), record.marked ? encode(record.marked) : null]);
  const {id, owner, kind, mode, title, counts, targets, shown, detections, nutrition} = record;
  const header = JSON.stringify({id, owner, kind, mode, title, counts, targets, shown, detections, nutrition, originalSize: original.size});
  return new Blob(marked ? [header, "\n", original, marked] : [header, "\n", original], {type: "application/octet-stream"});
}

export function attachAccounts(language, getSnapshot, setStatistics = () => {}) {
  const {text, fruitName} = language;
  const dialog = document.querySelector("#account-dialog");
  const accountButton = document.querySelector("#account-open");
  const accountName = document.querySelector("#account-name");
  const tabs = Array.from(dialog.querySelectorAll("[data-account-view]"));
  const message = document.querySelector("#account-message");
  const authSection = document.querySelector("#account-auth");
  const authForm = document.querySelector("#auth-form");
  const authSwitch = document.querySelector("#auth-switch");
  const authSubmit = document.querySelector("#auth-submit");
  const passwordInput = document.querySelector("#auth-password");
  const registerHint = document.querySelector("#auth-hint");
  const httpsMessage = document.querySelector("#account-https");
  const secureLink = document.querySelector("#account-secure-link");
  const historySection = document.querySelector("#account-history");
  const historyDownload = document.querySelector("#history-download");
  const historyExport = document.querySelector("#history-export");
  const clearVideos = document.querySelector("#clear-video-history");
  const historyList = document.querySelector("#history-list");
  const settings = document.querySelector("#account-settings");
  const sharingInputs = Array.from(settings.querySelectorAll('[name="history-sharing"]'));
  const passwordForm = document.querySelector("#password-form");
  const logout = document.querySelector("#logout");
  const saveMessage = document.querySelector("#save-message");

  let user = null;
  let secure = false;
  let secureUrl = "";
  let sessionLoading = true;
  let register = false;
  let view = "mine";
  let activeRequest = 0;
  let statisticsRequest = 0;
  let notice = "";
  let historyNotice = "";
  let records = [];
  const saves = new Map();
  const videoUploads = new Set();
  let resultId = "";
  let resultKind = "";
  let resultHasFruit = false;
  let clearingVideos = false;
  let formBusy = false;

  async function api(route, method = "GET", body) {
    const options = {method, credentials: "same-origin", cache: "no-store"};
    if (body instanceof Blob) {
      options.body = body;
    } else if (body) {
      options.body = JSON.stringify(body);
      options.headers = {"Content-Type": "application/json"};
    }
    let response, payload;
    try {
      response = await fetch(`/api/fresh/${route}`, options);
      payload = await response.json();
    } catch { throw new Error("accountUnavailable"); }
    if (!response.ok) throw new Error(payload.error || "accountUnavailable");
    return payload;
  }

  function showNotice(key = "", isError = false) {
    notice = key;
    message.textContent = key ? text(key) : "";
    message.toggleAttribute("data-error", isError);
  }

  function renderSave() {
    const saved = user && resultId ? saves.get(`${user.username}:${resultId}`) : null;
    const label = saved?.notice || (resultId && !user && !sessionLoading && secure ? "signInToSave" : "");
    const caption = label ? text(label) : "";
    if (saveMessage.textContent !== caption) saveMessage.textContent = caption;
    saveMessage.toggleAttribute("data-error", Boolean(saved?.error));
  }

  function renderHistoryActions() {
    historyDownload.hidden = view !== "mine" || !records.length;
    historyExport.hidden = historyDownload.hidden || !records.some(item => Object.hasOwn(item, "detections"));
    clearVideos.hidden = view !== "mine" || !user || !records.some(item => item.kind === "video");
    clearVideos.disabled = clearingVideos;
  }

  function renderAccount() {
    accountName.textContent = user ? user.username : text("guest");
    accountButton.textContent = user ? user.username[0].toUpperCase() : document.documentElement.lang === "ru" ? "Г" : "G";
    accountButton.setAttribute("aria-label", user ? `${text("account")} · ${user.username}` : text("guestAccount"));
    accountButton.setAttribute("aria-expanded", String(dialog.open));
    for (const tab of tabs) {
      tab.hidden = tab.dataset.accountView === "settings" && !user;
      tab.setAttribute("aria-current", String(tab.dataset.accountView === view));
    }
    authSection.hidden = Boolean(user) || view !== "mine";
    historySection.hidden = !(view === "shared" || (view === "mine" && user));
    settings.hidden = view !== "settings" || !user;
    renderHistoryActions();
    authForm.hidden = !secure;
    httpsMessage.hidden = secure || sessionLoading;
    secureLink.hidden = secure || !secureUrl;
    if (secureUrl) {
      const url = new URL(secureUrl);
      url.search = location.search;
      url.searchParams.delete("plan");
      url.searchParams.set("lang", document.documentElement.lang);
      url.searchParams.set("account", "history");
      url.hash = "quick-start";
      secureLink.href = url;
    }
    authSubmit.dataset.copy = register ? "register" : "signIn";
    authSwitch.dataset.copy = register ? "signIn" : "register";
    authSubmit.textContent = text(authSubmit.dataset.copy);
    authSwitch.textContent = text(authSwitch.dataset.copy);
    passwordInput.autocomplete = register ? "new-password" : "current-password";
    passwordInput.minLength = register ? 12 : 1;
    registerHint.hidden = !register;
    for (const option of sharingInputs) option.checked = (option.value === "public") === Boolean(user?.sharing);
    showNotice(notice, message.hasAttribute("data-error"));
    renderSave();
  }

  function historyTable(result) {
    const table = document.createElement("table");
    table.className = "history-table";
    const header = table.createTHead().insertRow();
    for (const key of ["fruit", "target", "actual", "difference"]) {
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = text(key);
      header.append(cell);
    }
    const body = table.createTBody();
    const names = new Set([...Object.keys(result.targets), ...Object.keys(result.counts)]);
    for (const name of names) {
      const target = Object.hasOwn(result.targets, name) ? result.targets[name] : null;
      const actual = Object.hasOwn(result.counts, name) ? result.counts[name] : 0;
      const difference = target === null ? null : actual - target;
      const row = body.insertRow();
      row.insertCell().textContent = fruitName(name);
      row.insertCell().textContent = target ?? "—";
      row.insertCell().textContent = actual;
      const delta = row.insertCell();
      delta.textContent = difference === null ? "—" : difference > 0 ? `+${difference}` : difference;
      delta.dataset.delta = difference === null ? "" : difference < 0 ? "below" : difference === 0 ? "exact" : "above";
    }
    return table;
  }

  function resultLink(url, label, download = "") {
    const link = document.createElement("a");
    link.className = "workspace-button";
    link.href = url;
    link.textContent = text(label);
    if (download) link.download = download;
    else {
      link.target = "_blank";
      link.rel = "noopener";
    }
    return link;
  }

  function renderHistory() {
    historyList.replaceChildren();
    renderHistoryActions();
    if (!records.length) {
      const empty = document.createElement("p");
      empty.textContent = text(historyNotice || (view === "shared" ? "emptyShared" : "emptyHistory"));
      historyList.append(empty);
    }
    const formatter = new Intl.DateTimeFormat(document.documentElement.lang, {dateStyle: "medium", timeStyle: "short"});
    for (const result of records) {
      const details = document.createElement("details");
      details.className = "history-entry";
      const summary = document.createElement("summary");
      if (result.image) {
        const thumbnail = document.createElement("img");
        thumbnail.src = result.image;
        thumbnail.alt = "";
        thumbnail.loading = "lazy";
        summary.append(thumbnail);
      }
      const heading = document.createElement("span");
      const title = document.createElement("strong");
      title.textContent = result.title || text(result.kind);
      const date = document.createElement("time");
      const timestamp = new Date(result.created * 1000);
      date.dateTime = timestamp.toISOString();
      date.textContent = formatter.format(timestamp);
      heading.append(title, date);
      summary.append(heading);
      const buttons = document.createElement("div");
      buttons.className = "account-buttons";
      if (result.image) buttons.append(resultLink(result.image, "openImage"));
      if (view === "mine") {
        buttons.append(resultLink(result.original, "original", "fresh-original.jpg"));
        if (Object.hasOwn(result, "detections")) {
          buttons.append(resultLink(`/api/fresh/history/${result.id}/result.json`, "downloadResultJson", "fresh-result.json"));
        }
      }
      if (view === "mine" || result.canDelete) {
        const remove = document.createElement("button");
        remove.type = "button";
        remove.className = "workspace-button";
        remove.dataset.delete = result.id;
        remove.textContent = text("removeResult");
        buttons.append(remove);
      }
      details.append(summary, historyTable(result));
      if (result.nutrition) {
        const {grams, kcal, protein, fat, carbs} = result.nutrition;
        const number = new Intl.NumberFormat(document.documentElement.lang, {maximumFractionDigits: 1});
        const unit = text("gramsUnit");
        const caption = document.createElement("p");
        caption.textContent = [
          `${number.format(grams)} ${unit}`,
          `${number.format(Math.round(kcal))} ${text("calorieUnit")}`,
          `${text("calorieProtein")} ${number.format(protein)} ${unit}`,
          `${text("calorieFat")} ${number.format(fat)} ${unit}`,
          `${text("calorieCarbs")} ${number.format(carbs)} ${unit}`,
        ].join(" · ");
        details.append(caption);
      }
      details.append(buttons);
      historyList.append(details);
    }
  }

  async function loadHistory() {
    const request = ++activeRequest;
    const requestedView = view;
    records = [];
    historyNotice = "loadingHistory";
    renderHistory();
    try {
      const result = await api(requestedView === "shared" ? "shared" : "history");
      if (request !== activeRequest || view !== requestedView) return;
      records = result.results;
      historyNotice = "";
    } catch (error) {
      if (request !== activeRequest || view !== requestedView) return;
      if (error.message === "signInRequired" && requestedView === "mine") {
        user = null;
        refreshStatistics();
        renderAccount();
        showNotice("signInRequired", true);
        return;
      }
      historyNotice = error.message;
    }
    renderHistory();
  }

  async function refreshStatistics() {
    const request = ++statisticsRequest;
    const personal = Boolean(user);
    setStatistics({personal});
    try {
      const {results} = await api(personal ? "history" : "shared");
      if (request !== statisticsRequest) return;
      let fruits = 0;
      for (const result of results) {
        for (const count of Object.values(result.counts)) fruits += count;
      }
      setStatistics({personal, results: results.length, fruits});
    } catch {
      // The summary displays a dash when history cannot be loaded.
    }
  }

  function changeView(next) {
    view = next === "settings" && !user ? "mine" : next;
    ++activeRequest;
    showNotice();
    renderAccount();
    if (view === "shared" || (view === "mine" && user)) loadHistory();
  }

  function open(next) {
    if (!dialog.open) dialog.showModal();
    changeView(next || (user ? "settings" : "mine"));
  }

  async function readSession() {
    const result = await api("session");
    user = result.user;
    secure = result.secure;
    if (result.secureUrl) {
      try {
        const url = new URL(result.secureUrl);
        if (url.protocol === "https:") secureUrl = url.origin;
      } catch { /* An empty link is safer than an invalid deployment URL. */ }
    }
  }

  async function uploadRecord(body, owner, retry = true) {
    if (user?.username !== owner) return false;
    try {
      return await api("history", "POST", body);
    } catch (error) {
      if (!retry || !["accountUnavailable", "tryLater"].includes(error.message)) throw error;
      await new Promise(resolve => setTimeout(resolve, 600));
      return uploadRecord(body, owner, false);
    }
  }

  async function flushNutrition(state) {
    if (!state.savedId || !state.pendingNutrition || state.writingNutrition) return;
    state.writingNutrition = true;
    try {
      while (state.pendingNutrition && !state.removed && user?.username === state.owner) {
        const nutrition = state.pendingNutrition;
        state.pendingNutrition = null;
        await api(`history/${state.savedId}/nutrition`, "POST", {owner: state.owner, nutrition});
        state.notice = "resultSaved";
        state.error = false;
      }
      if (dialog.open && view === "mine" && user?.username === state.owner) await loadHistory();
    } catch (error) {
      state.notice = error.message;
      state.error = true;
    } finally {
      state.writingNutrition = false;
      renderSave();
    }
  }

  async function saveCurrent() {
    if (!resultId || !user || sessionLoading || (resultKind === "video" && clearingVideos)) return;
    const owner = user.username;
    const key = `${owner}:${resultId}`;
    const previous = saves.get(key);
    if (previous && (previous.removed || previous.hasFruit || !resultHasFruit)) return;

    const state = {owner, kind: resultKind, notice: "savingResult", hasFruit: resultHasFruit, error: false};
    saves.set(key, state);
    renderSave();
    let upload;
    try {
      const current = getSnapshot();
      const record = {...current, owner, original: fileSnapshot(current?.original), marked: fileSnapshot(current?.marked)};
      if (!record.original) throw new Error("invalidImage");
      upload = recordBody(record).then(body => uploadRecord(body, owner));
      if (state.kind === "video") videoUploads.add(upload);
      const uploaded = await upload;
      if (!uploaded) {
        if (saves.get(key) === state) saves.delete(key);
        return;
      }
      state.savedId = uploaded.id;
      state.notice = "resultSaved";
      flushNutrition(state);
      if (user?.username !== owner) return;
      refreshStatistics();
      if (dialog.open && view === "mine") await loadHistory();
    } catch (error) {
      state.notice = error.message;
      state.error = true;
      if (error.message === "signInRequired" && user?.username === owner) {
        if (saves.get(key) === state) saves.delete(key);
        user = null;
        refreshStatistics();
        renderAccount();
      }
    } finally {
      videoUploads.delete(upload);
      renderSave();
    }
  }

  accountButton.addEventListener("click", () => open());
  document.querySelector("#history-open").addEventListener("click", () => open("mine"));
  dialog.addEventListener("close", () => {
    accountButton.setAttribute("aria-expanded", "false");
    passwordInput.value = "";
    passwordForm.reset();
  });
  for (const tab of tabs) tab.addEventListener("click", () => changeView(tab.dataset.accountView));

  authSwitch.addEventListener("click", () => {
    register = !register;
    passwordInput.value = "";
    showNotice();
    renderAccount();
  });
  authForm.addEventListener("submit", async event => {
    event.preventDefault();
    if (formBusy || !secure) return;
    const body = Object.fromEntries(new FormData(authForm));
    formBusy = authSubmit.disabled = authSwitch.disabled = true;
    try {
      user = (await api(register ? "register" : "login", "POST", body)).user;
      authForm.reset();
      register = false;
      refreshStatistics();
      changeView("mine");
      saveCurrent();
    } catch (error) {
      showNotice(error.message, true);
    } finally {
      passwordInput.value = "";
      formBusy = authSubmit.disabled = authSwitch.disabled = false;
    }
  });

  for (const option of sharingInputs) {
    option.addEventListener("change", async () => {
      showNotice();
      for (const input of sharingInputs) input.disabled = true;
      try {
        user = (await api("sharing", "POST", {sharing: option.value === "public"})).user;
        showNotice("sharingSaved");
      } catch (error) {
        showNotice(error.message, true);
      } finally {
        for (const input of sharingInputs) input.disabled = false;
        renderAccount();
      }
    });
  }

  passwordForm.addEventListener("submit", async event => {
    event.preventDefault();
    const button = passwordForm.querySelector("button");
    if (button.disabled) return;
    showNotice();
    button.disabled = true;
    try {
      user = (await api("password", "POST", Object.fromEntries(new FormData(passwordForm)))).user;
      showNotice("passwordChanged");
    } catch (error) {
      showNotice(error.message, true);
    } finally {
      passwordForm.reset();
      button.disabled = false;
    }
  });

  logout.addEventListener("click", async () => {
    logout.disabled = true;
    try {
      await api("logout", "POST");
      user = null;
      records = [];
      refreshStatistics();
      changeView("mine");
    } catch (error) {
      showNotice(error.message, true);
    } finally {
      logout.disabled = false;
    }
  });

  historyList.addEventListener("click", async event => {
    const button = event.target.closest("[data-delete]");
    const result = records.find(item => item.id === button?.dataset.delete);
    if (!user || !result || (view !== "mine" && !result.canDelete)
        || (result.kind === "video" && clearingVideos) || !window.confirm(text("confirmRemove"))) return;
    const owner = user.username;
    const scope = view === "shared" ? "shared" : "history";
    const video = result.kind === "video";
    button.disabled = true;
    if (video) clearingVideos = true;
    renderHistoryActions();
    try {
      if (video) await Promise.allSettled(videoUploads);
      if (user?.username !== owner) return;
      await api(`${scope}/${result.id}`, "DELETE");
      if (video) forgetVideos(owner, result.id);
      refreshStatistics();
      await loadHistory();
    } catch (error) {
      showNotice(error.message, true);
    } finally {
      if (video) clearingVideos = false;
      button.disabled = false;
      renderHistoryActions();
      renderSave();
    }
  });

  function forgetVideos(owner, id) {
    for (const state of saves.values()) {
      if (state.owner === owner && state.kind === "video" && (!id || state.savedId === id)) {
        state.removed = true;
        state.notice = "";
        state.error = false;
      }
    }
  }

  clearVideos.addEventListener("click", async () => {
    if (view !== "mine" || !user || clearVideos.disabled || !window.confirm(text("confirmClearVideoHistory"))) return;
    const owner = user.username;
    clearingVideos = true;
    renderHistoryActions();
    try {
      await Promise.allSettled(videoUploads);
      if (user?.username !== owner) return;
      await api("history/videos", "DELETE", {owner});
      forgetVideos(owner);
      refreshStatistics();
      if (view === "mine" && user?.username === owner) {
        await loadHistory();
        showNotice("videoHistoryCleared");
      }
    } catch (error) {
      if (user?.username === owner) showNotice(error.message, true);
    } finally {
      clearingVideos = false;
      renderHistoryActions();
      renderSave();
    }
  });

  readSession().catch(error => showNotice(error.message, true)).finally(() => {
    sessionLoading = false;
    refreshStatistics();
    renderAccount();
    if (new URLSearchParams(location.search).get("account") === "history") open("mine");
    else if (dialog.open && view === "mine" && user) loadHistory();
    saveCurrent();
  });

  renderAccount();
  return {
    saveNutrition(id, nutrition) {
      const state = user && saves.get(`${user.username}:${id}`);
      if (!state || state.removed) return;
      state.pendingNutrition = nutrition;
      flushNutrition(state);
    },
    resultAvailable(id, kind = "", hasFruit = false) {
      if (resultId === id && resultKind === kind && resultHasFruit === hasFruit) return;
      resultId = id;
      resultKind = kind;
      resultHasFruit = hasFruit;
      renderSave();
      saveCurrent();
    },
    translate() {
      renderAccount();
      if (dialog.open && !historySection.hidden) renderHistory();
    }
  };
}
