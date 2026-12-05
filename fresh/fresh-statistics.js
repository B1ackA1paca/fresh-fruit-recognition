export function attachStatistics(language) {
  const historyResults = document.querySelector("#statistics-results");
  const historyFruits = document.querySelector("#statistics-fruits");
  const resultsLabel = document.querySelector("#statistics-results-label");
  const fruitsLabel = document.querySelector("#statistics-fruits-label");
  const testPhotos = document.querySelector("#statistics-test-photos");
  const testObjects = document.querySelector("#statistics-test-objects");
  const boxAp = document.querySelector("#statistics-box-ap");
  const maskAp = document.querySelector("#statistics-mask-ap");
  const classRows = document.querySelectorAll("[data-class-ap]");
  let evaluation;
  let history = {personal: false};

  function render() {
    const locale = document.documentElement.lang;
    const integers = new Intl.NumberFormat(locale);
    const percentages = new Intl.NumberFormat(locale, {
      style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1,
    });
    const format = (value, formatter) => Number.isFinite(value) ? formatter.format(value) : "—";

    resultsLabel.textContent = language.text(history.personal ? "mySavedResults" : "sharedSavedResults");
    fruitsLabel.textContent = language.text(history.personal ? "mySavedFruits" : "sharedSavedFruits");
    historyResults.textContent = format(history.results, integers);
    historyFruits.textContent = format(history.fruits, integers);
    testPhotos.textContent = format(evaluation?.photos, integers);
    testObjects.textContent = format(evaluation?.objects, integers);
    boxAp.textContent = format(evaluation?.boxAp, percentages);
    maskAp.textContent = format(evaluation?.maskAp, percentages);
    for (const row of classRows) {
      const value = evaluation?.classBoxAp?.[row.dataset.classAp];
      const meter = row.querySelector("meter");
      meter.hidden = !Number.isFinite(value);
      meter.value = value ?? 0;
      row.lastElementChild.textContent = format(value, percentages);
    }
  }

  fetch("./medium-evaluation.json")
    .then(response => response.ok ? response.json() : null)
    .then(value => {
      evaluation = value;
      render();
    })
    .catch(() => {});
  render();
  return {
    setHistory(value) {
      history = value;
      render();
    },
    translate: render,
  };
}
