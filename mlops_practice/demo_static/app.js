const byId = (id) => document.getElementById(id);
const preview = byId("preview");
const status = byId("status");
const stage = byId("stage");
const scores = byId("scores");
const model = byId("model");
const fileInput = byId("file");
const percent = new Intl.NumberFormat("ru", {
  style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1,
});
let classes = [];
let request;
let previewUrl;

function notify(message, className = "") {
  status.className = className;
  status.textContent = message;
}

function displayImage(file) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  byId("filename").textContent = file.name;
  byId("filename").title = file.name;
  preview.hidden = true;
  byId("drop-hint").textContent = "Предпросмотр недоступен";
  byId("placeholder").hidden = false;
  preview.onload = () => {
    preview.classList.toggle("pixels", preview.naturalWidth <= 32 && preview.naturalHeight <= 32);
    preview.hidden = false;
    byId("placeholder").hidden = true;
  };
  preview.src = previewUrl;
}

function showScores(prediction) {
  const { probabilities, model_name, model_version } = prediction;
  if (!Array.isArray(probabilities) || probabilities.length !== classes.length ||
      !probabilities.every((p) => Number.isFinite(p) && p >= 0 && p <= 1) ||
      typeof model_name !== "string" || typeof model_version !== "string") {
    throw new Error("Сервис предсказаний вернул неполный результат.");
  }
  const ranked = probabilities.map((value, index) => ({ value, name: classes[index] }))
    .sort((a, b) => b.value - a.value).slice(0, 5);
  scores.replaceChildren();
  for (const { name, value } of ranked) {
    const item = document.createElement("li");
    const label = document.createElement("div");
    const number = document.createElement("span");
    const track = document.createElement("div");
    const bar = document.createElement("div");
    label.className = "score-label";
    number.className = "score-value";
    number.textContent = percent.format(value);
    label.append(name, number);
    track.className = "score-track";
    bar.className = "score-bar";
    bar.style.width = `${value * 100}%`;
    track.append(bar);
    item.append(label, track);
    scores.append(item);
  }
  model.textContent = `Модель ${model_name} · версия ${model_version}`;
  model.hidden = scores.hidden = false;
  notify(`Первый класс — ${ranked[0].name}, ${percent.format(ranked[0].value)}.`, "sr-only");
}

async function predict(file, selectedExample) {
  if (!classes.length) return;
  request?.abort();
  const controller = new AbortController();
  request = controller;
  scores.hidden = model.hidden = true;
  for (const button of byId("examples").children) {
    button.setAttribute("aria-pressed", String(button === selectedExample));
  }
  displayImage(file);
  notify("Модель обрабатывает изображение…");
  const body = new FormData();
  body.append("file", file);
  const timer = setTimeout(() => controller.abort(), 16000);
  try {
    const response = await fetch("/api/predict", { method: "POST", body, signal: controller.signal });
    const result = await response.json().catch(() => ({}));
    if (request !== controller) return;
    if (!response.ok) {
      throw new Error(typeof result.detail === "string" ? result.detail : "Не удалось получить предсказание.");
    }
    showScores(result);
  } catch (error) {
    if (request !== controller) return;
    let message = error.message;
    if (controller.signal.aborted) message = "Сервис предсказаний не успел ответить. Попробуйте ещё раз.";
    else if (error instanceof TypeError) message = "Не удалось связаться с демо. Проверьте соединение и повторите запрос.";
    notify(message, "error");
  } finally {
    clearTimeout(timer);
  }
}

function addExample(example) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "example";
  button.setAttribute("aria-pressed", "false");
  const image = document.createElement("img");
  image.src = example.image;
  image.alt = "";
  const caption = document.createElement("span");
  const name = document.createElement("span");
  name.className = "example-name";
  name.textContent = example.class_name;
  const filename = document.createElement("span");
  filename.className = "example-file";
  filename.textContent = example.filename;
  caption.append(name, filename);
  button.append(image, caption);
  const bytes = Uint8Array.from(atob(example.image.split(",")[1]), (c) => c.charCodeAt(0));
  const file = new File([bytes], example.filename, { type: "image/png" });
  button.addEventListener("click", () => predict(file, button));
  byId("examples").append(button);
}

byId("choose").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) predict(fileInput.files[0]);
  fileInput.value = "";
});
window.addEventListener("dragover", (event) => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  stage.classList.add("dragging");
});
window.addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) stage.classList.remove("dragging");
});
window.addEventListener("drop", (event) => {
  event.preventDefault();
  stage.classList.remove("dragging");
  if (event.dataTransfer.files[0]) predict(event.dataTransfer.files[0]);
});

async function loadCatalog() {
  try {
    const response = await fetch("/api/catalog", { signal: AbortSignal.timeout(10000) });
    if (!response.ok) throw new Error();
    const catalog = await response.json();
    catalog.examples.forEach(addExample);
    classes = catalog.classes;
    byId("classes").textContent = classes.join(", ");
    byId("choose").disabled = false;
  } catch {
    byId("classes").textContent = "Список классов недоступен.";
    notify("Не удалось загрузить классы и примеры. Обновите страницу и повторите попытку.", "error");
  }
}

loadCatalog();
