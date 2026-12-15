import { renderGauge, renderWaterfall } from "./charts.js";
import { getLang, setLang, t } from "./i18n.js";

const form = document.getElementById("predictionForm");
const formError = document.getElementById("formError");
const submitButton = document.getElementById("submitButton");
const resultEmpty = document.getElementById("resultEmpty");
const resultContent = document.getElementById("resultContent");
const resultCard = document.getElementById("resultCard");
const langToggle = document.getElementById("langToggle");
const themeToggle = document.getElementById("themeToggle");

const state = {
  result: null,
  inputs: null,
  chronologicalAge: null,
};

function currentLang() {
  return getLang();
}

function fieldInputs() {
  return form ? Array.from(form.querySelectorAll("input[data-key]")) : [];
}

function ageInput() {
  return document.getElementById("chronologicalAge");
}

function signed(value) {
  const number = Number(value);
  if (!Number.isFinite(number) || number === 0) return "0.0";
  return `${number > 0 ? "+" : ""}${number.toFixed(1)}`;
}

function years() {
  return t("years");
}

function formatInterval(interval) {
  const [lower, upper] = interval || [];
  if (!Number.isFinite(Number(lower)) || !Number.isFinite(Number(upper))) return "—";
  return `${Number(lower).toFixed(1)}–${Number(upper).toFixed(1)} ${years()}`;
}

function fieldWrap(input) {
  return input.closest(".field");
}

function clearFieldError(input) {
  const wrap = fieldWrap(input);
  if (wrap) wrap.classList.remove("has-error");
  const error = document.getElementById(`error-${input.dataset.key}`);
  if (error) {
    error.hidden = true;
    error.textContent = "";
  }
  input.removeAttribute("aria-invalid");
}

function setFieldError(input, message) {
  const wrap = fieldWrap(input);
  if (wrap) wrap.classList.add("has-error");
  const error = document.getElementById(`error-${input.dataset.key}`);
  if (error) {
    error.textContent = message;
    error.hidden = false;
  }
  input.setAttribute("aria-invalid", "true");
}

function clearAgeError() {
  const input = ageInput();
  if (!input) return;
  const row = input.closest(".age-row");
  if (row) row.classList.remove("has-error");
  input.removeAttribute("aria-invalid");
}

function setAgeError(message) {
  const input = ageInput();
  if (!input) return;
  const row = input.closest(".age-row");
  if (row) row.classList.add("has-error");
  input.setAttribute("aria-invalid", "true");
  if (formError) {
    formError.hidden = false;
    formError.textContent = message;
  }
}

function clearSummary() {
  if (!formError) return;
  formError.hidden = true;
  formError.textContent = "";
}

function showSummary(messages) {
  if (!formError) return;
  formError.hidden = false;
  formError.textContent = messages.join("\n");
}

function validateFeatureInput(input) {
  const raw = input.value.trim();
  if (!raw) return { valid: false, message: t("error.required") };
  const value = Number(raw);
  if (!Number.isFinite(value)) return { valid: false, message: t("error.number") };
  const min = Number(input.dataset.hardMin);
  const max = Number(input.dataset.hardMax);
  if (!Number.isFinite(min) || !Number.isFinite(max)) return { valid: true, value };
  if (value < min || value > max) {
    return {
      valid: false,
      message: t("error.range", { min: String(min), max: String(max) }),
    };
  }
  if (value === 0 && input.dataset.allowZero === "false") {
    return { valid: false, message: t("error.positive") };
  }
  return { valid: true, value };
}

function validateAge() {
  const input = ageInput();
  if (!input) return { valid: true, value: null };
  const raw = input.value.trim();
  if (!raw) return { valid: true, value: null };
  const value = Number(raw);
  if (!Number.isFinite(value) || value < 18 || value > 100) {
    return { valid: false, message: t("error.ageRange") };
  }
  return { valid: true, value };
}

function resetResult() {
  state.result = null;
  state.inputs = null;
  state.chronologicalAge = null;
  if (resultEmpty) resultEmpty.hidden = false;
  if (resultContent) resultContent.hidden = true;
  if (resultCard) resultCard.classList.remove("has-result");
  const explanation = document.getElementById("explanationSection");
  if (explanation) explanation.hidden = true;
}

function setLoading(loading) {
  if (!submitButton) return;
  submitButton.disabled = loading;
  submitButton.classList.toggle("is-loading", loading);
  if (form) form.setAttribute("aria-busy", loading ? "true" : "false");
}

function flagMessage(flag) {
  const lang = currentLang();
  return flag[`message_${lang}`] || flag.message_en || flag.message_zh || "";
}

function reliabilityLabel(value) {
  if (value === "high" || value === "medium" || value === "low") {
    return t(`reliability.${value}`);
  }
  return "—";
}

function topContributions(contributions) {
  return (Array.isArray(contributions) ? contributions : [])
    .filter((item) => Math.abs(Number(item.shap)) > 0.05)
    .slice(0, 3);
}

function buildNarrative(data) {
  const items = topContributions(data.contributions);
  if (!items.length) return t("narrative.none");
  const lang = currentLang();
  const parts = items.map((item) => {
    const label = lang === "en" ? item.label_en : item.label_zh;
    return t("narrative.item", { label, value: signed(item.shap) });
  });
  return `${t("narrative.prefix")} ${parts.join(lang === "zh" ? "、" : ", ")}`;
}

function renderResult(data) {
  state.result = data;
  if (resultEmpty) resultEmpty.hidden = true;
  if (resultContent) resultContent.hidden = false;
  if (resultCard) resultCard.classList.add("has-result");
  const explanation = document.getElementById("explanationSection");
  if (explanation) explanation.hidden = false;

  const prediction = data.prediction;
  const age = Number(prediction.age);
  const ageNode = document.getElementById("predictedAge");
  if (ageNode) ageNode.textContent = age.toFixed(1);
  const interval80 = document.getElementById("interval80");
  if (interval80) interval80.textContent = formatInterval(prediction.interval_80);
  const interval90 = document.getElementById("interval90");
  if (interval90) interval90.textContent = formatInterval(prediction.interval_90);

  const badge = document.getElementById("reliabilityBadge");
  if (badge) {
    const reliability = data.quality.reliability;
    badge.className = `badge badge-${reliability}`;
    badge.textContent = reliabilityLabel(reliability);
  }

  const gauge = document.getElementById("ageGauge");
  if (gauge) {
    renderGauge(gauge, {
      age,
      lower: prediction.interval_80[0],
      upper: prediction.interval_80[1],
      ageMin: prediction.training_age_range[0],
      ageMax: prediction.training_age_range[1],
    });
  }

  const warning = document.getElementById("resultWarning");
  if (warning) {
    const flags = Array.isArray(data.quality.flags) ? data.quality.flags : [];
    if (flags.length) {
      const messages = flags.slice(0, 3).map(flagMessage).filter(Boolean);
      if (flags.length > 3) {
        messages.push(t("warning.more", { count: flags.length - 3 }));
      }
      warning.textContent = messages.join(" ");
      warning.hidden = false;
    } else {
      warning.textContent = "";
      warning.hidden = true;
    }
  }

  const accelerationBlock = document.getElementById("accelerationBlock");
  if (accelerationBlock) {
    const acceleration = data.acceleration;
    if (acceleration) {
      accelerationBlock.hidden = false;
      const chrono = document.getElementById("chronoDisplay");
      if (chrono) chrono.textContent = `${Number(acceleration.chronological_age).toFixed(0)} ${years()}`;
      const delta = document.getElementById("deltaValue");
      if (delta) {
        delta.textContent = `${signed(acceleration.delta)} ${years()}`;
        delta.className = `delta-${acceleration.status}`;
      }
      const status = document.getElementById("deltaStatus");
      if (status) {
        status.textContent = t(`delta.${acceleration.status}Text`);
        status.className = `delta-status delta-${acceleration.status}`;
      }
    } else {
      accelerationBlock.hidden = true;
    }
  }

  const narrative = document.getElementById("narrative");
  if (narrative) narrative.textContent = buildNarrative(data);

  const waterfall = document.getElementById("waterfall");
  if (waterfall) {
    renderWaterfall(waterfall, data.contributions, prediction.base_value, age);
  }
}

function collectInputs() {
  const features = {};
  for (const input of fieldInputs()) {
    features[input.dataset.key] = Number(input.value);
  }
  const age = validateAge();
  return { features, chronologicalAge: age.value };
}

function validateAll() {
  clearSummary();
  clearAgeError();
  const messages = [];
  let firstInvalid = null;
  for (const input of fieldInputs()) {
    const result = validateFeatureInput(input);
    if (!result.valid) {
      const label = currentLang() === "en" ? input.dataset.labelEn : input.dataset.labelZh;
      const message = `${label}: ${result.message}`;
      setFieldError(input, result.message);
      messages.push(message);
      if (!firstInvalid) firstInvalid = input;
    } else {
      clearFieldError(input);
    }
  }
  const age = validateAge();
  if (!age.valid) {
    const message = `${currentLang() === "en" ? "Chronological age" : "实际年龄"}: ${age.message}`;
    setAgeError(message);
    messages.push(message);
    firstInvalid = firstInvalid || ageInput();
  }
  if (messages.length) {
    showSummary([t("error.summary", { count: messages.length }), ...messages]);
    firstInvalid?.focus();
    return { ok: false };
  }
  return { ok: true, ...collectInputs() };
}

const REQUEST_TIMEOUT_MS = 20000;

async function submitPrediction(event) {
  event.preventDefault();
  const validation = validateAll();
  if (!validation.ok) return;

  setLoading(true);
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    const response = await fetch("/api/v1/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        features: validation.features,
        chronological_age: validation.chronologicalAge,
        locale: currentLang(),
      }),
      signal: controller.signal,
    });
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      handleApiError(response.status, payload);
      return;
    }
    state.inputs = validation.features;
    state.chronologicalAge = validation.chronologicalAge;
    renderResult(payload);
  } catch (error) {
    showSummary([error?.name === "AbortError" ? t("error.timeout") : t("error.network")]);
  } finally {
    window.clearTimeout(timeoutId);
    setLoading(false);
  }
}

function handleApiError(status, payload) {
  clearSummary();
  const fields = payload?.error?.fields;
  if (Array.isArray(fields) && fields.length) {
    const messages = [];
    for (const field of fields) {
      const message = field[`message_${currentLang()}`] || field.message_en || field.message_zh;
      if (!message) continue;
      if (field.key === "chronological_age") {
        setAgeError(message);
      } else {
        const input = fieldInputs().find((node) => node.dataset.key === field.key);
        if (input) {
          setFieldError(input, message);
        }
      }
      messages.push(message);
    }
    if (messages.length) {
      showSummary([t("error.summary", { count: messages.length }), ...messages]);
      return;
    }
  }
  if (status === 503) {
    showSummary([t("error.server")]);
  } else if (status === 422) {
    showSummary([t("error.invalid")]);
  } else {
    showSummary([t("error.server")]);
  }
}

function applyLanguage() {
  document.querySelectorAll(".has-error").forEach((node) => node.classList.remove("has-error"));
  document.querySelectorAll(".field-error").forEach((node) => {
    node.hidden = true;
    node.textContent = "";
  });
  clearSummary();
  clearAgeError();
  if (state.result) renderResult(state.result);
}

function setupGlobalControls() {
  langToggle?.addEventListener("click", () => {
    setLang(currentLang() === "zh" ? "en" : "zh");
    applyLanguage();
  });

  themeToggle?.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem("theme", next);
    } catch (error) {
      /* storage may be unavailable */
    }
  });
}

function setupForm() {
  form.addEventListener("submit", submitPrediction);

  for (const input of fieldInputs()) {
    input.addEventListener("blur", () => {
      const result = validateFeatureInput(input);
      if (!result.valid) setFieldError(input, result.message);
    });
    input.addEventListener("input", () => {
      clearSummary();
      if (!input.value.trim()) {
        clearFieldError(input);
        return;
      }
      const result = validateFeatureInput(input);
      if (result.valid) clearFieldError(input);
    });
  }

  ageInput()?.addEventListener("input", () => {
    clearSummary();
    clearAgeError();
  });
  ageInput()?.addEventListener("blur", () => {
    const result = validateAge();
    if (!result.valid) setAgeError(result.message);
  });

  document.getElementById("demoButton")?.addEventListener("click", () => {
    for (const input of fieldInputs()) {
      input.value = input.dataset.example || input.dataset.median;
      clearFieldError(input);
    }
    const age = ageInput();
    if (age) {
      age.value = "50";
      clearAgeError();
    }
    clearSummary();
    resetResult();
    fieldInputs()[0]?.focus();
  });

  form.addEventListener("reset", () => {
    window.setTimeout(() => {
      for (const input of fieldInputs()) clearFieldError(input);
      clearAgeError();
      clearSummary();
      resetResult();
    }, 0);
  });

  document.getElementById("printButton")?.addEventListener("click", () => {
    if (state.result) window.print();
  });

  document.getElementById("downloadButton")?.addEventListener("click", () => {
    if (!state.result) return;
    const payload = {
      generated_at: new Date().toISOString(),
      model: state.result.model,
      inputs: state.inputs,
      chronological_age: state.chronologicalAge,
      response: state.result,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    const stamp = new Date().toISOString().slice(0, 19).replaceAll(":", "").replace("T", "-");
    link.href = url;
    link.download = `immune-age-${stamp}.json`;
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  });
}

setupGlobalControls();
if (form) {
  setupForm();
}
