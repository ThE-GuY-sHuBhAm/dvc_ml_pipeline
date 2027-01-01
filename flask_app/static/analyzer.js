(() => {
  "use strict";

  const get = id => document.getElementById(id);
  const form = get("analyzer");
  const field = get("review");
  const clear = get("clear");
  const submit = get("analyze");
  const example = get("example");
  const panel = get("prediction");
  const outputs = [get("waiting"), get("loading"), get("failure"), panel];
  const samples = [
    "The cast brought every scene to life. I loved the quiet ending and the wonderful, lively story.",
    "The plot was dull and boring. Even the beautiful scenery couldn't keep me interested."
  ];
  const maxChars = 10000;
  const maxBytes = 64 * 1024;
  let sampleIndex = 0;
  let pending = false;

  function show(view) {
    for (const output of outputs) output.hidden = output !== view;
  }

  function feedback(message = "") {
    get("feedback").textContent = message;
    field.setAttribute("aria-invalid", String(Boolean(message)));
    field.parentElement.classList.toggle("invalid", Boolean(message));
  }

  // HTML maxlength counts UTF-16 code units. The API counts Unicode code points.
  function updateCount() {
    let length = 0;
    for (const char of field.value) length += 1;
    get("count").textContent = length.toLocaleString("en-US") + " / ";
    clear.disabled = pending || !length;
    example.disabled = pending || Boolean(field.value.trim() && !samples.includes(field.value));
    return length;
  }

  function changed() {
    show(get("waiting"));
    const long = updateCount() > maxChars;
    feedback(long ? "Shorten your review to 10,000 characters or fewer." : "");
    return !long;
  }

  function busy(value) {
    pending = value;
    field.readOnly = value;
    submit.disabled = value;
    form.setAttribute("aria-busy", String(value));
    get("verb").textContent = value ? "Analyzing…" : "Analyze sentiment";
    updateCount();
  }

  function revealResult() {
    if (window.matchMedia("(max-width: 780px)").matches) {
      get("result-title").scrollIntoView({block: "nearest"});
      document.querySelector(".output").scrollIntoView({block: "nearest"});
    }
  }

  function failure(title, help) {
    get("failure-title").textContent = title;
    get("failure-help").textContent = help;
    show(get("failure"));
    revealResult();
  }

  function rejected(status) {
    if (status === 400 || status === 413) {
      feedback(status === 413
        ? "This request is too large. Shorten your review and try again."
        : "Enter a review with words to analyze. Links or punctuation alone may leave no text.");
      show(get("waiting"));
      field.focus();
    } else if (status === 503) {
      failure("Model currently unavailable", "Your review is still here. Please try again later.");
    } else if (status === 415) {
      failure("Unsupported request format", "Refresh the page and try again.");
    } else {
      failure("Analysis failed", "We couldn’t analyze this review. Please try again.");
    }
  }

  const isProbability = n => Number.isFinite(n) && n >= 0 && n <= 1;
  const percent = new Intl.NumberFormat("en-US", {style: "percent", maximumFractionDigits: 2});

  function render(data) {
    const {label, sentiment, positive_probability: positive, confidence} = data || {};
    if ((label !== 0 && label !== 1) || sentiment !== (label === 1 ? "positive" : "negative")
        || !isProbability(positive) || !isProbability(confidence)) {
      rejected(500);
      return;
    }
    panel.dataset.label = String(label);
    get("sentiment").textContent = label === 1 ? "Positive" : "Negative";
    get("label").textContent = "Class " + label;
    get("confidence").textContent = percent.format(confidence);
    get("positive").textContent = percent.format(positive);
    get("meter").value = confidence;
    get("probabilities").hidden = false;
    show(panel);
    revealResult();
  }

  field.addEventListener("input", changed);
  field.addEventListener("keydown", event => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !event.isComposing) {
      event.preventDefault();
      if (!pending) form.requestSubmit();
    }
  });
  form.addEventListener("reset", event => {
    event.preventDefault();
    if (pending) return;
    field.value = "";
    changed();
    field.focus();
  });
  get("again").addEventListener("click", event => {
    event.preventDefault();
    form.reset();
  });
  example.addEventListener("click", () => {
    field.value = samples[sampleIndex];
    sampleIndex = (sampleIndex + 1) % samples.length;
    changed();
    field.focus();
  });

  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (pending) return;
    if (!changed() || !field.value.trim()) {
      if (!field.value.trim()) feedback("Enter a movie review before analyzing.");
      field.focus();
      return;
    }
    const body = JSON.stringify({review: field.value});
    if (new TextEncoder().encode(body).length > maxBytes) {
      rejected(413);
      return;
    }

    busy(true);
    show(get("loading"));
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 30000);
    try {
      const response = await fetch(form.action, {
        method: "POST", headers: {"Content-Type": "application/json", "Accept": "application/json"},
        body, signal: controller.signal, cache: "no-store", mode: "same-origin", redirect: "error"
      });
      if (response.ok) render(await response.json());
      else rejected(response.status);
    } catch {
      failure("No result received", "Check the connection and try again. Your review is still here.");
    } finally {
      clearTimeout(timer);
      busy(false);
    }
  });

  form.noValidate = true;
  example.hidden = false;
  get("maximum").hidden = true;
  get("shortcut").hidden = false;
  if (/Mac|iPhone|iPad/.test(navigator.platform)) get("modifier").textContent = "⌘";
  if (typeof get("details").showModal === "function") {
    get("about").hidden = false;
    get("about").addEventListener("click", () => get("details").showModal());
  }
  updateCount();
})();
