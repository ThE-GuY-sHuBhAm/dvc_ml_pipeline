// Opt-in browser checks using local Chromium and Node's built-in WebSocket client.
import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {readFile, writeFile} from "node:fs/promises";
import {join} from "node:path";
import {setTimeout as wait} from "node:timers/promises";

const [chrome, profile, origin] = process.argv.slice(2);
assert.match(origin, /^http:\/\/127\.0\.0\.1:\d+$/);
const browser = spawn(chrome, [
  "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
  "--disable-background-networking", "--disable-component-update", "--disable-extensions",
  "--disable-sync", "--disable-default-apps", "--disable-breakpad", "--disable-quic",
  "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
  "--remote-debugging-port=0", "--user-data-dir=" + profile, "about:blank"
], {stdio: "ignore", windowsHide: true});
const exit = new Promise(resolve => browser.on("exit", resolve));

async function until(test) {
  for (let n = 0; n < 180; n++) {
    if (await test()) return;
    await wait(80);
  }
  throw new Error("Timed out waiting for browser state");
}

let ws;
let serial = 0;
const pending = new Map();
const errors = [];
function cdp(method, params = {}) {
  return new Promise((resolve, reject) => {
    const id = ++serial;
    pending.set(id, {resolve, reject});
    ws.send(JSON.stringify({id, method, params}));
  });
}
async function evaluate(expression) {
  const reply = await cdp("Runtime.evaluate", {expression, returnByValue: true, awaitPromise: true});
  if (reply.exceptionDetails) throw new Error("Unexpected exception in browser check");
  return reply.result.value;
}
async function check(expression) {
  assert.equal(await evaluate(expression), true, expression);
}
async function view(width, height) {
  await cdp("Emulation.setDeviceMetricsOverride", {
    width, height, deviceScaleFactor: 1, mobile: width < 600
  });
  await wait(140);
  await check("document.documentElement.scrollWidth <= window.innerWidth");
  await check("document.querySelector('textarea').clientWidth >= 230");
  if (width <= 620) {
    await check("document.querySelector('.art').getBoundingClientRect().bottom <= document.querySelector('.lead').getBoundingClientRect().top + 1");
  }
}
async function capture(name) {
  if (!process.env.FRONTEND_PREVIEWS) return;
  const {data} = await cdp("Page.captureScreenshot", {format: "png", captureBeyondViewport: false});
  await writeFile(join(process.env.FRONTEND_PREVIEWS, name + ".png"), Buffer.from(data, "base64"));
}

try {
  let port;
  await until(async () => {
    try {
      port = parseInt(await readFile(join(profile, "DevToolsActivePort"), "utf8"), 10);
      return Number.isInteger(port);
    } catch { return false; }
  });
  const targets = await (await fetch("http://127.0.0.1:" + port + "/json/list")).json();
  ws = new WebSocket(targets.find(t => t.type === "page").webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
  ws.onmessage = event => {
    const {id, method, params, result, error} = JSON.parse(event.data);
    if (method === "Runtime.exceptionThrown" || method === "Runtime.consoleAPICalled") errors.push(method);
    if (!pending.has(id)) return;
    const task = pending.get(id);
    pending.delete(id);
    if (error) task.reject(new Error(error.message));
    else task.resolve(result);
  };
  await cdp("Runtime.enable");
  await cdp("Page.enable");
  await cdp("Page.navigate", {url: origin + "/"});
  await until(() => evaluate("document.readyState === 'complete' && document.querySelector('#analyzer')?.noValidate"));
  await evaluate(`
    window.el = id => document.getElementById(id);
    window.typeReview = value => {
      el('review').value = value;
      el('review').dispatchEvent(new Event('input', {bubbles: true}));
    };
    window.send = () => el('analyzer').requestSubmit();
    window.visible = id => !el(id).hidden && el(id).getClientRects().length > 0;
    window.idle = () => !el('analyze').disabled;
    document.fonts.ready.then(() => true)
  `);
  await check("visible('waiting') && !visible('prediction') && !visible('failure')");
  await check("Array.from(document.images).every(img => img.complete && img.naturalWidth > 0)");
  await check("performance.getEntriesByType('resource').every(item => item.name.startsWith(location.origin + '/'))");
  for (const [w, h] of [[1440, 960], [1280, 800], [1024, 768], [820, 1000], [768, 1024],
                         [600, 900], [390, 844], [320, 740]]) {
    await view(w, h);
    await capture("home-" + w);
  }
  await view(1280, 850);
  await evaluate("typeReview('wonderful lively story'); send()");
  await until(() => evaluate("idle()"));
  await check("visible('prediction') && el('sentiment').textContent === 'Positive'");
  await capture("positive");
  await check("el('label').textContent === 'Class 1' && el('meter').value > 0");
  await evaluate("el('again').click()");
  await check("el('review').value === '' && document.activeElement === el('review') && visible('waiting')");
  await evaluate("el('example').click()");
  await check("el('review').value.length > 0 && !visible('prediction')");
  await evaluate("el('clear').click()");
  await check("el('review').value === '' && el('clear').disabled");
  await evaluate("el('about').click()");
  await check("el('details').open && document.activeElement.closest('dialog') === el('details')");
  await cdp("Input.dispatchKeyEvent", {type: "keyDown", key: "Escape", windowsVirtualKeyCode: 27});
  await until(() => evaluate("!el('details').open"));

  // Hold a real synthetic API request to exercise loading and duplicate prevention.
  await evaluate(`
    window.calls = 0;
    window.original = window.fetch;
    window.fetch = async (...args) => {
      calls++;
      await new Promise(resolve => { window.releaseRequest = resolve; });
      const response = await original(...args);
      window.expected = await response.clone().json();
      return response;
    };
    typeReview("dull boring plot");
    el("review").focus()
  `);
  await cdp("Input.dispatchKeyEvent", {type: "keyDown", key: "Enter", modifiers: 2, windowsVirtualKeyCode: 13});
  await until(() => evaluate("visible('loading')"));
  await evaluate("send()");
  await check("!idle() && el('clear').disabled && el('review').readOnly && calls === 1");
  await check("el('review').value === 'dull boring plot' && !visible('prediction')");
  await cdp("Emulation.setEmulatedMedia", {features: [{name: "prefers-reduced-motion", value: "reduce"}]});
  await check("getComputedStyle(document.querySelector('.spinner')).animationName === 'none'");
  await capture("loading");
  await evaluate("releaseRequest()");
  await until(() => evaluate("idle()"));
  await check("visible('prediction') && el('sentiment').textContent === 'Negative' && el('label').textContent === 'Class 0'");
  await check("el('meter').value === expected.confidence");
  await check("el('confidence').textContent === (expected.confidence*100).toFixed(2)+'%'");
  await check("el('positive').textContent === (expected.positive_probability*100).toFixed(2)+'%'");
  await capture("negative");
  await view(390, 844);
  await evaluate("document.querySelector('.results').scrollIntoView({block:'center'})");
  await wait(100);
  await capture("mobile-negative");
  await view(1280, 850);

  // Input length is measured in code points. Surrogate pairs count once.
  await evaluate("typeReview('A' + String.fromCodePoint(127916) + 'e' + String.fromCodePoint(769))");
  await check("el('count').textContent.startsWith('4 /') && !visible('prediction')");
  await evaluate("typeReview(String.fromCodePoint(127916).repeat(10000))");
  await check("el('count').textContent.startsWith('10,000 /') && !el('feedback').textContent");
  await evaluate("typeReview(el('review').value + 'x'); send()");
  await check("el('feedback').textContent.includes('10,000') && el('review').getAttribute('aria-invalid') === 'true'");
  await evaluate("typeReview(''); send()");
  await check("el('feedback').textContent.length > 0");
  await evaluate("typeReview('     '); send()");
  await check("calls === 1 && el('feedback').textContent.length > 0 && idle()");
  await evaluate("window.fetch = original; typeReview('<img id=badtag src=x onerror=alert(1)>wonderful lively story'); send()");
  await until(() => evaluate("idle()"));
  await check("visible('prediction') && !document.querySelector('#badtag') && !document.body.innerText.includes('onerror')");
  await check("localStorage.length === 0 && sessionStorage.length === 0");

  // API failures are simulated in the browser only. No review leaves loopback.
  for (const status of [400, 413, 415, 500, 503, 200, 0]) {
    await evaluate(`
      window.fetch = async () => {
        if (!${status}) throw new TypeError("internal-canary");
        return new Response('{"detail":"internal-canary"}', {status: ${status}});
      };
      typeReview("private review");
      send();
    `);
    await until(() => evaluate("idle()"));
    await check("!visible('prediction') && !visible('loading') && el('review').value === 'private review'");
    await check("!document.body.textContent.includes('internal-canary')");
    if ([400, 413].includes(status)) {
      await check("el('feedback').textContent.length > 0 && document.activeElement === el('review')");
    } else {
      await check("visible('failure') && el('failure-title').textContent.length > 0");
    }
    if (status === 503) {
      await check("el('failure-title').textContent.includes('unavailable')");
      await evaluate("scrollTo(0, 0)");
      await capture("unavailable");
    }
  }
  await evaluate("window.fetch = original; el('clear').click()");
  await check("visible('waiting') && !visible('failure') && el('review').value === ''");
  await cdp("Input.dispatchKeyEvent", {type: "keyDown", key: "Tab", windowsVirtualKeyCode: 9});
  await check("document.activeElement === el('example') && getComputedStyle(el('example')).outlineStyle !== 'none'");
  assert.deepEqual(errors, []);
  console.log("Browser checks passed");
} finally {
  if (ws?.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({id: ++serial, method: "Browser.close"}));
    ws.close();
  }
  await Promise.race([exit, wait(5000, undefined, {ref: false})]);
  if (browser.exitCode === null) browser.kill();
}
