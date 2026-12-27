// Shared building blocks: DOM helpers, API calls, springs, keyed lists, toasts, safe Markdown.

export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
export const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

/** Create an element. Text children are always inserted as text, never parsed as HTML. */
export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value == null || value === false) continue;
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key === "class") el.className = value;
    else if (key === "data") Object.assign(el.dataset, value);
    else el.setAttribute(key, value === true ? "" : value);
  }
  el.append(...children.flat().filter((c) => c != null && c !== false));
  return el;
}

export function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#i-${name}`);
  svg.append(use);
  return svg;
}

export async function api(path, { method = "GET", body, form, keepalive } = {}) {
  const options = { method, keepalive };
  if (form) options.body = form;
  else if (body !== undefined) {
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Can’t reach the app. Check that it is still running.");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status}).`);
  return data;
}

/** Interruptible spring: retargeting keeps the current position and velocity. */
export class Spring {
  constructor(value, onUpdate, { response = 0.35, damping = 1 } = {}) {
    Object.assign(this, { value, target: value, velocity: 0, onUpdate, response, damping, frame: 0 });
  }
  set(value) {
    cancelAnimationFrame(this.frame);
    this.frame = 0;
    Object.assign(this, { value, target: value, velocity: 0 });
    this.onUpdate(value);
  }
  to(target, { velocity, response, damping, onRest } = {}) {
    this.target = target;
    this.onRest = onRest;
    if (velocity !== undefined) this.velocity = velocity;
    if (response) this.response = response;
    if (damping) this.damping = damping;
    if (reducedMotion.matches) {
      this.set(target);
      onRest?.();
      return;
    }
    if (!this.frame) {
      this.last = performance.now();
      this.frame = requestAnimationFrame((t) => this.#tick(t));
    }
  }
  #tick(now) {
    let left = Math.min((now - this.last) / 1000, 0.05);
    this.last = now;
    const k = (2 * Math.PI / this.response) ** 2;
    const c = (4 * Math.PI * this.damping) / this.response;
    while (left > 0) {
      const dt = Math.min(left, 0.004);
      this.velocity += (-k * (this.value - this.target) - c * this.velocity) * dt;
      this.value += this.velocity * dt;
      left -= dt;
    }
    if (Math.abs(this.value - this.target) < 0.3 && Math.abs(this.velocity) < 4) {
      this.frame = 0;
      this.value = this.target;
      this.velocity = 0;
      this.onUpdate(this.value);
      this.onRest?.();
      return;
    }
    this.onUpdate(this.value);
    this.frame = requestAnimationFrame((t) => this.#tick(t));
  }
}

/** Update a list by key: unchanged rows keep their element, focus and animations. */
export function syncList(list, items, keyOf, render) {
  const existing = new Map([...list.children].filter((el) => !el.dataset.leaving).map((el) => [el.dataset.key, el]));
  const first = !list.dataset.ready;
  let previous = null;
  for (const item of items) {
    const key = String(keyOf(item));
    const signature = JSON.stringify(item);
    let el = existing.get(key);
    if (!el || el.dataset.signature !== signature) {
      const next = render(item);
      next.dataset.key = key;
      next.dataset.signature = signature;
      if (el) el.replaceWith(next);
      else if (!first) next.classList.add("enter");
      el = next;
    }
    existing.delete(key);
    const wanted = previous ? previous.nextSibling : list.firstChild;
    if (el !== wanted) list.insertBefore(el, wanted);
    previous = el;
  }
  for (const el of existing.values()) leave(el);
  list.dataset.ready = "1";
}

export function leave(el) {
  if (el.dataset.leaving) return;
  if (reducedMotion.matches || !el.isConnected || !el.offsetHeight) {
    el.remove();
    return;
  }
  el.dataset.leaving = "1";
  el.inert = true;
  const animation = el.animate(
    [
      { height: `${el.offsetHeight}px`, opacity: 1, overflow: "clip" },
      { height: "0px", opacity: 0, paddingBlock: 0, marginBlock: 0, borderWidth: 0, overflow: "clip" },
    ],
    { duration: 240, easing: "cubic-bezier(.3,0,.1,1)" },
  );
  animation.onfinish = animation.oncancel = () => el.remove();
}

export function toast(message, { kind = "info", action, onAction, onClose, duration = 5000 } = {}) {
  const host = $("#toasts");
  let settled = false;
  let timer;
  const close = (acted) => {
    if (settled) return;
    settled = true;
    clearTimeout(timer);
    leave(el);
    if (!acted) onClose?.();
  };
  const el = h("div", { class: "toast", data: { kind } },
    h("span", {}, message),
    action && h("button", { type: "button", class: "toast-action", onclick: () => { close(true); onAction(); } }, action),
    h("button", { type: "button", class: "icon-btn", "aria-label": "Dismiss", onclick: () => close(false) }, icon("close")),
  );
  const start = () => { timer = setTimeout(() => close(false), duration); };
  el.addEventListener("pointerenter", () => clearTimeout(timer));
  el.addEventListener("pointerleave", start);
  host.append(el);
  while (host.children.length > 4) host.firstChild.remove();
  start();
  return () => close(false);
}

export const fail = (error) => toast(error.message || String(error), { kind: "error", duration: 8000 });

const pendingDeletes = new Set();

/** Delete with an Undo window; the server call happens only when that window closes. */
export function deleteWithUndo(el, label, url, onUndo) {
  const next = el.nextSibling;
  const parent = el.parentNode;
  el.remove();
  let open = true;
  const commit = () => {
    if (!open) return;
    open = false;
    pendingDeletes.delete(commit);
    api(url, { method: "DELETE", keepalive: true }).catch(fail).finally(() => hiddenUrls.delete(url));
  };
  hiddenUrls.add(url);
  pendingDeletes.add(commit);
  toast(label, {
    action: "Undo",
    onAction: () => {
      open = false;
      hiddenUrls.delete(url);
      pendingDeletes.delete(commit);
      parent.insertBefore(el, next?.parentNode === parent ? next : null);
      onUndo?.();
    },
    onClose: commit,
  });
}
export const hiddenUrls = new Set();
addEventListener("pagehide", () => pendingDeletes.forEach((commit) => commit()));

const relative = new Intl.RelativeTimeFormat(undefined, { numeric: "auto" });
const clock = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" });
const day = new Intl.DateTimeFormat(undefined, { weekday: "short", day: "numeric", month: "short" });

export const timeOf = (iso) => clock.format(new Date(iso));

/** Friendly local time: "Today, 7:00 PM", "Tomorrow, 9:00 AM", "Fri 5 Mar, 5:00 PM". */
export function when(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  const midnight = (d) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const days = Math.round((midnight(date) - midnight(new Date())) / 86400000);
  let name = day.format(date);
  if (Math.abs(days) <= 1) {
    name = relative.format(days, "day");
    name = name[0].toUpperCase() + name.slice(1);
  }
  return `${name}, ${clock.format(date)}`;
}

export function ago(iso) {
  const seconds = (new Date(iso) - Date.now()) / 1000;
  if (Math.abs(seconds) < 45) return "Just now";
  if (Math.abs(seconds) < 3600) return relative.format(Math.round(seconds / 60), "minute");
  if (Math.abs(seconds) < 86400) return relative.format(Math.round(seconds / 3600), "hour");
  return relative.format(Math.round(seconds / 86400), "day");
}

export function debounce(fn, ms) {
  let timer;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
}

// --- Markdown: builds DOM nodes directly, so model output can never inject HTML ---

const INLINE = /(`+)([\s\S]+?)\1|\*\*([\s\S]+?)\*\*|(?<![\w*])\*([^*\s](?:[^*]*[^*\s])?)\*(?!\w)|(?<!\w)_([^_\s](?:[^_]*[^_\s])?)_(?!\w)|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>()]+[^\s<>().,;:!?'"])/g;

function inline(text) {
  const out = [];
  let last = 0;
  for (const m of text.matchAll(INLINE)) {
    out.push(text.slice(last, m.index));
    last = m.index + m[0].length;
    if (m[2]) out.push(h("code", {}, m[2]));
    else if (m[3]) out.push(h("strong", {}, inline(m[3])));
    else if (m[4] || m[5]) out.push(h("em", {}, inline(m[4] || m[5])));
    else out.push(h("a", { href: m[7] || m[8], target: "_blank", rel: "noopener noreferrer" }, m[6] || m[8]));
  }
  out.push(text.slice(last));
  return out.filter((part) => part !== "");
}

const copyButton = (getText) =>
  h("button", {
    type: "button", class: "icon-btn copy", "aria-label": "Copy", title: "Copy",
    onclick: async (event) => {
      const button = event.currentTarget;
      try {
        await navigator.clipboard.writeText(getText());
        button.replaceChildren(icon("check"));
        setTimeout(() => button.replaceChildren(icon("copy")), 1400);
      } catch {
        toast("Your browser blocked copying. Select the text instead.", { kind: "error" });
      }
    },
  }, icon("copy"));
export { copyButton };

const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const cells = (line) => line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());

function buildList(lines, start) {
  const base = lines[start].match(ITEM);
  const indent = base[1].length;
  const ordered = /\d/.test(base[2]);
  const list = h(ordered ? "ol" : "ul", ordered && parseInt(base[2], 10) !== 1 ? { start: parseInt(base[2], 10) } : {});
  let i = start;
  while (i < lines.length) {
    const m = lines[i].match(ITEM);
    if (m && m[1].length > indent + 1 && list.lastChild) {
      const [nested, next] = buildList(lines, i);
      list.lastChild.append(nested);
      i = next;
    } else if (m && m[1].length >= indent && /\d/.test(m[2]) === ordered) {
      list.append(h("li", {}, inline(m[3])));
      i += 1;
    } else if (!m && lines[i].trim() && /^\s{2,}/.test(lines[i]) && list.lastChild) {
      list.lastChild.append(" ", ...inline(lines[i].trim()));
      i += 1;
    } else if (!lines[i].trim() && lines[i + 1]?.match(ITEM)?.[1].length >= indent) {
      i += 1;
    } else break;
  }
  return [list, i];
}

export function markdown(source) {
  const lines = source.replace(/\r\n?/g, "\n").split("\n");
  const out = document.createDocumentFragment();
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const fence = line.match(/^\s*(```+|~~~+)\s*([\w+#.-]*)/);
    if (fence) {
      const code = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith(fence[1])) code.push(lines[i++]);
      i += 1;
      const text = code.join("\n");
      out.append(h("figure", { class: "code" }, h("figcaption", {}, h("span", {}, fence[2] || "Code"), copyButton(() => text)), h("pre", { tabindex: "0" }, h("code", {}, text))));
    } else if (!line.trim()) {
      i += 1;
    } else if (/^#{1,6}\s/.test(line)) {
      out.append(h("h4", {}, inline(line.replace(/^#+\s+/, "").replace(/\s#+$/, ""))));
      i += 1;
    } else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
      out.append(h("hr"));
      i += 1;
    } else if (/^\s*>/.test(line)) {
      const quoted = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) quoted.push(lines[i++].replace(/^\s*>\s?/, ""));
      out.append(h("blockquote", {}, markdown(quoted.join("\n"))));
    } else if (line.includes("|") && /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/.test(lines[i + 1] || "") && lines[i + 1].includes("-")) {
      const head = cells(line);
      const rows = [];
      i += 2;
      while (i < lines.length && lines[i].includes("|")) rows.push(cells(lines[i++]));
      out.append(h("div", { class: "table", tabindex: "0" }, h("table", {},
        h("thead", {}, h("tr", {}, head.map((c) => h("th", {}, inline(c))))),
        h("tbody", {}, rows.map((r) => h("tr", {}, head.map((_, n) => h("td", {}, inline(r[n] || "")))))))));
    } else if (ITEM.test(line)) {
      const [list, next] = buildList(lines, i);
      out.append(list);
      i = next;
    } else {
      const block = [];
      while (i < lines.length && lines[i].trim() && !/^\s*(```|~~~|>|#{1,6}\s)/.test(lines[i]) && !(block.length && ITEM.test(lines[i]))) block.push(lines[i++]);
      const p = h("p");
      block.forEach((text, n) => p.append(...(n ? [h("br")] : []), ...inline(text)));
      out.append(p);
    }
  }
  return out;
}
