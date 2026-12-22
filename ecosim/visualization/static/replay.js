/* ecosim Replay: the whole crowd runs the store page together, one generation per page version.
 *
 * Reads the same data as the rest of the viewer (window.ECOSIM, filled from sessions.jsonl and pages.json).
 * Optional contract fields, all falling back to the synthesized storefront:
 *   pages[v].screenshot   an image shown at width x height instead of the synthesized storefront
 *   pages[v].width        page width in px (default 1280)
 *   element.box           {x,y,w,h} or [x,y,w,h] in page px; otherwise measured from the synthesized storefront
 *   section x / width     default 0 / page width
 * Unknown element roles render as text. Where a person "is" at a step: the element they acted on, otherwise a
 * reading point inside the section in view. Shoppers never learn between generations; only the page changes.
 *
 * Motion: time advances by real elapsed seconds (frame-rate independent). Paths are C1 splines, so a shopper
 * never stops dead between steps. The camera is a critically damped spring. Finished trails are painted once
 * onto an offscreen canvas, so per-frame work is the live trails, the heads and the end marks.
 */
(() => {
  const X = window.ECOSIM;
  if (!X) return;
  const { S, esc, tagOf, jit, vOf, reduced } = X;
  const secLabel = X.secLabel ?? ((n) => n);
  const $ = (id) => document.getElementById(id);

  const DEFAULT_W = 1280;
  const RATE = 1.1;   // steps per second at 1x
  const HOLD = 2.4;   // seconds the result card shows before the next generation starts
  const SEG_N = 12;   // line samples per path segment
  const FADE_MS = 560;

  // Canvas colors sit on the storefront, which is always light, so they are fixed.
  const STAGE_C = { explore: "#3a9be0", evaluate: "#2f6fd0", compare: "#5a4cd6", decide: "#8a3cc8", confirm: "#bf379d" };
  const C = { alive: "rgba(47,111,208,0.34)", dead: "#de4437", deadTrail: "rgba(110,100,95,0.16)",
    win: "#1e9a53", winTrail: "rgba(30,154,83,0.55)", cap: "#8a96a3", capTrail: "rgba(138,150,163,0.3)",
    fold: "rgba(60,50,45,0.45)", label: "#5b4b42", edit: "#d0701a" };
  const MONO = '"JetBrains Mono", ui-monospace, monospace';

  const R = { g: 0, L: null, stale: true, tau: -1, endTau: 0, playing: false, speed: 1, mode: "follow", phase: "run", hold: 0,
    cam: { y: 0, vy: 0, k: 1, vk: 0, ty: 0, tk: 1, snap: true }, W: 0, Hs: 0, ox: 0, oy: 0, k: 1, last: 0, raf: 0,
    revealed: new Set(), ptr: null, tipKey: "", hud: {}, xform: "", fontsHooked: false, scrubbing: false };

  // ---------- Storefront (synthesized from pages.json) ----------
  const BAG = `<svg viewBox="0 0 300 360" aria-hidden="true"><ellipse cx="150" cy="342" rx="112" ry="12" fill="#000" opacity=".08"/>
    <path d="M60 72 L240 72 L256 330 Q150 346 44 330 Z" fill="#3a2418"/><path d="M60 72 L82 30 L218 30 L240 72 Z" fill="#4c3122"/>
    <path d="M82 30 L218 30" stroke="#22150f" stroke-width="7"/><circle cx="150" cy="104" r="9" fill="#b5562b"/>
    <rect x="86" y="132" width="128" height="140" rx="8" fill="#f3e9df"/>
    <text x="150" y="184" text-anchor="middle" font-family="Fraunces, Georgia, serif" font-size="24" font-weight="700" fill="#2a1a12">House</text>
    <text x="150" y="210" text-anchor="middle" font-family="Fraunces, Georgia, serif" font-size="24" font-weight="700" fill="#2a1a12">Blend</text>
    <text x="150" y="242" text-anchor="middle" font-family="Instrument Sans, sans-serif" font-size="11" letter-spacing="2" fill="#b5562b">MEDIUM ROAST</text></svg>`;
  const NAV = `<header class="st-nav"><span class="st-logo">Mock Roasters</span><nav><span>Shop</span><span>Subscriptions</span><span>Our farms</span></nav><span class="st-cart">Cart <b class="cartn">0</b></span></header>`;

  function elHTML(e) {
    const a = `data-id="${esc(e.id)}"`;
    const t = esc(e.text);
    switch (e.role) {
      case "heading": return `<h2 class="se-h" ${a}>${t}</h2>`;
      case "button": return `<span class="se-btn" ${a}>${t}</span>`;
      case "select": {
        const [l, v] = String(e.text ?? "").split(/:\s*/);
        return `<span class="se-sel" ${a}><small>${esc(l)}</small><b>${esc(v ?? "")}</b><i>&#9662;</i></span>`;
      }
      case "link": return `<span class="se-a" ${a}>${t} &rarr;</span>`;
      case "rating": return `<span class="se-r" ${a}><span class="stars">&#9733;&#9733;&#9733;&#9733;&#9733;</span> ${esc(String(e.text ?? "").replace("★", "").replace(/\s+/g, " "))}</span>`;
      default: return `<p class="se-t" ${a}>${t}</p>`; // unknown roles render as text
    }
  }

  function sectionHTML(s) {
    const els = s.elements ?? [];
    const head = els.filter((e) => e.role === "heading").map(elHTML).join("");
    const rest = els.filter((e) => e.role !== "heading");
    const all = rest.map(elHTML).join("");
    let body;
    switch (s.name) {
      case "hero": body = `<div class="sx-split"><div>${head}${all}</div><div class="art">${BAG}</div></div>`; break;
      case "features": body = `${head}<div class="sx-cards">${rest.filter((e) => e.role === "text").map((e) => `<div class="card-f"><span class="fi"></span>${elHTML(e)}</div>`).join("")}</div>${rest.filter((e) => e.role !== "text").map(elHTML).join("")}`; break;
      case "plans": body = `${head}<div class="sx-product"><div class="art sm">${BAG}</div><div>${all}</div></div>`; break;
      case "pricing": body = `<div class="sx-price">${head}${all}</div>`; break;
      case "reviews": body = `${head}<div class="sx-rev">${all}</div>`; break;
      case "faq": body = `${head}<div class="sx-faq">${all}</div>`; break;
      default: body = (head || (s.label ? `<h2 class="se-h">${esc(s.label)}</h2>` : "")) + all;
    }
    return `<section class="sx sx-${esc(s.name)}" data-sec="${esc(s.name)}" style="height:${+s.height || 300}px">${s.name === "hero" ? NAV : ""}<span class="sec-tag">${esc(s.label ?? s.name)}</span><div class="sx-in">${body}</div></section>`;
  }

  function sectionsFor(v) {
    const pg = S.pages?.pages?.[v];
    if (pg?.sections?.length) return pg.sections;
    // No layout file: sections in the order people first reach them, equal heights.
    const first = new Map();
    for (const r of S.sessions) if (vOf(r) === v) r.steps.forEach((s, i) => { if (!first.has(s.section) || first.get(s.section) > i) first.set(s.section, i); });
    return [...first.entries()].sort((a, b) => a[1] - b[1]).map(([name], i) => ({ name, y: i * 300, height: 300, elements: [] }));
  }

  // Placed mode: when the layout carries real element boxes (adapted 1.3 pages), draw every section and element
  // at its true position, so the wireframe matches where the shoppers' dots go.
  function placedHTML(secs, PW) {
    const out = [];
    for (const s of secs) out.push(`<div class="sx-p" data-sec="${esc(s.name)}" style="left:${+s.x || 0}px;top:${+s.y || 0}px;width:${+s.width || PW}px;height:${+s.height || 0}px"><span class="sec-tag">${esc(s.label ?? s.name)}</span></div>`);
    for (const s of secs) for (const e of s.elements ?? []) {
      const b = normBox(e.box); if (!b) continue;
      out.push(`<div class="el-p" style="left:${b.x}px;top:${b.y}px;width:${b.w}px;height:${b.h}px">${elHTML(e)}</div>`);
    }
    return out.join("");
  }

  function normBox(b) {
    if (!b) return null;
    const o = Array.isArray(b) ? { x: b[0], y: b[1], w: b[2], h: b[3] } : { x: b.x, y: b.y, w: b.w ?? b.width, h: b.h ?? b.height };
    return [o.x, o.y, o.w, o.h].every(Number.isFinite) ? o : null;
  }

  // Section boxes come from pages.json. Element boxes come from element.box, else from the synthesized DOM.
  function computeGeo(L) {
    const geo = { el: {}, sec: {}, order: [] };
    for (const s of L.secs) { geo.sec[s.name] = { x: s.x ?? 0, y: s.y ?? 0, w: s.width ?? L.PW, h: s.height ?? 300 }; geo.order.push(s.name); }
    if (!L.shot && L.store) {
      const base = L.store.getBoundingClientRect();
      const f = base.width ? L.PW / base.width : 1;
      for (const el of L.store.querySelectorAll("[data-id]")) {
        const r = el.getBoundingClientRect();
        geo.el[el.dataset.id] = { x: (r.left - base.left) * f, y: (r.top - base.top) * f, w: r.width * f, h: r.height * f };
      }
    }
    L.changed = [];
    for (const s of L.secs) for (const e of s.elements ?? []) {
      const b = normBox(e.box); if (b && e.id) geo.el[e.id] = b;
      if (e.changed && e.id && geo.el[e.id]) L.changed.push(geo.el[e.id]);
    }
    L.geo = geo;
  }

  // ---------- Agents and paths ----------
  function pointFor(r, i, L, lane) {
    const s = r.steps[i]; const pid = r.persona.persona_id; const { geo, PW } = L;
    const wob = (k) => jit(`${pid}/${k}/${i}`) - 0.5;
    const id = s.action?.target?.id ?? s.action?.id; const b = id && geo.el[id];
    if (b) return [b.x + b.w / 2 + wob("bx") * Math.min(b.w * 0.7, 70), b.y + b.h / 2 + wob("by") * Math.min(b.h * 0.5, 10)];
    const c = geo.sec[s.section];
    if (!c) return [PW / 2, 40];
    return [c.x + c.w * (0.08 + 0.84 * (0.7 * lane + 0.3 * (wob("sx") + 0.5))), c.y + c.h * (0.25 + 0.5 * (wob("sy") + 0.5))];
  }

  // Monotone cubic (PCHIP) per axis: velocity is continuous at every step, nothing overshoots, and the path
  // only comes to rest at its two ends (or on one axis where it turns around).
  const tangent = (d0, d1) => (d0 * d1 <= 0 ? 0 : (2 * d0 * d1) / (d0 + d1));
  function layoutAgent(a, L) {
    const lane = a.lane;
    const P = [[L.PW * (0.12 + 0.76 * lane), 20], ...a.r.steps.map((_, i) => pointFor(a.r, i, L, lane))];
    const last = P.length - 1;
    const m = P.map((_, k) => (k === 0 || k === last ? [0, 0]
      : [tangent(P[k][0] - P[k - 1][0], P[k + 1][0] - P[k][0]), tangent(P[k][1] - P[k - 1][1], P[k + 1][1] - P[k][1])]));
    a.P = P; a.m = m; a.last = last; a.tEnd = last + 0.4;
    const poly = new Float32Array(2 * (last * SEG_N + 1));
    const out = [0, 0];
    for (let k = 0; k < last; k++) for (let j = 0; j < SEG_N; j++) { herm(a, k, j / SEG_N, out); const o = 2 * (k * SEG_N + j); poly[o] = out[0]; poly[o + 1] = out[1]; }
    poly[2 * last * SEG_N] = P[last][0]; poly[2 * last * SEG_N + 1] = P[last][1];
    a.poly = poly; a.cached = false;
  }
  function herm(a, k, u, out) {
    const p0 = a.P[k], p1 = a.P[k + 1], m0 = a.m[k], m1 = a.m[k + 1];
    const u2 = u * u, u3 = u2 * u, h00 = 2 * u3 - 3 * u2 + 1, h10 = u3 - 2 * u2 + u, h01 = -2 * u3 + 3 * u2, h11 = u3 - u2;
    out[0] = h00 * p0[0] + h10 * m0[0] + h01 * p1[0] + h11 * m1[0];
    out[1] = h00 * p0[1] + h10 * m0[1] + h01 * p1[1] + h11 * m1[1];
  }
  function posAt(a, idx) {
    if (idx >= a.last) { a.p[0] = a.P[a.last][0]; a.p[1] = a.P[a.last][1]; return; }
    if (idx <= 0) { a.p[0] = a.P[0][0]; a.p[1] = a.P[0][1]; return; }
    const k = Math.floor(idx); herm(a, k, idx - k, a.p);
  }
  function trail(ctx, a, idx) {
    const full = idx >= a.last; const e = full ? a.last * SEG_N : Math.floor(Math.max(0, idx) * SEG_N); const pl = a.poly;
    ctx.moveTo(pl[0], pl[1]);
    for (let j = 1; j <= e; j++) ctx.lineTo(pl[2 * j], pl[2 * j + 1]);
    if (!full) ctx.lineTo(a.p[0], a.p[1]);
  }

  function results(v) {
    const rs = S.sessions.filter((r) => vOf(r) === v);
    const out = { n: rs.length, cart: 0, left: 0, cap: 0, leaveAt: new Map() };
    for (const r of rs) {
      const t = r.outcome.type;
      if (t === "add_to_cart" || t === "checkout") out.cart++;
      else if (t === "leave") { out.left++; out.leaveAt.set(r.outcome.section, (out.leaveAt.get(r.outcome.section) ?? 0) + 1); }
      else out.cap++;
    }
    out.top = [...out.leaveAt.entries()].sort((a, b) => b[1] - a[1])[0];
    return out;
  }

  // ---------- Layers: one per generation, so generations can cross-fade ----------
  function makeLayer(gi) {
    const v = S.versions[gi]; const pg = S.pages?.pages?.[v] ?? null;
    const PW = +pg?.width || DEFAULT_W;
    const secs = sectionsFor(v);
    const H = +pg?.height || Math.max(1, ...secs.map((s) => (s.y ?? 0) + (s.height ?? 300)));
    const el = document.createElement("div"); el.className = "rp-layer";
    const world = document.createElement("div"); world.className = "rp-world"; world.style.width = PW + "px"; world.style.height = H + "px";
    const L = { v, gi, pg, PW, H, secs, el, world, shot: !!pg?.screenshot, fold: S.pages?.viewport?.height ?? null, cw: 0, ch: 0, cartN: -1 };
    if (L.shot) {
      const img = document.createElement("img"); img.className = "shot"; img.alt = ""; img.width = PW; img.height = H; img.src = pg.screenshot;
      world.append(img);
    } else {
      const store = document.createElement("div"); store.className = "store"; store.style.width = PW + "px";
      const placed = secs.some((s) => (s.elements ?? []).some((e) => normBox(e.box)));
      if (placed) { store.classList.add("placed"); store.style.height = H + "px"; store.innerHTML = placedHTML(secs, PW); }
      else store.innerHTML = secs.map(sectionHTML).join("");
      world.append(store); L.store = store; L.cartEl = store.querySelector(".cartn");
    }
    const cv = document.createElement("canvas"); cv.className = "rp-canvas";
    el.append(world, cv); L.cv = cv; L.ctx = cv.getContext("2d");
    $("rp-stage").insertBefore(el, $("rp-tip"));
    computeGeo(L);
    L.agents = S.sessions.filter((r) => vOf(r) === v).map((r) => {
      const pid = r.persona.persona_id;
      const a = { r, pid, o: r.outcome, n: r.steps.length - 1, lane: jit(pid + "/lane"), p: [0, 0], st: "alive" };
      layoutAgent(a, L); return a;
    });
    // Offscreen cache for finished and eliminated trails, in page coordinates.
    L.q = Math.min(1.5, Math.sqrt(5e6 / (PW * H)));
    L.cache = document.createElement("canvas"); L.cache.width = Math.ceil(PW * L.q); L.cache.height = Math.ceil(H * L.q);
    L.cctx = L.cache.getContext("2d"); L.cctx.lineCap = "round"; L.cctx.lineJoin = "round";
    return L;
  }

  function resetCache(L) {
    L.cctx.setTransform(1, 0, 0, 1, 0, 0); L.cctx.clearRect(0, 0, L.cache.width, L.cache.height);
    L.cctx.setTransform(L.q, 0, 0, L.q, 0, 0);
    for (const a of L.agents) a.cached = false;
  }
  function cacheTrail(L, a) {
    const c = L.cctx;
    c.strokeStyle = a.st === "left" ? C.deadTrail : a.st === "cap" ? C.capTrail : C.winTrail;
    c.lineWidth = a.st === "cart" ? 2 : 1.2;
    c.beginPath(); trail(c, a, a.last); c.stroke(); a.cached = true;
  }

  function build(gi, fade) {
    if (S.versions[gi] == null) return;
    const old = R.L;
    const L = makeLayer(gi);
    R.L = L; R.g = gi; R.tau = -1; R.phase = "run"; R.hold = 0; R.stale = false; R.xform = ""; R.tipKey = "";
    R.endTau = Math.max(0, ...L.agents.map((a) => a.n)) + 1.4;
    R.cam.snap = true;
    showCard(false);
    const smooth = fade && old && !reduced();
    if (old) {
      if (smooth) { old.el.classList.add("fade"); old.el.classList.remove("on"); setTimeout(() => old.el.remove(), FADE_MS); } else old.el.remove();
    }
    if (smooth) { L.el.classList.add("fade"); void L.el.offsetWidth; }
    L.el.classList.add("on");
    const sc = $("rp-scrub"); sc.max = R.endTau.toFixed(2); sc.value = 0;
    $("hud-v").textContent = L.v; $("hud-edit").textContent = L.pg?.edit ? `edit ${L.pg.edit}` : "baseline";
    R.hud = {};
    renderGens(); syncPlay();
    tip().classList.remove("on");
    if (!R.fontsHooked && document.fonts?.ready) {
      R.fontsHooked = true; // web fonts change text sizes, so measure again once they have loaded
      document.fonts.ready.then(() => {
        const cur = R.L; if (!cur || $("replay").hidden) return;
        computeGeo(cur); for (const a of cur.agents) layoutAgent(a, cur); resetCache(cur); kick();
      });
    }
    resetCache(L);
    kick();
  }

  // ---------- Drawing ----------
  const ys = [];
  function frame(dt) {
    const L = R.L; const stage = $("rp-stage");
    if (!L || !stage) return;
    const W = R.W, Hs = R.Hs; if (!W || !Hs) return;
    const { PW, H } = L; const idx = R.tau + 1;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const cw = Math.round(W * dpr), ch = Math.round(Hs * dpr);
    if (L.cw !== cw || L.ch !== ch) { L.cv.width = cw; L.cv.height = ch; L.cw = cw; L.ch = ch; }

    // Status of every agent; finished trails move into the offscreen cache once.
    const counts = { alive: 0, left: 0, cart: 0, cap: 0 }, secDead = new Map(), secWin = new Map();
    ys.length = 0; let rewind = false;
    for (const a of L.agents) {
      a.st = idx < a.tEnd ? "alive" : a.o.type === "leave" ? "left" : a.o.type === "step_cap" || a.o.type === "error" ? "cap" : "cart";
      counts[a.st]++;
      posAt(a, idx);
      if (a.st === "alive") { ys.push(a.p[1]); if (a.cached) rewind = true; }
    }
    if (rewind) resetCache(L);
    for (const a of L.agents) {
      if (a.st === "alive") continue;
      if (!a.cached) cacheTrail(L, a);
      const m = a.st === "left" ? secDead : a.st === "cart" ? secWin : null;
      if (m) { const k = a.st === "cart" ? a.o.at_section : a.o.section; m.set(k, (m.get(k) ?? 0) + 1); }
    }

    // Camera: a critically damped spring on scroll position and zoom.
    const c = R.cam;
    if (R.mode === "whole") { c.tk = Math.min(W / PW, Hs / H); c.ty = 0; }
    else {
      c.tk = Math.min(1, W / PW);
      const view = Hs / c.tk;
      if (ys.length) { ys.sort((p, q) => p - q); c.ty = Math.min(Math.max(0, H - view), Math.max(0, ys[ys.length >> 1] - view * 0.42)); }
      else c.ty = Math.min(Math.max(0, H - view), c.ty);
    }
    if (c.snap || reduced()) { c.y = c.ty; c.k = c.tk; c.vy = c.vk = 0; c.snap = false; }
    else if (dt > 0) {
      const st = 0.5, om = 2 / st, x = om * dt, e = 1 / (1 + x + 0.48 * x * x + 0.235 * x * x * x);
      let d = c.y - c.ty, t = (c.vy + om * d) * dt; c.vy = (c.vy - om * t) * e; c.y = c.ty + (d + t) * e;
      d = c.k - c.tk; t = (c.vk + om * d) * dt; c.vk = (c.vk - om * t) * e; c.k = c.tk + (d + t) * e;
    }
    const k = c.k;
    R.k = k; R.ox = (W - PW * k) / 2; R.oy = -c.y * k + Math.max(0, (Hs - H * k) / 2);
    const xf = `translate(${R.ox.toFixed(2)}px,${R.oy.toFixed(2)}px) scale(${k.toFixed(4)})`;
    if (xf !== R.xform) { R.xform = xf; L.world.style.transform = xf; }

    const ctx = L.ctx;
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, L.cv.width, L.cv.height);
    ctx.setTransform(dpr * k, 0, 0, dpr * k, dpr * R.ox, dpr * R.oy);
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    const px = (n) => n / k; // screen pixels to page units
    const motion = !reduced();

    // Start line, fold, edited elements.
    ctx.setLineDash([px(6), px(5)]); ctx.lineWidth = px(1); ctx.strokeStyle = C.fold;
    ctx.beginPath(); ctx.moveTo(0, 20); ctx.lineTo(PW, 20); ctx.stroke();
    if (L.fold && L.fold < H) { ctx.beginPath(); ctx.moveTo(0, L.fold); ctx.lineTo(PW, L.fold); ctx.stroke(); }
    ctx.setLineDash([]);
    ctx.font = `600 ${px(11)}px ${MONO}`; ctx.fillStyle = C.label; ctx.textAlign = "right"; ctx.textBaseline = "alphabetic";
    ctx.fillText("start", PW - px(10), 20 - px(5));
    if (L.fold && L.fold < H) ctx.fillText("fold", PW - px(10), L.fold - px(5));
    if (L.changed.length) {
      ctx.setLineDash([px(5), px(3)]); ctx.strokeStyle = C.edit; ctx.lineWidth = px(2); ctx.fillStyle = C.edit;
      for (const b of L.changed) { ctx.strokeRect(b.x - 6, b.y - 6, b.w + 12, b.h + 12); }
      ctx.setLineDash([]); ctx.textAlign = "left";
      for (const b of L.changed) ctx.fillText("edited", Math.min(b.x + b.w + 14, PW - px(48)), b.y + b.h / 2 + px(4));
    }

    // Finished trails come from the cache; live trails are one batched stroke.
    ctx.imageSmoothingEnabled = true; ctx.drawImage(L.cache, 0, 0, PW, H);
    ctx.strokeStyle = C.alive; ctx.lineWidth = px(1.7); ctx.beginPath();
    for (const a of L.agents) if (a.st === "alive") trail(ctx, a, idx);
    ctx.stroke();

    // Ends: a cross for left, a square for cart, a ring for step cap.
    for (const a of L.agents) {
      if (a.st === "alive") continue;
      const x = a.P[a.last][0], y = a.P[a.last][1], age = idx - a.tEnd, s = px(4.5);
      if (a.st === "left") {
        ctx.strokeStyle = C.dead; ctx.lineWidth = px(2);
        ctx.beginPath(); ctx.moveTo(x - s, y - s); ctx.lineTo(x + s, y + s); ctx.moveTo(x + s, y - s); ctx.lineTo(x - s, y + s); ctx.stroke();
        if (motion && age < 0.6) { ctx.strokeStyle = `rgba(222,68,55,${0.6 * (1 - age / 0.6)})`; ctx.lineWidth = px(1.5); ctx.beginPath(); ctx.arc(x, y, px(5 + 14 * age / 0.6), 0, 7); ctx.stroke(); }
      } else if (a.st === "cart") {
        ctx.fillStyle = C.win; ctx.fillRect(x - s, y - s, 2 * s, 2 * s);
        if (motion && age < 0.9) { ctx.strokeStyle = `rgba(30,154,83,${0.8 * (1 - age / 0.9)})`; ctx.lineWidth = px(2.2); ctx.beginPath(); ctx.arc(x, y, px(6 + 26 * age / 0.9), 0, 7); ctx.stroke(); }
      } else {
        ctx.strokeStyle = C.cap; ctx.lineWidth = px(1.6); ctx.beginPath(); ctx.arc(x, y, px(4), 0, 7); ctx.stroke();
      }
    }

    // Live heads, colored by the mental-state stage of the step they are on.
    const hr = px(k > 0.6 ? 4.6 : 3.4); ctx.strokeStyle = "#fff"; ctx.lineWidth = px(1.2);
    const stepNow = Math.max(0, Math.floor(R.tau));
    for (const a of L.agents) {
      if (a.st !== "alive") continue;
      ctx.fillStyle = STAGE_C[a.r.steps[Math.min(a.n, stepNow)]?.state?.stage] ?? STAGE_C.explore;
      ctx.beginPath(); ctx.arc(a.p[0], a.p[1], hr, 0, 7); ctx.fill(); ctx.stroke();
    }

    // Per-section tallies on the right edge.
    ctx.font = `700 ${px(12)}px ${MONO}`; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (const name of L.geo.order) {
      const b = L.geo.sec[name]; const d = secDead.get(name) ?? 0, w = secWin.get(name) ?? 0;
      if (!d && !w) continue;
      const y = b.y + b.h / 2; let x = b.x + b.w - px(14);
      if (w) { const t = String(w), tw = ctx.measureText(t).width, s = px(4); ctx.fillStyle = C.win; ctx.fillText(t, x, y); ctx.fillRect(x - tw - px(6) - 2 * s, y - s, 2 * s, 2 * s); x -= tw + px(24); }
      if (d) {
        const t = String(d), tw = ctx.measureText(t).width, s = px(3.5), cx = x - tw - px(6) - s;
        ctx.fillStyle = C.dead; ctx.fillText(t, x, y);
        ctx.strokeStyle = C.dead; ctx.lineWidth = px(2); ctx.beginPath(); ctx.moveTo(cx - s, y - s); ctx.lineTo(cx + s, y + s); ctx.moveTo(cx + s, y - s); ctx.lineTo(cx - s, y + s); ctx.stroke();
      }
    }

    // DOM updates only where the value changed.
    if (L.cartEl && L.cartN !== counts.cart) { L.cartN = counts.cart; L.cartEl.textContent = counts.cart; }
    const maxN = R.endTau - 1.4;
    setHud("step", R.tau < 0 ? "start" : `step ${Math.floor(Math.min(R.tau, maxN) + 1e-6)}`);
    setHud("alive", counts.alive); setHud("left", counts.left); setHud("cart", counts.cart); setHud("cap", counts.cap);
    const sc = $("rp-scrub");
    if (!R.scrubbing && Math.abs(+sc.value - Math.max(0, R.tau)) > 0.01) sc.value = Math.max(0, R.tau);
    updateTip();
  }

  function setHud(key, val) {
    if (R.hud[key] === val) return; R.hud[key] = val;
    if (key === "step") $("hud-step").textContent = val;
    else if (key === "cap") { $("hc-cap").hidden = !val; $("hn-cap").textContent = val; }
    else $("hn-" + key).textContent = val;
  }

  // ---------- Generations, result card and controls ----------
  function renderGens() {
    $("rp-gens").innerHTML = S.versions.map((v, i) => {
      const res = R.revealed.has(v) ? results(v) : null;
      const edit = S.pages?.pages?.[v]?.edit;
      return `<button id="rp-gen-${esc(v)}" data-i="${i}" aria-pressed="${i === R.g}"${edit ? ` title="edit ${esc(edit)}"` : ""}>${esc(v)}${res ? ` <span class="gn mono">${res.cart}/${res.n}</span>` : ""}</button>`;
    }).join("");
  }

  function showCard(on) { $("rp-result").classList.toggle("on", on); }
  function showResult() {
    const L = R.L; const v = L.v; const gi = L.gi; const last = gi === S.versions.length - 1;
    R.revealed.add(v); renderGens();
    const res = results(v); let html;
    if (!last) {
      const prev = gi > 0 ? results(S.versions[gi - 1]) : null;
      const delta = prev ? res.cart - prev.cart : null;
      html = `<div class="big"><b>${esc(v)}</b> ${res.cart} of ${res.n} in cart</div>` +
        (delta != null ? `<p>${delta >= 0 ? "+" : ""}${delta} vs ${esc(S.versions[gi - 1])}</p>` : `<p>baseline</p>`) +
        (res.top ? `<p>most left at ${esc(secLabel(res.top[0], L.v))} (${res.top[1]})</p>` : "");
    } else {
      const all = S.versions.map((x) => [x, results(x)]);
      const best = Math.max(...all.map(([, r]) => r.cart));
      html = `<div class="rp-table">${all.map(([x, r]) => `<span class="${r.cart === best ? "best" : ""}">${esc(x)}</span><span class="bar2"><i style="width:${(r.cart / Math.max(1, r.n)) * 100}%"></i></span><span class="${r.cart === best ? "best" : ""}">${r.cart}/${r.n}</span>`).join("")}</div><p>cart counts, no CI</p>`;
    }
    $("rp-result").innerHTML = html; showCard(true);
  }

  function playLabel() {
    if (R.playing) return "Pause";
    if (R.phase === "hold") return R.L && R.L.gi === S.versions.length - 1 ? "Replay" : "Next";
    return "Play";
  }
  function syncPlay() { const b = $("rp-play"), l = playLabel(); if (b.textContent !== l) b.textContent = l; }
  function setPlaying(on) { R.playing = on; syncPlay(); }
  function enterHold() {
    R.phase = "hold"; showResult(); syncPlay();
    if (R.L.gi === S.versions.length - 1) setPlaying(false); else R.hold = HOLD / Math.sqrt(R.speed);
  }
  function goTo(gi, fade = true) { build(gi, fade); }

  // ---------- Loop: runs only while something is moving ----------
  function settled() { const c = R.cam; return Math.abs(c.y - c.ty) < 0.4 && Math.abs(c.k - c.tk) < 0.0004 && Math.abs(c.vy) < 1 && Math.abs(c.vk) < 0.002; }
  function kick() { if (!R.raf && !$("replay").hidden) { R.last = performance.now(); R.raf = requestAnimationFrame(loop); } }
  function loop(now) {
    R.raf = 0;
    if (!R.L || $("replay").hidden) return;
    const dt = Math.min(0.1, Math.max(0, (now - R.last) / 1000)); R.last = now;
    if (R.phase === "run") {
      if (R.playing) R.tau += dt * RATE * R.speed;
      if (R.tau >= R.endTau) { R.tau = R.endTau; enterHold(); }
    } else if (R.playing) {
      R.hold -= dt;
      if (R.hold <= 0) { goTo(R.g + 1); return; }
    }
    frame(dt);
    if (R.playing || !settled()) R.raf = requestAnimationFrame(loop);
  }
  function play() {
    if (R.stale || !R.L) build(R.g, false);
    if (R.phase === "hold") { if (R.g >= S.versions.length - 1) { R.revealed.clear(); build(0, true); } else build(R.g + 1, true); }
    setPlaying(true); kick();
  }
  function stop() { setPlaying(false); }

  $("rp-play").addEventListener("click", () => (R.playing ? stop() : play()));
  $("rp-restart").addEventListener("click", () => { R.revealed.clear(); build(0, false); setPlaying(true); kick(); });
  $("rp-speed").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    R.speed = +b.dataset.v; for (const x of $("rp-speed").querySelectorAll("button")) x.setAttribute("aria-pressed", x === b);
  });
  $("rp-cam").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    R.mode = b.dataset.v; for (const x of $("rp-cam").querySelectorAll("button")) x.setAttribute("aria-pressed", x === b);
    kick();
  });
  $("rp-gens").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    goTo(+b.dataset.i); kick();
  });
  $("rp-scrub").addEventListener("input", (e) => {
    if (!R.L) return;
    R.scrubbing = true; stop();
    R.tau = +e.target.value; R.phase = "run"; showCard(false); syncPlay(); kick();
  });
  $("rp-scrub").addEventListener("change", () => { R.scrubbing = false; });

  // ---------- Hover: who is this dot, and what are they thinking right now? ----------
  const tip = () => $("rp-tip");
  function updateTip() {
    const L = R.L; const t = tip();
    if (!R.ptr || !L) { t.classList.remove("on"); return; }
    const wx = (R.ptr.x - R.ox) / R.k, wy = (R.ptr.y - R.oy) / R.k;
    let best = null, bd = (14 / R.k) ** 2;
    for (const a of L.agents) {
      const p = a.st === "alive" ? a.p : a.P[a.last];
      const d = (p[0] - wx) ** 2 + (p[1] - wy) ** 2;
      if (d < bd) { bd = d; best = a; }
    }
    if (!best) { t.classList.remove("on"); return; }
    const i = Math.max(0, Math.min(best.n, Math.floor(R.tau))); const s = best.r.steps[i];
    const status = best.st === "alive" ? `step ${i}, ${secLabel(s.section, best.r.page_version)}, ${s.state?.stage ?? ""}`
      : best.st === "left" ? `left at ${best.o.section}, step ${best.o.step}`
      : best.st === "cart" ? `cart at step ${best.o.at}` : best.o.type === "error" ? "stopped by an error" : "hit the step cap";
    const said = best.st === "alive" ? s.state?.intention : best.r.steps[best.n]?.state?.intention;
    const key = `${best.pid}|${status}|${said}`;
    if (key !== R.tipKey) {
      R.tipKey = key;
      $("tip-id").textContent = best.pid; $("tip-tag").textContent = tagOf(best.r.persona);
      $("tip-st").textContent = status; $("tip-say").textContent = said ? `“${said}”` : "";
    }
    t.classList.add("on");
  }
  const stageEl = $("rp-stage");
  stageEl.addEventListener("pointermove", (e) => {
    const rect = stageEl.getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    R.ptr = { x, y };
    tip().style.transform = `translate(${Math.max(0, Math.min(x + 14, rect.width - 276))}px,${Math.max(0, Math.min(y + 14, rect.height - 92))}px)`;
    if (!R.raf) updateTip();
  });
  const leave = () => { R.ptr = null; tip().classList.remove("on"); };
  stageEl.addEventListener("pointerleave", leave);
  stageEl.addEventListener("pointercancel", leave);

  new ResizeObserver(() => {
    R.W = stageEl.clientWidth; R.Hs = stageEl.clientHeight;
    if (R.L && !$("replay").hidden) kick();
  }).observe(stageEl);

  window.ECOSIM_REPLAY = {
    show() {
      R.W = stageEl.clientWidth; R.Hs = stageEl.clientHeight;
      if (R.stale || !R.L) { R.revealed.clear(); build(Math.min(R.g, S.versions.length - 1), false); }
      else kick();
    },
    hide() { stop(); },
    reset() {
      stop(); R.stale = true; R.g = 0; R.revealed.clear();
      if (R.L) { R.L.el.remove(); R.L = null; }
      if (!$("replay").hidden) { R.W = stageEl.clientWidth; R.Hs = stageEl.clientHeight; build(0, false); }
    },
  };
})();
