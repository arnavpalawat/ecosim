/* ecosim Replay: the whole crowd runs the store page together, one generation per page version.
 *
 * Reads the same data as the rest of the viewer (window.ECOSIM, filled from sessions.jsonl and
 * pages.json). The storefront is rendered from pages.json; element and section boxes are measured
 * from that render, standing in for the screenshot + element boxes the real reader (1.3) would give.
 * Where a person "is" at a step: the element they clicked or selected, otherwise a reading point
 * inside the section in view. Shoppers never learn between generations; only the page changes.
 */
(() => {
  const X = window.ECOSIM;
  if (!X) return;
  const { S, esc, tagOf, jit } = X;
  const $ = (id) => document.getElementById(id);

  const DW = 1280;   // design width of the page, px (pages.json coordinates)
  const RATE = 1.1;  // steps per second at 1×
  const HOLD = 2.8;  // seconds the result card shows before the next generation
  const reduce = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

  // Canvas colors sit on the storefront, which is always light, so they are fixed.
  const STAGE_C = { explore: "#3a9be0", evaluate: "#2f6fd0", compare: "#5a4cd6", decide: "#8a3cc8", confirm: "#bf379d" };
  const C = { alive: "rgba(47,111,208,0.34)", dead: "#de4437", deadTrail: "rgba(110,100,95,0.16)",
    win: "#1e9a53", winTrail: "rgba(30,154,83,0.55)", cap: "#8a96a3", capTrail: "rgba(138,150,163,0.3)",
    fold: "rgba(60,50,45,0.45)", label: "#5b4b42" };

  const R = { g: 0, gen: null, stale: true, tau: -1, endTau: 0, playing: false, speed: 1, cam: "follow",
    camY: 0, k: 1, ox: 0, oy: 0, last: 0, raf: 0, hold: 0, revealed: new Set(), hud: "", fontsHooked: false };

  // ---------- Storefront (rendered from pages.json) ----------
  const BAG = `<svg viewBox="0 0 300 360" aria-hidden="true"><ellipse cx="150" cy="342" rx="112" ry="12" fill="#000" opacity=".08"/>
    <path d="M60 72 L240 72 L256 330 Q150 346 44 330 Z" fill="#3a2418"/><path d="M60 72 L82 30 L218 30 L240 72 Z" fill="#4c3122"/>
    <path d="M82 30 L218 30" stroke="#22150f" stroke-width="7"/><circle cx="150" cy="104" r="9" fill="#b5562b"/>
    <rect x="86" y="132" width="128" height="140" rx="8" fill="#f3e9df"/>
    <text x="150" y="184" text-anchor="middle" font-family="Fraunces, Georgia, serif" font-size="24" font-weight="700" fill="#2a1a12">House</text>
    <text x="150" y="210" text-anchor="middle" font-family="Fraunces, Georgia, serif" font-size="24" font-weight="700" fill="#2a1a12">Blend</text>
    <text x="150" y="242" text-anchor="middle" font-family="Instrument Sans, sans-serif" font-size="11" letter-spacing="2" fill="#b5562b">MEDIUM ROAST</text></svg>`;
  const NAV = `<header class="st-nav"><span class="st-logo">Mock Roasters</span><nav><span>Shop</span><span>Subscriptions</span><span>Our farms</span></nav><span class="st-cart">Cart <b id="rp-cartn">0</b></span></header>`;

  function elHTML(e) {
    const a = `data-id="${esc(e.id)}"${e.changed ? " data-changed" : ""}`;
    const t = esc(e.text);
    switch (e.role) {
      case "heading": return `<h2 class="se-h" ${a}>${t}</h2>`;
      case "button": return `<span class="se-btn" ${a}>${t}</span>`;
      case "select": {
        const [l, v] = String(e.text ?? "").split(/:\s*/);
        return `<span class="se-sel" ${a}><small>${esc(l)}</small><b>${esc(v ?? "")}</b><i>▾</i></span>`;
      }
      case "link": return `<span class="se-a" ${a}>${t} →</span>`;
      case "rating": return `<span class="se-r" ${a}><span class="stars">★★★★★</span> ${esc(String(e.text ?? "").replace("★", "").replace(/\s+/g, " "))}</span>`;
      default: return `<p class="se-t" ${a}>${t}</p>`;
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
      default: body = head + all;
    }
    return `<section class="sx sx-${esc(s.name)}" data-sec="${esc(s.name)}" style="height:${+s.height || 300}px">${s.name === "hero" ? NAV : ""}<span class="sec-tag">${esc(s.name)}</span><div class="sx-in">${body}</div></section>`;
  }

  function sectionsFor(v) {
    const pg = S.pages?.pages?.[v];
    if (pg?.sections?.length) return pg.sections;
    // No layout file: sections in the order people first reach them, equal heights.
    const first = new Map();
    for (const r of S.sessions) if ((r.page_version ?? "A") === v) r.steps.forEach((s, i) => { if (!first.has(s.section) || first.get(s.section) > i) first.set(s.section, i); });
    return [...first.entries()].sort((a, b) => a[1] - b[1]).map(([name], i) => ({ name, y: i * 300, height: 300, elements: [] }));
  }

  function measure() {
    const store = $("rp-store");
    const base = store.getBoundingClientRect();
    const f = base.width ? DW / base.width : 1;
    const box = (el) => { const r = el.getBoundingClientRect(); return { x: (r.left - base.left) * f, y: (r.top - base.top) * f, w: r.width * f, h: r.height * f }; };
    const geo = { el: {}, sec: {}, order: [], H: base.height * f };
    for (const el of store.querySelectorAll("[data-id]")) geo.el[el.dataset.id] = box(el);
    for (const el of store.querySelectorAll("[data-sec]")) { geo.sec[el.dataset.sec] = box(el); geo.order.push(el.dataset.sec); }
    return geo;
  }

  // ---------- Agents ----------
  function pointFor(r, i, geo, lane) {
    const s = r.steps[i]; const pid = r.persona.persona_id;
    const wob = (k) => jit(`${pid}/${k}/${i}`) - 0.5;
    const id = s.action?.target?.id ?? s.action?.id; const b = id && geo.el[id];
    if (b) return [b.x + b.w / 2 + wob("bx") * Math.min(b.w * 0.7, 70), b.y + b.h / 2 + wob("by") * Math.min(b.h * 0.5, 10)];
    const c = geo.sec[s.section];
    if (!c) return [DW / 2, 40];
    return [c.x + c.w * (0.08 + 0.84 * (0.7 * lane + 0.3 * (wob("sx") + 0.5))), c.y + c.h * (0.25 + 0.5 * (wob("sy") + 0.5))];
  }

  function results(v) {
    const rs = S.sessions.filter((r) => (r.page_version ?? "A") === v);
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

  function build(gi) {
    const v = S.versions[gi];
    if (v == null) return;
    $("rp-store").innerHTML = sectionsFor(v).map(sectionHTML).join("");
    const geo = measure();
    const agents = S.sessions.filter((r) => (r.page_version ?? "A") === v).map((r) => {
      const pid = r.persona.persona_id; const lane = jit(pid + "/lane");
      const pts = [[DW * (0.12 + 0.76 * lane), 20], ...r.steps.map((_, i) => pointFor(r, i, geo, lane))];
      return { r, pid, pts, o: r.outcome, n: r.steps.length - 1, tEnd: r.steps.length + 0.4 };
    });
    const pg = S.pages?.pages?.[v];
    R.gen = { v, gi, geo, agents, pg, fold: S.pages?.viewport?.height ?? null };
    R.endTau = Math.max(0, ...agents.map((a) => a.n)) + 1.4;
    R.g = gi; R.tau = -1; R.camY = 0; R.hold = 0; R.stale = false; R.hud = "";
    $("rp-result").hidden = true;
    renderGens();
    if (!R.fontsHooked && document.fonts?.ready) {
      R.fontsHooked = true; // web fonts change text sizes, so measure again once they have loaded
      document.fonts.ready.then(() => { if (R.gen && !$("replay").hidden) { const t = R.tau; build(R.g); R.tau = t; frame(0); } });
    }
  }

  // ---------- Motion ----------
  const ease = (u) => (u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2);
  const seg = (f) => ease(Math.min(1, Math.max(0, (f - 0.15) / 0.7))); // pause briefly at each point: "thinking"
  // Cubic with vertical handles: paths flow down (or back up) the page and never overshoot.
  function segPt(P, k, u) {
    const [x1, y1] = P[k], [x2, y2] = P[k + 1]; const h = (y2 - y1) * 0.5;
    const v = 1 - u, a = v * v * v, b = 3 * v * v * u, c = 3 * v * u * u, d = u * u * u;
    return [a * x1 + b * x1 + c * x2 + d * x2, a * y1 + b * (y1 + h) + c * (y2 - h) + d * y2];
  }
  function posAt(a, idx) {
    const P = a.pts, last = P.length - 1;
    if (idx >= last) return P[last];
    if (idx <= 0) return P[0];
    const k = Math.floor(idx);
    return segPt(P, k, seg(idx - k));
  }
  function trace(ctx, a, idx) {
    const P = a.pts, last = P.length - 1, end = Math.min(idx, last);
    ctx.moveTo(P[0][0], P[0][1]);
    for (let k = 0; k < end; k++) {
      const uMax = k + 1 <= end ? 1 : seg(end - k);
      if (uMax <= 0) break;
      for (let j = 1; j <= 10; j++) { const q = segPt(P, k, (j / 10) * uMax); ctx.lineTo(q[0], q[1]); }
    }
  }

  // ---------- Drawing ----------
  function frame(dt) {
    const G = R.gen; const stage = $("rp-stage");
    if (!G || !stage) return;
    const W = stage.clientWidth, Hs = stage.clientHeight;
    if (!W || !Hs) return;
    const cv = $("rp-canvas"); const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(Hs * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(Hs * dpr); }
    const H = G.geo.H; const idx = R.tau + 1;

    // Status of every agent at this moment.
    const alive = [], counts = { alive: 0, left: 0, cart: 0, cap: 0 }, secDead = new Map(), secWin = new Map();
    for (const a of G.agents) {
      a.st = idx < a.tEnd ? "alive" : a.o.type === "leave" ? "left" : a.o.type === "step_cap" ? "cap" : "cart";
      counts[a.st]++;
      a.p = posAt(a, idx);
      if (a.st === "alive") alive.push(a);
      else if (a.st === "left") secDead.set(a.o.section, (secDead.get(a.o.section) ?? 0) + 1);
      else if (a.st === "cart") secWin.set(a.o.section, (secWin.get(a.o.section) ?? 0) + 1);
    }

    // Camera.
    let k, ox, oy;
    if (R.cam === "whole") { k = Math.min(W / DW, Hs / H); ox = (W - DW * k) / 2; oy = Math.max(0, (Hs - H * k) / 2); R.camY = 0; }
    else {
      k = Math.min(1, W / DW); ox = (W - DW * k) / 2; oy = 0;
      const view = Hs / k;
      const ys = alive.map((a) => a.p[1]).sort((p, q) => p - q);
      const target = Math.min(Math.max(0, H - view), Math.max(0, ys.length ? ys[Math.floor(ys.length * 0.5)] - view * 0.42 : R.camY));
      if (dt > 0) R.camY += (target - R.camY) * (reduce() ? 1 : 1 - Math.exp(-dt * 2.4));
      R.camY = Math.min(Math.max(0, H - view), Math.max(0, R.camY));
    }
    R.k = k; R.ox = ox; R.oy = oy - R.camY * k;
    $("rp-world").style.transform = `translate(${ox}px, ${R.oy}px) scale(${k})`;

    const ctx = cv.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.setTransform(dpr * k, 0, 0, dpr * k, dpr * ox, dpr * R.oy);
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    const px = (n) => n / k; // screen pixels to world units

    // Start line and fold.
    ctx.setLineDash([px(6), px(5)]); ctx.lineWidth = px(1);
    ctx.strokeStyle = C.fold; ctx.beginPath(); ctx.moveTo(0, 20); ctx.lineTo(DW, 20); ctx.stroke();
    if (G.fold && G.fold < H) { ctx.beginPath(); ctx.moveTo(0, G.fold); ctx.lineTo(DW, G.fold); ctx.stroke(); }
    ctx.setLineDash([]);
    ctx.font = `600 ${px(11)}px "JetBrains Mono", ui-monospace, monospace`; ctx.fillStyle = C.label; ctx.textAlign = "right";
    ctx.fillText("START", DW - px(10), 20 - px(5));
    if (G.fold && G.fold < H) ctx.fillText("END OF FIRST SCREEN", DW - px(10), G.fold - px(5));

    // Trails: eliminated first (faint), then finished, then the ones still going.
    const groups = [["left", C.deadTrail, 1.2], ["cap", C.capTrail, 1.2], ["cart", C.winTrail, 2], ["alive", C.alive, 1.7]];
    for (const [st, color, w] of groups) {
      ctx.strokeStyle = color; ctx.lineWidth = px(w);
      for (const a of G.agents) if (a.st === st) { ctx.beginPath(); trace(ctx, a, idx); ctx.stroke(); }
    }

    // Endings.
    const motion = !reduce();
    for (const a of G.agents) {
      if (a.st === "alive") continue;
      const [x, y] = a.pts[a.pts.length - 1]; const age = idx - a.tEnd;
      if (a.st === "left") {
        const s = px(4.5); ctx.strokeStyle = C.dead; ctx.lineWidth = px(2);
        ctx.beginPath(); ctx.moveTo(x - s, y - s); ctx.lineTo(x + s, y + s); ctx.moveTo(x + s, y - s); ctx.lineTo(x - s, y + s); ctx.stroke();
        if (motion && age < 0.6) { ctx.strokeStyle = `rgba(222,68,55,${0.6 * (1 - age / 0.6)})`; ctx.lineWidth = px(1.5); ctx.beginPath(); ctx.arc(x, y, px(5 + 14 * age / 0.6), 0, 7); ctx.stroke(); }
      } else if (a.st === "cart") {
        const s = px(4.5); ctx.fillStyle = C.win; ctx.fillRect(x - s, y - s, 2 * s, 2 * s);
        if (motion && age < 0.9) { ctx.strokeStyle = `rgba(30,154,83,${0.8 * (1 - age / 0.9)})`; ctx.lineWidth = px(2.2); ctx.beginPath(); ctx.arc(x, y, px(6 + 26 * age / 0.9), 0, 7); ctx.stroke(); }
      } else {
        ctx.strokeStyle = C.cap; ctx.lineWidth = px(1.6); ctx.beginPath(); ctx.arc(x, y, px(4), 0, 7); ctx.stroke();
      }
    }

    // Live heads, colored by the mental-state stage of the step they are on.
    const hr = px(k > 0.6 ? 4.6 : 3.4);
    for (const a of alive) {
      const st = a.r.steps[Math.max(0, Math.min(a.n, Math.floor(R.tau)))]?.state?.stage;
      const col = STAGE_C[st] ?? STAGE_C.explore; const [x, y] = a.p;
      ctx.globalAlpha = 0.18; ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x, y, hr * 2.3, 0, 7); ctx.fill();
      ctx.globalAlpha = 1; ctx.beginPath(); ctx.arc(x, y, hr, 0, 7); ctx.fill();
      ctx.strokeStyle = "#fff"; ctx.lineWidth = px(1.2); ctx.stroke();
    }

    // Per-section tallies on the right edge.
    ctx.font = `700 ${px(12)}px "JetBrains Mono", ui-monospace, monospace`; ctx.textAlign = "right";
    for (const name of G.geo.order) {
      const b = G.geo.sec[name]; const d = secDead.get(name) ?? 0, w = secWin.get(name) ?? 0;
      if (!d && !w) continue;
      const y = b.y + b.h / 2; let x = DW - px(14);
      if (w) { ctx.fillStyle = C.win; ctx.fillText(`■ ${w}`, x, y); x -= px(48); }
      if (d) { ctx.fillStyle = C.dead; ctx.fillText(`✕ ${d}`, x, y); }
    }

    // HUD and the store's cart badge.
    const cartEl = $("rp-cartn"); if (cartEl && cartEl.textContent !== String(counts.cart)) cartEl.textContent = counts.cart;
    const step = R.tau < 0 ? "on the start line" : `step ${Math.min(Math.floor(R.tau), R.endTau - 1.4)}`;
    const hud = `<div class="gt">Gen ${G.gi + 1}</div><div class="gs">page ${esc(G.v)}${G.pg?.edit ? ` · edit: ${esc(G.pg.edit)}` : " · baseline"} · ${step}</div>` +
      `<div class="cnt"><span class="c-alive">● ${counts.alive} shopping</span><span class="c-dead">✕ ${counts.left} left</span><span class="c-win">■ ${counts.cart} in cart</span>${counts.cap ? `<span class="c-cap">○ ${counts.cap} gave up</span>` : ""}</div>`;
    if (hud !== R.hud) { R.hud = hud; $("rp-hud").innerHTML = hud; }
  }

  // ---------- Generations, results and controls ----------
  function renderGens() {
    $("rp-gens").innerHTML = S.versions.map((v, i) => {
      const shown = R.revealed.has(v); const res = shown ? results(v) : null;
      return `<button class="rp-gen" id="rp-gen-${esc(v)}" data-i="${i}" aria-current="${i === R.g}">
        <span>Gen ${i + 1} · page ${esc(v)}</span>
        <span class="gb"><i style="width:${res ? (res.cart / res.n) * 100 : 0}%"></i></span>
        <span class="gn">${res ? `${res.cart}/${res.n} reached cart` : "not run yet"}</span></button>`;
    }).join("");
  }

  function showResult() {
    const v = R.gen.v; const gi = R.gen.gi; const last = gi === S.versions.length - 1;
    R.revealed.add(v); renderGens();
    const res = results(v);
    let html;
    if (!last) {
      const prev = gi > 0 ? results(S.versions[gi - 1]) : null;
      const delta = prev ? res.cart - prev.cart : null;
      html = `<h3>Gen ${gi + 1} · page ${esc(v)}: ${res.cart} of ${res.n} reached the cart</h3>
        <p>${delta == null ? "This is the baseline page." : `${delta >= 0 ? "+" : ""}${delta} compared with Gen ${gi}.`}
        ${res.top ? `Most people left at <b>${esc(res.top[0])}</b> (${res.top[1]}).` : ""}</p>
        <p class="note">Next: the same ${res.n} shoppers on page ${esc(S.versions[gi + 1])}${S.pages?.pages?.[S.versions[gi + 1]]?.edit ? ` (${esc(S.pages.pages[S.versions[gi + 1]].edit)})` : ""}.</p>
        <div class="rp-actions"><button class="filebtn" data-act="next">Next generation ▸</button></div>`;
    } else {
      const all = S.versions.map((x) => [x, results(x)]);
      const best = Math.max(...all.map(([, r]) => r.cart));
      html = `<h3>All generations</h3><div class="rp-table">${all.map(([x, r], i) => `<span>Gen ${i + 1} · page ${esc(x)}</span><span class="gb"><i style="width:${(r.cart / r.n) * 100}%"></i></span><b>${r.cart}/${r.n}${r.cart === best ? " ★" : ""}</b>`).join("")}</div>
        <p class="note">The same shoppers ran every generation. Only the page changed, so differences come from the page. A generation can do worse than the one before; that is a real outcome, not an error. Raw counts, mock data.</p>
        <div class="rp-actions"><button class="filebtn" data-act="restart">Watch again from Gen 1</button></div>`;
    }
    $("rp-result").innerHTML = html; $("rp-result").hidden = false;
    if (last) stop(); else if (R.playing) R.hold = HOLD / Math.sqrt(R.speed);
  }

  function goTo(gi) { build(gi); frame(0); }
  function tick(now) {
    if (!R.playing) return;
    const dt = Math.min(0.1, (now - R.last) / 1000); R.last = now;
    if (R.hold > 0) { R.hold -= dt; if (R.hold <= 0) goTo(R.g + 1); }
    else if ($("rp-result").hidden) {
      R.tau += dt * RATE * R.speed;
      if (R.tau >= R.endTau) { R.tau = R.endTau; frame(dt); showResult(); }
    }
    frame(dt);
    R.raf = requestAnimationFrame(tick);
  }
  function play() {
    if (R.stale || !R.gen) build(R.g);
    if (!$("rp-result").hidden) { // resuming from a result card moves on
      if (R.g >= S.versions.length - 1) build(0); else build(R.g + 1);
    }
    R.playing = true; R.last = performance.now(); $("rp-play").textContent = "❚❚ Pause";
    cancelAnimationFrame(R.raf); R.raf = requestAnimationFrame(tick);
  }
  function stop() { R.playing = false; cancelAnimationFrame(R.raf); const b = $("rp-play"); if (b) b.textContent = "▶ Play"; }

  $("rp-play").addEventListener("click", () => (R.playing ? stop() : play()));
  $("rp-restart").addEventListener("click", () => { R.revealed.clear(); build(0); frame(0); play(); });
  $("rp-speed").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    R.speed = +b.dataset.v; for (const x of $("rp-speed").querySelectorAll("button")) x.setAttribute("aria-pressed", x === b);
  });
  $("rp-cam").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    R.cam = b.dataset.v; for (const x of $("rp-cam").querySelectorAll("button")) x.setAttribute("aria-pressed", x === b);
    frame(0);
  });
  $("rp-gens").addEventListener("click", (e) => {
    const b = e.target.closest(".rp-gen"); if (!b) return;
    goTo(+b.dataset.i);
  });
  $("rp-result").addEventListener("click", (e) => {
    const b = e.target.closest("[data-act]"); if (!b) return;
    if (b.dataset.act === "next") { goTo(R.g + 1); play(); }
    else { R.revealed.clear(); goTo(0); play(); }
  });

  // Hover: who is this dot, and what are they thinking right now?
  $("rp-stage").addEventListener("mousemove", (e) => {
    const G = R.gen; const tip = $("rp-tip"); if (!G) return;
    const rect = $("rp-stage").getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    const wx = (sx - R.ox) / R.k, wy = (sy - R.oy) / R.k;
    let best = null, bd = (14 / R.k) ** 2;
    for (const a of G.agents) {
      const p = a.st === "alive" ? a.p : a.pts[a.pts.length - 1];
      const d = (p[0] - wx) ** 2 + (p[1] - wy) ** 2;
      if (d < bd) { bd = d; best = a; }
    }
    if (!best) { tip.hidden = true; return; }
    const i = Math.max(0, Math.min(best.n, Math.floor(R.tau))); const s = best.r.steps[i];
    const status = best.st === "alive" ? `step ${i} · ${esc(s.section)} · ${esc(s.state?.stage ?? "")}`
      : best.st === "left" ? `left at ${esc(best.o.section)} (step ${best.o.step})`
      : best.st === "cart" ? `added to cart at step ${best.o.step}` : "hit the step cap";
    const said = best.st === "alive" ? s.state?.intention : best.r.steps[best.n]?.state?.intention;
    tip.innerHTML = `<b>${esc(best.pid)}</b> <span class="note">${esc(tagOf(best.r.persona))}</span><div>${status}</div>${said ? `<div class="rp-say">“${esc(said)}”</div>` : ""}`;
    tip.hidden = false;
    tip.style.left = Math.min(sx + 14, rect.width - 290) + "px"; tip.style.top = Math.min(sy + 14, rect.height - 90) + "px";
  });
  $("rp-stage").addEventListener("mouseleave", () => { $("rp-tip").hidden = true; });
  window.addEventListener("resize", () => { if (!$("replay").hidden) frame(0); });

  window.ECOSIM_REPLAY = {
    show() { if (R.stale || !R.gen) { R.revealed.clear(); build(Math.min(R.g, S.versions.length - 1)); } frame(0); },
    hide() { stop(); },
    reset() { stop(); R.stale = true; R.g = 0; R.revealed.clear(); if (!$("replay").hidden) { build(0); frame(0); } },
  };
})();
