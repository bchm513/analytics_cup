/* Space Creation Explorer — everything that happens per frame runs here, in the browser.
   The server sends a whole play at once (dcc.Store "playdata"); these functions turn one frame of it into a figure. */

const CONTESTED = "#7c8a83";   // suggestion into contested space

// every percentage in the dashboard, to one decimal place
function pct1(v) { return (v === undefined || v === null || isNaN(v)) ? "–" : `${(v * 100).toFixed(1)}%`; }
// a suggestion's first line: what shows on hover
function passLine(name, p) { return p === undefined || p === null ? `${name}: best spot` : `pass to ${name} works ~${pct1(p)}`; }
// the opened space around a pocket that needs a long run: free of defenders now, but they get there first
const LONG_RUN_FREE_M2 = 20;
function roomLabel(r) {
  if (!r || !r.tight) return null;
  return (r.free_now_m2 || 0) >= LONG_RUN_FREE_M2 ? "Long run onto it" : "Little free room";
}

// hover over a star or the space: two lines for the runner it belongs to
function hoverLines(q) {
  let t = `similar passes reach ${q.name || "him"} ${pct1(q.p)} of the time`;
  if (q.played !== undefined && q.played !== null) t += `<br>similar passes are attempted ${pct1(q.played)} of the time`;
  return t;
}
function qOf(b) {
  const r = (b && b.risk) || {};
  return {p: r.p_success, played: r.p_played, tight: !!(r.tight || r.rare), name: b && b.name, pid: b && b.pid};
}

// Links in the details open the About section at the right item and flash it
document.addEventListener("click", e => {
  const a = e.target.closest && e.target.closest('a[href^="#about"]');
  if (!a) return;
  e.preventDefault();
  const d = document.getElementById("about");
  if (!d) return;
  d.open = true;
  const id = a.getAttribute("href").slice(1);
  const item = document.getElementById(id) || d;
  item.scrollIntoView({behavior: "smooth", block: "center"});
  item.classList.remove("flash"); void item.offsetWidth; item.classList.add("flash");
  setTimeout(() => item.classList.remove("flash"), 2200);
});

// A name in "Where teammates should go": select that runner (his arrow and star, the hover follows him); the same
// name again goes back to the best runner
document.addEventListener("click", e => {
  const a = e.target.closest && e.target.closest("a.ben-pick");
  if (!a) return;
  e.preventDefault();
  const pid = Number(a.dataset.pid), st = window._spaceSel || {};
  const sp = window.dash_clientside && window.dash_clientside.set_props;
  if (!sp) return;
  if (st.exp === pid) { sp("selected", {data: null}); sp("expanded", {data: null}); return; }
  sp("selected", {data: pid === st.top ? null : pid});
  sp("expanded", {data: pid});
});

// The details for one runner (shown under his row in the table)
function detailsHtml(b, areaM2) {
  const r = b.risk || {};
  const pct = pct1;
  const model = r.p_success !== undefined && r.model !== false;
  const lab = roomLabel(r);
  const has = v => v !== undefined && v !== null;
  const m = v => (!has(v) || Math.abs(v) > 50) ? "–" : `${v > 0 ? "+" : ""}${v} s`;
  const li = [];
  const head = b.other ? `<b>${b.name}</b>: best runner into another pocket of opened space` +
                         (has(b.pocket) ? ` (${pct(b.pocket)} of it)` : "")
                       : `<b>${b.name}</b>: ` + (b.isTop ? "the best projected runner" : "another option") +
                         (has(b.share) ? ` (${pct(b.share)} of the usable space)` : "");
  if (r.lead) li.push(`<b>Lead pass</b>: played ${r.lead_m} m ahead toward goal for him to run onto ` +
                      `(${r.clear_m} m of free run, a second clear of every defender)`);
  if (has(areaM2)) li.push(`Opened space here (inside the contours): about ${areaM2} m²`);
  if (lab === "Long run onto it") li.push(`<b>Long run onto it</b>: about ${r.free_now_m2} m² around the spot is free ` +
      `of defenders now, but they get there before he can${has(r.t_run) ? ` (he needs ${r.t_run} s)` : ""}`);
  else if (lab) li.push(`<b>Little free room</b>: ${roomTxt(r.room_m2)} of his own around the spot ` +
      `(a realistic pass needs at least ${r.room_min ?? "the fitted"} m²)`);
  else if (has(r.room_m2)) li.push(`Free room once the pass reaches him: about ${r.room_m2} m²` +
      (has(r.keep) ? ` (the team keeps the ball ~${pct(r.keep)} of the time with this much)` : ""));
  if (model) li.push(`Similar passes reach him ${pct(r.p_success)} of the time ` +
                     `(<a href="#about-pass-success-model">pass-success model</a>)`);
  if (has(r.p_played)) li.push(`Similar passes are attempted ${pct(r.p_played)} of the time ` +
                               `(<a href="#about-played-model">played model</a>)` + (r.rare ? ": rarely tried" : ""));
  if (has(r.pass_m)) li.push(`Pass from the ball: ${r.pass_m} m, arriving in ${r.t_ball ?? "–"} s` +
                             (r.passer_turn_deg > 45 ? ` (the passer has to turn ${r.passer_turn_deg}° to play it)` : ""));
  if (has(r.t_run)) li.push(`${b.name} gets there in ${r.t_run} s` + (r.turn_deg ? ` (turning ${r.turn_deg}° from his run)` : ""));
  if (has(r.t_def)) li.push(`Quickest defender to the spot: ${r.t_def} s`);
  if (has(r.lane)) li.push(`Pass's path: ${r.lane_defenders ?? "–"} defender${r.lane_defenders === 1 ? "" : "s"} in the way; ` +
                           `ball ahead of the nearest by ${m(r.lane_margin)} (chance it's cut out ${pct(r.lane)})`);
  if (has(r.spot)) li.push(`Spot: receiver vs quickest defender ${m(r.spot_margin)} (chance he's beaten there ${pct(r.spot)})`);
  if (has(b.first)) li.push(`Gets there before every defender: ${pct(b.first)}`);
  const reaches = `Similar passes reach ${b.name} ${pct(r.p_success)} of the time`;
  const big = t => `<mark>${t}</mark>`;
  const verdict = r.against_run ? big("<b>Contested: against his run.</b>") + ` The passer has to turn ${r.passer_turn_deg}° ` +
                                  "from where he is running to play it, so it is far harder than the numbers alone say."
    : lab === "Long run onto it" ? big("<b>Contested: long run onto it.</b>") + ` ${reaches}, but defenders get to the space before he does.`
    : lab ? big("<b>Contested: little free room.</b>") + ` ${reaches}, but there is too little room to receive it.`
    : r.rare ? big("<b>Contested: rarely tried.</b>") + ` ${reaches} when they are played, but similar passes are ` +
               `attempted ${pct(r.p_played)} of the time.`
    : model ? big(b.contested ? "<b>Contested.</b>" : "<b>Open.</b>") + ` ${reaches}.`
    : big(b.contested ? "<b>Contested.</b>" : "<b>Open.</b>");
  return `<div class="ben-detail"><p>${head}</p><ul>${li.map(x => `<li>${x}</li>`).join("")}</ul><p>${verdict}</p></div>`;
}

// How open a suggested pass is, 0-100: the lower of "not cut out on the way" and "not beaten to the spot"
function openScore(b) {
  const r = (b && b.risk) || {};
  // with the pass-success model: 45% chance or less reads as fully contested, 90% or more as fully open
  if (r.p_success !== undefined && r.p_success !== null) return Math.max(0, Math.min(1, (r.p_success - 0.45) / 0.45));
  if (r.lane === undefined || r.spot === undefined) return b && b.contested ? 0.3 : 0.8;
  return Math.max(0, Math.min(1, Math.min(1 - r.lane, 1 - r.spot)));
}

// Contours fade when the best pass into the space is unlikely to work: 30% strength at a 50% chance or less, full
// strength from 80% (review set 5).
function passFade(b) {
  const p = b && b.risk ? b.risk.p_success : undefined;
  if (p === undefined || p === null) return 1;
  return Math.max(0.3, Math.min(1, 0.3 + 0.7 * (p - 0.5) / 0.3));
}

// Gray (contested) to the attacking team's color (open). Flat below 25 and above 75, the change in between.
function suggestColor(b, teamHex) {
  // never fully gray: even the most contested keeps 35% of the team's color
  const s = openScore(b), x = Math.max(0, Math.min(1, (s - 0.25) / 0.5)), t = 0.35 + 0.65 * x * x * (3 - 2 * x);
  const g = rgbOf(CONTESTED).split(",").map(Number), c = rgbOf(teamHex || C.ben).split(",").map(Number);
  const mix = g.map((v, i) => Math.round(v + (c[i] - v) * t));
  return "#" + mix.map(v => v.toString(16).padStart(2, "0")).join("");
}
const C = {
  turf: "#eef3ec", line: "#b3c2b4", ink: "#1f2a24",
  att: "#c8394e", def: "#2b6a94", created: "42,157,143", ben: "#1f7a6a",
  prime: "233,162,59", designed: "120,100,176", reach: "106,76,147"
};

function rgbOf(hex) {
  const h = (hex || "#888888").replace("#", "");
  return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16)).join(",");
}

// the two clubs' colors in this play (attack = team on the ball); falls back to red/blue
// summaries that are still Markdown (team plays, moments): bold and line breaks are all they use
function mdLite(t) {
  if (!t || t.trim().startsWith("<")) return t;
  const esc = t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  return "<p>" + esc.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/\*(.+?)\*/g, "<i>$1</i>")
    .replace(/ {2}\n/g, "<br>").replace(/\n\n/g, "</p><p>").replace(/\n/g, "<br>") + "</p>";
}

function teamCols(data) {
  const c = (data && data.colors) || {};
  return {att: c.att || C.att, dfn: c.dfn || C.def, attText: c.att_text || "#ffffff", dfnText: c.dfn_text || "#ffffff",
          attName: c.att_name || "Attack", dfnName: c.dfn_name || "Defense"};
}

function zgrid(arr, g, floor) {
  const z = [];
  for (let r = 0; r < g.ny; r++) {
    const row = new Array(g.nx);
    for (let c = 0; c < g.nx; c++) {
      const v = arr[r * g.nx + c] / 100;
      row[c] = v < floor ? null : v;
    }
    z.push(row);
  }
  return z;
}

function heat(arr, g, scale, floor) {
  return {type: "heatmap", x: g.xs, y: g.ys, z: zgrid(arr, g, floor), zmin: 0, zmax: 1, colorscale: scale,
          showscale: false, hoverinfo: "skip", zsmooth: "best"};
}

function ramp(rgb, a0, a1) {
  return [[0, `rgba(${rgb},${a0})`], [1, `rgba(${rgb},${a1})`]];
}

// Space layers are drawn as contour lines (or lines over a light fill) instead of heat maps.
// lv = [first level, step]; alpha = line strength from the Layers panel (0.2-1).
function contour(arr, g, rgb, lv, alpha, fill, width, lineK, fillK, dash) {
  const t = {type: "contour", x: g.xs, y: g.ys, z: zgrid(arr, g, -1), zmin: 0, zmax: 1, autocontour: false,
             contours: {start: lv[0], end: 1, size: lv[1], coloring: fill ? "fill" : "lines", showlabels: false},
             showscale: false, hoverinfo: "skip", line: {smoothing: 1.1, width: width || 1.5}};
  if (dash) t.line.dash = dash;
  if (fill) {
    // faint tint inside the outermost line, a little stronger where the lines are dense
    const fk = fillK || 1, lk = lineK || 1;
    t.colorscale = [[0, `rgba(${rgb},0)`], [lv[0], `rgba(${rgb},0)`],
                    [Math.min(lv[0] + 0.01, 1), `rgba(${rgb},${Math.min(0.07 * fk * alpha, 1)})`],
                    [1, `rgba(${rgb},${Math.min(0.3 * fk * alpha, 1)})`]];
    t.line.color = `rgba(${rgb},${lk * alpha})`;
  } else {
    const lk = lineK || 1;
    t.colorscale = [[0, `rgba(${rgb},${0.3 * lk * alpha})`], [1, `rgba(${rgb},${lk * alpha})`]];
  }
  return t;
}

// who controls the pitch: blue lines where the defense controls it, red where the attack does
function controlContours(arr, g, alpha, fill, attHex, dfnHex) {
  // each team's color on its side of the 50% boundary, drawn as a soft wide band (a wide faint stroke under a
  // narrower one) rather than a thin line
  const z = zgrid(arr, g, -1), blue = rgbOf(dfnHex || C.def), red = rgbOf(attHex || C.att);
  const layer = (width, k) => ({
    type: "contour", x: g.xs, y: g.ys, z: z, zmin: 0, zmax: 1, autocontour: false, showscale: false, hoverinfo: "skip",
    contours: {start: 0.2, end: 0.8, size: 0.15, coloring: "lines", showlabels: false},
    line: {smoothing: 1.3, width: width},
    colorscale: [[0, `rgba(${blue},${0.7 * k * alpha})`], [0.45, `rgba(${blue},${0.25 * k * alpha})`],
                 [0.55, `rgba(${red},${0.25 * k * alpha})`], [1, `rgba(${red},${0.7 * k * alpha})`]]});
  // a "spray": several strokes from wide and faint to narrow and stronger, so the band fades toward its edges
  return [layer(22, 0.025), layer(16, 0.04), layer(11, 0.06), layer(7, 0.085), layer(3.5, 0.12)];
}

function pitchShapes() {
  const L = 105, W = 68, ln = {color: C.line, width: 1.4};
  const s = [
    {type: "rect", x0: -L / 2, x1: L / 2, y0: -W / 2, y1: W / 2, line: ln, fillcolor: C.turf, layer: "below"},
    {type: "line", x0: 0, x1: 0, y0: -W / 2, y1: W / 2, line: ln, layer: "below"},
    {type: "circle", x0: -9.15, x1: 9.15, y0: -9.15, y1: 9.15, line: ln, layer: "below"}
  ];
  for (const sg of [-1, 1]) {
    s.push({type: "rect", x0: sg * L / 2, x1: sg * (L / 2 - 16.5), y0: -20.16, y1: 20.16, line: ln, layer: "below"});
    s.push({type: "rect", x0: sg * L / 2, x1: sg * (L / 2 - 5.5), y0: -9.16, y1: 9.16, line: ln, layer: "below"});
    s.push({type: "rect", x0: sg * L / 2, x1: sg * (L / 2 + 1.6), y0: -3.66, y1: 3.66, line: ln, layer: "below"});
  }
  return s;
}

function arrowAnn(x0, y0, x1, y1, color, width) {
  return {x: x1, y: y1, ax: x0, ay: y0, xref: "x", yref: "y", axref: "x", ayref: "y", showarrow: true,
          arrowhead: 2, arrowsize: 1, arrowwidth: width, arrowcolor: color, standoff: 7, startstandoff: 7, text: ""};
}

function emptyFigure() {
  return {data: [], layout: baseLayout(pitchShapes(), [])};
}

function baseLayout(shapes, anns) {
  return {
    shapes: shapes, annotations: anns, showlegend: false, autosize: true, uirevision: "pitch",
    margin: {l: 4, r: 4, t: 4, b: 4}, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    xaxis: {range: [-54.5, 54.5], visible: false, fixedrange: true},
    yaxis: {range: [-35.5, 35.5], visible: false, scaleanchor: "x", scaleratio: 1, fixedrange: true},
    hovermode: "closest", dragmode: false,
    hoverlabel: {font: {family: "Barlow, sans-serif", size: 13}, bgcolor: "white", bordercolor: C.line},
    font: {family: "Barlow, sans-serif", color: C.ink}
  };
}

const TABLE_ROWS = 5;

// what a suggestion's pass amounts to, in one word or two (the same calls as the details)
function statusOf(b) {
  const r = (b && b.risk) || {};
  const lab = roomLabel(r);
  if (r.against_run) return ["Against his run", "bad"];
  if (lab === "Long run onto it") return ["Long run", "bad"];
  if (lab) return ["Little room", "bad"];
  if (r.rare) return ["Rarely tried", "bad"];
  if (b && b.contested) return ["Contested", "bad"];
  return ["Open", "good"];
}

// What the pass verdict means for this runner: a click on the verdict shows it (see the listener below). The cutoffs
// come from the server (data.thr) so the text always matches the model the dashboard loaded.
const roomTxt = m => m === undefined || m === null ? "– m² of free room" : (+m <= 0 ? "no free room" : `about ${m} m² of free room`);
function verdictTip(b, thr) {
  const r = (b && b.risk) || {};
  const t = Object.assign({open_p: 0.7, played_min: 0.2, turn_deg: 120}, thr || {});
  const has = v => v !== undefined && v !== null;
  const nm = (b && b.name) || "him";
  const [st] = statusOf(b);
  const reach = has(r.p_success) ? `Similar passes reach ${nm} ${pct1(r.p_success)} of the time` : "";
  const keep = !has(r.keep) ? "" : (has(r.room_m2) && +r.room_m2 <= 0
    ? ` With no free room the team keeps the ball about ${pct1(r.keep)} of the time.`
    : ` With that much room the team keeps the ball about ${pct1(r.keep)} of the time.`);
  const min = has(r.room_min) ? `${r.room_min} m²` : "the fitted minimum";
  let head, body;
  if (st === "Against his run") {
    head = "Against his run";
    body = `The passer is running and would have to turn about ${r.passer_turn_deg ?? "–"}° to play this ball ` +
           `(${t.turn_deg}° or more counts as contested). By the time he has turned, the moment has usually gone, ` +
           `so it is harder than the percentages alone suggest.`;
  } else if (st === "Long run") {
    head = "Long run onto it";
    body = `About ${r.free_now_m2 ?? "–"} m² around the spot is free of defenders right now, but it is a long way for ` +
           `${nm}${has(r.t_run) ? ` (${r.t_run} s)` : ""}. Defenders get to most of it before he and the ball do, ` +
           `leaving him ${roomTxt(r.room_m2)} once the pass reaches him, under the ${min} a realistic pass needs.` + keep;
  } else if (st === "Little room") {
    head = "Little free room";
    body = `Once the pass reaches ${nm}, he has ${roomTxt(r.room_m2)} around him: opened space he gets to before ` +
           `any defender, clear of them now. A realistic pass needs ${min}. He would receive it under pressure.` + keep;
  } else if (st === "Rarely tried") {
    head = "Rarely tried";
    body = `Players attempt passes like this only ${pct1(r.p_played)} of the time (under ${pct1(t.played_min)} counts ` +
           `as rare), so it is seldom a real option` + (reach ? `, even though, when tried, ${reach.charAt(0).toLowerCase() + reach.slice(1)}.` : ".");
  } else if (st === "Contested") {
    head = "Contested";
    body = reach ? `${reach}, under the ${pct1(t.open_p)} we count as open: a defender is likely to cut it out or ` +
                   `get to the spot first${has(r.lane_defenders) ? ` (${r.lane_defenders} in the pass's path)` : ""}.`
                 : "A defender is likely to cut out the pass or beat him to the spot.";
  } else {
    head = "Open";
    body = (reach ? `${reach} (${pct1(t.open_p)} or more counts as open)` : "Nothing flags this pass") +
           (has(r.p_played) ? `, players attempt it ${pct1(r.p_played)} of the time` : "") +
           (has(r.room_m2) ? `, and ${nm} has about ${r.room_m2} m² of free room once it reaches him.` : ".") + keep;
  }
  return `<b>${head}.</b> ${body}`;
}
const escAttr = s => String(s).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

// Click a pass verdict for what it means; click anywhere else (or Esc) to close it
document.addEventListener("click", e => {
  const pill = e.target.closest && e.target.closest(".pass-call[data-tip]");
  let tip = document.getElementById("verdict-tip");
  if (!pill) { if (tip && !e.target.closest("#verdict-tip")) tip.remove(); return; }
  if (tip && tip.dataset.for === pill.dataset.key) { tip.remove(); return; }
  if (!tip) { tip = document.createElement("div"); tip.id = "verdict-tip"; document.body.appendChild(tip); }
  tip.dataset.for = pill.dataset.key;
  tip.innerHTML = pill.dataset.tip;
  // to the left of the verdict, so it never covers the other verdicts in the column; below it if there's no room
  const b = pill.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
  if (b.left - w - 10 >= 4) {
    tip.style.left = `${b.left + window.scrollX - w - 10}px`;
    tip.style.top = `${Math.max(window.scrollY + 4, b.top + window.scrollY + b.height / 2 - h / 2)}px`;
  } else {
    tip.style.left = `${Math.max(8, b.left + window.scrollX)}px`;
    tip.style.top = `${b.bottom + window.scrollY + 6}px`;
  }
});
document.addEventListener("keydown", e => {
  if (e.key === "Escape") { const t = document.getElementById("verdict-tip"); if (t) t.remove(); }
});

const BEN_COLS = [
  ["#", ""], ["Teammate", "Click a name to show his arrow on the pitch; again for the best projected runner"],
  ["Share", "His share of the usable space"], ["Time to reach", "Time to his best spot"],
  ["First", "Chance he gets there before every defender"], ["Control", "Attacking pitch control at his spot"],
  ["Pass reaches", "How often similar passes reach him (pass-success model)"],
  ["Pass attempted", "How often similar passes are attempted (played model)"],
  ["Free room", "Free room he has once the pass reaches him: opened space around his spot that he gets to before any defender, clear of defenders now; each m² counts by how clearly he gets there first"],
  ["Possession held", "How often the team keeps the ball after a pass into that much room"],
  ["Pass verdict", "Open, or why the pass is contested. Click a verdict for what it means"]];

function benTable(bens, f, data, chosen, expanded, areaOf) {
  // Always the same size, so the page never jumps: empty rows show a dash. Names select a runner and open his details.
  const num = {};
  for (const p of (f && f.players) || []) num[p[0]] = p[4];
  const col = teamCols(data).att;
  const topPid = bens && bens[0] ? bens[0].pid : null;
  const has = v => v !== undefined && v !== null;
  const cellsOf = (b, share) => {
    const r = b.risk || {};
    const [st, cls] = statusOf(b);
    return `<td>${share}</td><td>${has(b.t) ? b.t.toFixed(1) + " s" : "–"}</td><td>${has(b.first) ? pct1(b.first) : "–"}</td>` +
           `<td>${has(b.ctrl) ? pct1(b.ctrl) : "–"}</td>` +
           `<td>${has(r.p_success) ? pct1(r.p_success) : "–"}</td><td>${has(r.p_played) ? pct1(r.p_played) : "–"}</td>` +
           `<td>${has(r.room_m2) ? r.room_m2 + " m²" : "–"}</td><td>${has(r.keep) ? pct1(r.keep) : "–"}</td>` +
           `<td><span class="pass-call ${cls}" role="button" title="Click for what this means" ` +
           `data-key="${b.pid}-${b.other ? "o" : "m"}" data-tip="${escAttr(verdictTip(b, data && data.thr))}">${st}</span></td>`;
  };
  const row = (b, extra, share) => {
    const isChosen = chosen && chosen.pid === b.pid;      // the runner shown on the pitch
    return `<tr class="${isChosen ? "chosen" : ""}"><td>${num[b.pid] || ""}</td><td class="name">` +
           `<a href="#" class="ben-pick" data-pid="${b.pid}" style="color:${col}">${b.name}</a>` +
           `${extra}</td>${cellsOf(b, share)}</tr>`;
  };
  let t = `<table class="bentable"><thead><tr>` +
          BEN_COLS.map(([h, tip]) => `<th${tip ? ` title="${tip}"` : ""}>${h}</th>`).join("") + `</tr></thead><tbody>`;
  for (let n = 0; n < TABLE_ROWS; n++) {
    const b = bens && bens[n];
    t += b ? row(b, "", pct1(b.share))
           : `<tr><td></td><td>–</td>${"<td></td>".repeat(BEN_COLS.length - 2)}</tr>`;
  }
  for (const b of (f && f.pockets) || []) {
    t += row(Object.assign({other: true}, b), ' <span class="pocket">other pocket</span>', `${pct1(b.pocket)} of space`);
  }
  t += "</tbody></table>";
  if (f && f.poss_ok === false) {
    t += "<p class='possnote'>Possession may be mis-tagged at this frame: a defender is closest to the ball. " +
         "Suggestions follow SkillCorner's possession tag.</p>";
  }
  return t;
}

// ---------------------------------------------------------------------------------------------------------------
// Legend: only what is switched on
// ---------------------------------------------------------------------------------------------------------------
function swContour(rgb) {
  return `<svg width="26" height="16" viewBox="0 0 26 16"><g fill="none" stroke-width="1.4">` +
         `<ellipse cx="13" cy="8" rx="12" ry="7" stroke="rgba(${rgb},0.35)"/>` +
         `<ellipse cx="13" cy="8" rx="8" ry="4.6" stroke="rgba(${rgb},0.65)"/>` +
         `<ellipse cx="13" cy="8" rx="4" ry="2.3" stroke="rgb(${rgb})"/></g></svg>`;
}
function swSvg(inner) { return `<svg width="26" height="16" viewBox="0 0 26 16">${inner}</svg>`; }
const LEGEND = [
  ["created", () => swContour(C.created), "<b>Usable space</b>: space the movement opened that a teammate can get to first, in the attacking team's color when the best pass into it is open and fading to gray as it gets contested; " +
   "each line is a level and the shading deepens where they are dense; the star marks the best spot for the teammate who gains most. Fainter lines: space opened that nobody can reach in time. " +
   "Each pocket of space takes the color of the best pass into it; very thin dashed lines: little free room, a long run onto it, or a pass players rarely try, so contested. Hover over the space for the pass; click it to go back to the best projected runner"],
  ["prime", () => swContour(C.prime), "<b>Prime space</b>: space that was both designed and actually open"],
  ["designed", () => swContour(C.designed), "<b>Designed space</b>: what the attack's shape opens, ignoring defenders"],
  ["pc", T => swSvg(`<path d="M2 12 Q8 2 13 8" fill="none" stroke="rgba(${rgbOf(T.att)},0.8)" stroke-width="1.4"/>` +
                    `<path d="M13 8 Q18 14 24 4" fill="none" stroke="rgba(${rgbOf(T.dfn)},0.8)" stroke-width="1.4"/>`),
   "<b>Who controls the pitch</b>: red lines where the home team controls it, blue where the away team does"],
  ["drag", T => swSvg(`<line x1="8" y1="8" x2="25" y2="8" stroke="rgba(${rgbOf(T.dfn)},0.35)" stroke-width="1.5"/>` +
                      `<circle cx="7" cy="8" r="5" fill="none" stroke="${T.dfn}" stroke-width="2"/>`),
   "<b>Where a pulled defender would have been</b> without the movement, with a faint line to where he is"],
  ["links", T => swSvg(`<line x1="2" y1="12" x2="24" y2="4" stroke="rgba(${rgbOf(T.att)},0.6)" stroke-width="1.5" stroke-dasharray="2 2"/>`),
   "<b>Mover to the defender he pulls</b>"],
  ["bens", () => swSvg(`<line x1="2" y1="12" x2="17" y2="6" stroke="${C.ben}" stroke-width="2" stroke-dasharray="4 2"/>` +
                       `<path d="M21 2 l1.5 3.6 3.5 .3 -2.7 2.4 .9 3.7 -3.2-2 -3.2 2 .9-3.7 -2.7-2.4 3.5-.3z" fill="${C.ben}"/>`),
   "<b>Where a teammate should go</b>: arrow to his best spot in the opened space, in his team's color when the pass is open and fading to gray as it gets contested (dotted with a hollow star once it is). The best projected runner is shown; click a star, a player or a name in the table below to see another runner"],
  ["cover", () => swSvg(`<circle cx="13" cy="8" r="6.5" fill="none" stroke="${C.ben}" stroke-width="1.6" stroke-dasharray="2 2"/>`),
   "<b>Vacated spot</b>: green = still free, purple = overloaded, gray = covered again"],
  ["expected", T => swSvg(`<circle cx="13" cy="8" r="4" fill="none" stroke="${T.dfn}" stroke-width="1.2"/>`),
   "<b>Every defender's expected spot</b>"]
];

function legendHtml(layers, items, sel, data) {
  const L = new Set((layers || []).concat(items || []));
  const T = teamCols(data);
  let h = "";
  if (L.has("attackers") || L.has("defenders")) {
    h += `<span class="lg">${swSvg(`<circle cx="8" cy="8" r="5.5" fill="${T.att}"/><circle cx="19" cy="8" r="5.5" fill="${T.dfn}"/>`)}` +
         `<span><b style="color:${T.att}">${T.attName}</b> (on the ball) / <b style="color:${T.dfn}">${T.dfnName}</b>; ` +
         `a black ring marks the mover</span></span>`;
  }
  for (const [key, sw, text] of LEGEND) {
    if (L.has(key)) h += `<span class="lg">${sw(T)}<span>${text}</span></span>`;
  }
  return h;
}

window.dash_clientside = Object.assign({}, window.dash_clientside, {
  space: {
    // written into #legend directly: dcc.Markdown's HTML parser mangles inline SVG (the swatches came out as blank
    // 300x150 boxes with newer dash versions)
    legend: function (layers, items, sel, data, blind) {
      const h = blind ? "" : legendHtml(layers, items, sel, data);
      const el = document.getElementById("legend");
      if (el) el.innerHTML = h ? `<p>${h}</p>` : "";
      return h;
    },
    highlightRow: function (active, base, rows) {
      // team colors (red home, blue away) on team names, plus a mark on the clicked row (a DataTable keeps no selection of its own)
      base = base || [];
      if (!active || !rows || !rows[active.row]) return base;
      return base.concat([{if: {filter_query: `{id} = "${rows[active.row].id}"`}, backgroundColor: "rgba(31,42,36,0.07)",
                           fontWeight: 600}]);
    },
    render: function (data, k, layers, items, vlayers, sel, expanded, alpha, fill, blind) {
      if (!data || !data.frames || !data.frames.length) {
        return [emptyFigure(), benTable(null), "", "Pick a play from the list, or go to a moment by its match clock."];
      }
      k = Math.max(0, Math.min(k || 0, data.frames.length - 1));
      // blind review: only the players, the ball and the movement's path; nothing the model decided
      const shown = blind ? (items || []).filter(x => ["attackers", "defenders", "ball", "path"].includes(x))
                          : (layers || []).concat(items || [], vlayers || []);
      const f = data.frames[k], g = data.grid, L = new Set(shown);
      const traces = [], anns = [], shapes = pitchShapes();

      const A = alpha == null ? 0.7 : alpha, F = (fill || []).includes("fill");
      const TC = teamCols(data);
      // the runner shown: the best projected runner by default, or the one selected (a star, a player or a name)
      const topB = (f.bens || [])[0];
      const picked = sel !== null && sel !== undefined
        ? [...(f.bens || []), ...(f.pockets || []).map(b => Object.assign({other: true}, b))].find(b => b.pid === sel) : null;
      const chosen = picked || topB;
      window._spaceSel = {sel: sel ?? null, exp: expanded ?? null, top: topB ? topB.pid : null};
      if (L.has("pc") && f.pc) traces.push(...controlContours(f.pc, g, A, false, TC.att, TC.dfn));   // lines only: a fill tints the whole pitch
      if (L.has("designed") && f.designed) traces.push(contour(f.designed, g, C.designed, [0.1, 0.15], A, F));
      const AREA = {total: 0, byPocket: {}, of: () => undefined};   // m² inside the contours (see below)
      if (L.has("created")) {
        // with usable space available: strong lines = space a teammate can use, faint = opened but nobody gets there
        if (data.has_usable === undefined) data.has_usable = data.frames.some(fr => fr.usable);
        // every space contour shares the suggestion's color: the attacking team's color when the best pass into the
        // space is open, fading toward gray as it gets contested (same scale as the arrow)
        // the contours always keep the default look (each pocket in the color of its best pass, the star's pocket in the
        // best runner's); selecting another runner only changes what hovering over the space says
        const top = topB;
        const uCol = rgbOf(top ? suggestColor(top, TC.att) : TC.att);
        const Au = A * passFade(top);                       // fainter when the pass into the space is unlikely
        // each pocket of opened space is drawn in the color of the best pass into it (review set 8): the team's
        // color fading to gray as the pass gets harder, fainter when it is unlikely, and very thin dashed lines with
        // little free room. Space outside the pockets takes the main suggestion's style.
        const styleOf = q => {
          const pseudo = {risk: {p_success: q.p}, contested: false};
          const tight = !!(q.tight || q.rare);           // too tight to receive, or a pass players rarely try
          return {col: rgbOf(suggestColor(pseudo, TC.att)), fade: passFade(pseudo), dash: tight ? "dash" : undefined,
                  wk: tight ? 0.35 : 1};
        };
        const topQ = top && top.risk ? {p: top.risk.p_success, tight: !!(top.risk.tight || top.risk.rare)}
                                     : {p: undefined, tight: false};
        const base = top ? {col: uCol, fade: passFade(top), dash: topQ.tight ? "dash" : undefined,
                            wk: topQ.tight ? 0.35 : 1} : {col: uCol, fade: 1, dash: undefined, wk: 1};
        // a selected runner colors all the space with his pass; by default each pocket shows its own best pass, and the
        // pocket holding the star always shows the star's runner
        const pq = f.pocket_q || [], po = f.pocket_of || "";
        const pocketAt = (x, y) => {
          if (!po.length) return 0;
          const ix = Math.min(g.nx - 1, Math.max(0, Math.floor((x + 52.5) / (105 / g.nx))));
          const iy = Math.min(g.ny - 1, Math.max(0, Math.floor((y + 34) / (68 / g.ny))));
          return po.charCodeAt(iy * g.nx + ix) - 48;
        };
        const kStar = top ? pocketAt(top.x1, top.y1) : 0;
        const qPocket = (q, n) => (n + 1 === kStar ? qOf(top) : q);
        const only = (arr, k) => arr.map((v, c) => ((po.charCodeAt(c) - 48) === k ? v : 0));
        const draw = (st, created, usable) => {
          const a = A * st.fade;
          if (data.has_usable) {
            if (created) traces.push(contour(created, g, st.col, [0.08, 0.14], 0.45 * a, F, 1 * st.wk, 1, 1, st.dash));
            if (usable) traces.push(contour(usable, g, st.col, [0.08, 0.14], a, F, 2 * st.wk, 0.75, 1.45, st.dash));
          } else if (created) {
            traces.push(contour(created, g, st.col, [0.08, 0.14], a, F, 1.8 * st.wk, 1, 1, st.dash));
          }
        };
        if (pq.length && po.length) {
          draw(base, f.created && only(f.created, 0), f.usable && only(f.usable, 0));
          pq.forEach((q, n) => draw(styleOf(qPocket(q, n)), f.created && only(f.created, n + 1), f.usable && only(f.usable, n + 1)));
        } else {
          draw(base, f.created, f.usable);
        }
        // hover over a pocket: what passing into it is worth (invisible hover targets over the space itself)
        const area = data.has_usable ? (f.usable || f.created) : f.created;
        if (area) {                                         // the area inside the outermost contour, per pocket
          const cellA = (105 / g.nx) * (68 / g.ny);
          for (let cc = 0; cc < area.length; cc++) if (area[cc] / 100 >= 0.08) {
            const k = po.length ? po.charCodeAt(cc) - 48 : 0;
            AREA.total += cellA; AREA.byPocket[k] = (AREA.byPocket[k] || 0) + cellA;
          }
          AREA.of = (x, y) => {
            const ix = Math.min(g.nx - 1, Math.max(0, Math.floor((x + 52.5) / (105 / g.nx))));
            const iy = Math.min(g.ny - 1, Math.max(0, Math.floor((y + 34) / (68 / g.ny))));
            const k = po.length ? po.charCodeAt(iy * g.nx + ix) - 48 : 0;
            return Math.round(k > 0 ? (AREA.byPocket[k] || 0) : AREA.total);
          };
        }
        // a selected runner: the whole space describes his pass; otherwise each pocket its own
        const tips = picked ? [{k: -1, q: qOf(picked)}]
          : pq.length ? pq.map((q, n) => ({k: n + 1, q: qPocket(q, n)})) : (top ? [{k: -1, q: qOf(top)}] : []);
        for (const {k, q} of tips) {
          if (!area) break;
          const xs = [], ys = [];
          for (let r = 0; r < g.ny; r++) for (let c = 0; c < g.nx; c++) {
            const cc = r * g.nx + c;
            if (area[cc] / 100 >= 0.08 && (k < 0 || (po.charCodeAt(cc) - 48) === k)) { xs.push(g.xs[c]); ys.push(g.ys[r]); }
          }
          if (!xs.length) continue;
          const st = q.p !== undefined ? styleOf(q) : base;
          traces.push({type: "scatter", mode: "markers", x: xs, y: ys, hoverinfo: "text", showlegend: false,
                       hovertext: hoverLines(q), customdata: xs.map(() => ["space"]),
                       hoverlabel: {bgcolor: "white", bordercolor: `rgb(${st.col})`, font: {color: "#222", size: 12}},
                       marker: {size: 9, opacity: 0, color: `rgb(${st.col})`}});
        }
      }
      if (L.has("prime") && f.prime) traces.push(contour(f.prime, g, C.prime, [0.15, 0.2], A, F, 1.8));

      // the movement's path so far
      // team plays: every mover's path so far
      if (L.has("path") && data.paths) {
        for (const p of data.paths) {
          if (k < p.a_pos) continue;
          const n = Math.min(k, p.e_pos) - p.a_pos + 1;
          const seg = p.path.slice(0, Math.max(n, 0));
          traces.push({type: "scatter", mode: "lines", x: seg.map(q => q[0]), y: seg.map(q => q[1]), hoverinfo: "skip",
                       line: {color: p.kind === "carry" ? "#e07a1f" : TC.att, width: 2.6,
                              dash: p.kind === "carry" ? "solid" : "dot"}});
        }
      }
      if (L.has("path") && data.runner_path && data.runner_path.length && k >= data.a_pos) {
        const n = Math.min(k, data.e_pos) - data.a_pos + 1;
        const p = data.runner_path.slice(0, Math.max(n, 0));
        traces.push({type: "scatter", mode: "lines", x: p.map(q => q[0]), y: p.map(q => q[1]), hoverinfo: "skip",
                     line: {color: data.movement === "carry" ? "#e07a1f" : TC.att, width: 3,
                            dash: data.movement === "carry" ? "solid" : "dot"}});
      }
      // faint lines from each mover to the defenders he is pulling
      if (L.has("links") && f.drag) {
        const at = {};
        for (const p of f.players) at[p[0]] = p;
        for (const d of f.drag) {
          const m = at[d[5]];
          // only while a considered mover is actively pulling him (2026-12-10, Ben): no line to the player on the
          // ball, and none when he didn't track back or nobody nearby explains it; the line goes when the pull stops
          if (!m || d[6] !== "pulled") continue;
          traces.push({type: "scatter", mode: "lines", x: [m[2], d[2]], y: [m[3], d[3]], hoverinfo: "skip",
                       line: {color: `rgba(${rgbOf(TC.att)},0.45)`, width: 1.3, dash: "dot"}});
        }
      }
      if (L.has("drag") && f.drag) {
        for (const d of f.drag) {
          const who = data.names[d[4]] || "This defender";
          const by = d[6] === "left" ? " (didn't track back: his spot moved away from him, nobody pulled him)"
                   : d[6] === "none" ? " (no mover nearby explains it)"
                   : d[6] === "ball" && data.names[d[5]] ? ` (drawn to the ball: pressing ${data.names[d[5]]})`
                   : d[5] && data.names[d[5]] ? ` (pulled by ${data.names[d[5]]})` : "";
          // faint solid line from where he would have been to where he is
          traces.push({type: "scatter", mode: "lines", x: [d[0], d[2]], y: [d[1], d[3]], hoverinfo: "skip",
                       line: {color: `rgba(${rgbOf(TC.dfn)},0.35)`, width: 1.5}});
          traces.push({type: "scatter", mode: "markers", x: [d[0]], y: [d[1]], hoverinfo: "text",
                       customdata: [d[4]],
                       hovertext: `${who}, ${data.roles[d[4]] || ""}: where he would have been${by}`,
                       marker: {size: 13, color: "rgba(0,0,0,0)", line: {color: TC.dfn, width: 2.2}}});
        }
      }
      if (L.has("cover") && f.cover) {
        const [x, y, r, v] = f.cover;
        const col = {clear: C.ben, overload: "#7a5cc4", covered: "#8a8f8b"}[v];
        shapes.push({type: "circle", x0: x - r, x1: x + r, y0: y - r, y1: y + r, line: {color: col, width: 2, dash: "dot"}});
      }
      if (L.has("expected") && f.exp) {
        traces.push({type: "scatter", mode: "markers", x: f.exp.map(e => e[1]), y: f.exp.map(e => e[2]),
                     hoverinfo: "skip", marker: {size: 8, color: "rgba(0,0,0,0)", line: {color: TC.dfn, width: 1.2}}});
      }
      const shownBens = picked && !picked.other ? [picked, ...(f.bens || []).filter(b => b.pid !== picked.pid)] : (f.bens || []);
      if (L.has("bens") && f.bens) {
        shownBens.forEach((b, n) => {
          if (picked && picked.other && n === 0 && !L.has("bens_all")) return;   // a selected other-pocket runner leads
          // by default only the best suggestion; "Show every suggested run" adds the others
          if (n > 0 && !L.has("bens_all")) return;
          if (n > 2 || (n > 0 && b.share < 0.15)) return;
          const w = n === 0 ? 1.8 : 1.2;
          // contested: a defender is likely there first or the spot isn't free yet; same arrow, dotted, hollow star
          const col = suggestColor(b, TC.att);
          if (n === 0) shapes.push({type: "circle", x0: b.x0 - 2.3, x1: b.x0 + 2.3, y0: b.y0 - 2.3, y1: b.y0 + 2.3,
                                    line: {color: col, width: 2.2}});       // ring around the suggested player
          traces.push({type: "scatter", mode: "lines", x: [b.x0, b.x1], y: [b.y0, b.y1], hoverinfo: "skip",
                       line: {color: col, width: w, dash: b.contested ? "dot" : "dash"}, opacity: n === 0 ? 1 : 0.75});
          anns.push(arrowAnn(b.x0, b.y0, b.x1, b.y1, col, w));
          traces.push({type: "scatter", mode: "markers", x: [b.x1], y: [b.y1], hoverinfo: "text",
                       customdata: [["star", b.pid]],
                       hovertext: hoverLines(qOf(b)),
                       marker: {symbol: b.contested ? "star-open" : "star", size: n === 0 ? 15 : 11, color: col,
                                line: {color: b.contested ? col : "white", width: b.contested ? 2 : 1}}});
        });
      }
      if (L.has("bens") && f.pockets) {
        // another separate pocket of opened space: its best runner, thinner arrow and smaller star
        f.pockets.forEach(b => {
          const col = suggestColor(b, TC.att);
          shapes.push({type: "circle", x0: b.x0 - 2, x1: b.x0 + 2, y0: b.y0 - 2, y1: b.y0 + 2,
                       line: {color: col, width: 1.6, dash: "dot"}});
          traces.push({type: "scatter", mode: "lines", x: [b.x0, b.x1], y: [b.y0, b.y1], hoverinfo: "skip",
                       line: {color: col, width: 1.3, dash: b.contested ? "dot" : "dash"}, opacity: 0.9});
          anns.push(arrowAnn(b.x0, b.y0, b.x1, b.y1, col, 1.3));
          traces.push({type: "scatter", mode: "markers", x: [b.x1], y: [b.y1], hoverinfo: "text",
                       customdata: [["star", b.pid]],
                       hovertext: hoverLines(qOf(b)),
                       marker: {symbol: b.contested ? "star-open" : "star", size: 12, color: col,
                                line: {color: b.contested ? col : "white", width: b.contested ? 2 : 1}}});
        });
      }
      // known examples: SkillCorner's own run (start -> end) and its passing options
      if (L.has("sk_run") && data.sk_run && k >= data.sk_run.pos) {
        const r = data.sk_run;
        traces.push({type: "scatter", mode: "lines+markers", x: [r.x0, r.x1], y: [r.y0, r.y1], hoverinfo: "text",
                     hovertext: r.label, line: {color: "rgba(60,60,60,0.75)", width: 2.5, dash: "dot"},
                     marker: {size: [7, 0], color: "rgba(60,60,60,0.75)"}});
        anns.push(arrowAnn(r.x0, r.y0, r.x1, r.y1, "rgba(60,60,60,0.75)", 2));
      }
      if (L.has("sk_options") && f.opts && f.opts.length) {
        const os = f.players.filter(p => f.opts.includes(p[0]));
        traces.push({type: "scatter", mode: "markers", x: os.map(p => p[2]), y: os.map(p => p[3]), hoverinfo: "text",
                     hovertext: os.map(p => `${data.names[p[0]] || p[0]}: SkillCorner passing option`),
                     marker: {symbol: "diamond-open", size: 30, color: "#d08a00", line: {width: 2.5}}});
      }
      if (f.pass) {
        traces.push({type: "scatter", mode: "markers", x: [f.pass[0]], y: [f.pass[1]], hoverinfo: "text",
                     hovertext: "where the ball went", marker: {symbol: "x", size: 15, color: C.ink}});
      }

      // players last, so they sit on top and are easy to click
      // hover any attacker with at least 5% of the usable space to see his share
      const shareOf = {};
      if (!blind) for (const b of (f.bens || [])) if (b.share >= 0.05) shareOf[b.pid] = b;
      for (const side of ["a", "d"]) {
        if (!L.has(side === "a" ? "attackers" : "defenders")) continue;
        const ps = f.players.filter(p => p[1] === side);
        traces.push({type: "scatter", mode: "markers+text", x: ps.map(p => p[2]), y: ps.map(p => p[3]),
                     text: ps.map(p => p[4]),
                     textfont: {color: side === "a" ? TC.attText : TC.dfnText, size: 10, family: "Barlow Semi Condensed"},
                     customdata: ps.map(p => p[0]), hoverinfo: "text",
                     hovertext: ps.map(p => {
                       const b = shareOf[p[0]];
                       return `${data.names[p[0]] || p[0]}, ${data.roles[p[0]] || ""}, ${p[5]} m/s` +
                              (b ? `<br><b>${pct1(b.share)} of the usable space</b>` +
                                   ` · ${b.t.toFixed(1)} s to his best spot` : "");
                     }),
                     marker: {size: 19, color: side === "a" ? TC.att : TC.dfn, line: {color: "white", width: 1.5}}});
      }
      if (f.movers && f.movers.length && L.has("attackers")) {
        const ms = f.players.filter(p => f.movers.includes(p[0]));
        traces.push({type: "scatter", mode: "markers", x: ms.map(p => p[2]), y: ms.map(p => p[3]), hoverinfo: "skip",
                     marker: {size: 32, color: "rgba(0,0,0,0)", line: {color: C.ink, width: 2.5}}});
      }
      if (f.runner && L.has("attackers")) {
        traces.push({type: "scatter", mode: "markers", x: [f.runner[0]], y: [f.runner[1]], hoverinfo: "skip",
                     marker: {size: 32, color: "rgba(0,0,0,0)", line: {color: C.ink, width: 2.5}}});
      }
      const me = sel ? f.players.find(p => p[0] === sel) : null;
      if (me) {
        traces.push({type: "scatter", mode: "markers", x: [me[2]], y: [me[3]], hoverinfo: "skip",
                     marker: {size: 34, color: "rgba(0,0,0,0)", line: {color: C.ink, width: 2, dash: "dot"}}});
      }
      if (L.has("ball")) {
        traces.push({type: "scatter", mode: "markers", x: [f.ball[0]], y: [f.ball[1]], hoverinfo: "skip",
                     marker: {size: 10, color: "white", line: {color: C.ink, width: 2}}});
      }

      // who-should-go-where table (fixed size) and the selected player's card
      const table = benTable(f.bens, f, data, chosen, expanded, AREA.of);
      let card = "Click a player on the pitch to follow him.";
      if (me) {
        const nm = data.names[me[0]] || me[0];
        card = `**${nm}**, ${data.roles[me[0]] || ""}, moving at ${me[5]} m/s`;
        if (me[1] === "a") {
          const b = (f.bens || []).find(x => x.pid === me[0]);
          if (b) card += `\n\nIn the opened space he has ${pct1(b.share)} of the usable room, ` +
                         `${b.t.toFixed(1)} s from his best spot.`;
        } else {
          const e = (f.exp || []).find(x => x[0] === me[0]);
          if (e) {
            const d = Math.hypot(e[1] - me[2], e[2] - me[3]);
            card += `\n\nHe is ${d.toFixed(1)} m from where a defender in his role usually stands with the ball here.`;
          }
        }
      }
      if (blind) return [{data: traces, layout: baseLayout(shapes, anns)},
                         "*The model is hidden. Answer the blind questions, then reveal it.*", f.clockf || f.clock, ""];
      return [{data: traces, layout: baseLayout(shapes, anns)}, table, `${f.clock}   ${f.stage}`, card];
    },

    // why a play has no (or only faint) contours; hidden in blind review until the model is revealed
    notice: function (data, blind) {
      const hide = {display: "none"};
      if (!data || !data.notice || blind) return ["", hide];
      return [data.notice, {}];
    },
    timeline: function (data, blind) {
      if (!data || !data.frames) return [1, {}, "", "Pick a play from the list", {}];
      const marks = {};
      // blind review: only the start of the movement is marked (peak, prime and pass would give the model away)
      for (const [k, lab] of Object.entries(data.marks || {}))
        if (!blind) marks[k] = {label: lab};
        else if (String(lab).includes("start")) marks[k] = {label: "start"};
      const col = data.colors && data.colors.att;                 // the team on the ball, in its color
      const title = blind ? String(data.title || "").split(" (")[0] : data.title;   // no run-type label while blind
      const mid = data.key && data.key.match;                    // the game id, small and gray, after the title
      const withId = mid ? [title, {namespace: "dash_html_components", type: "Span",
                                    props: {className: "match-id", children: `  ${mid}`}}] : title;
      const sumEl = document.getElementById("summary");   // HTML table, written straight into the page
      if (sumEl) sumEl.innerHTML = blind ? "" : mdLite(data.summary || "");
      return [data.frames.length - 1, marks, blind ? "" : data.summary, withId, col ? {color: col} : {}];
    },

    clockff: function (value, data) {
      const f = data && data.frames && data.frames[value || 0];
      return f && f.clockf ? f.clockf : "";
    },

    move: function (data, tick, back, fwd, jz, js, jp, jr, jc, value, max) {
      const trig = (window.dash_clientside.callback_context.triggered[0] || {}).prop_id || "";
      if (!data) return 0;
      value = value || 0;
      // open each play at the start of its window; "go to a moment" opens at the typed clock, with the timeline
      // reaching back before it
      if (trig.startsWith("playdata")) return data.kind === "free" && data.start ? data.start : 0;
      if (trig.startsWith("tick")) return value >= max ? 0 : value + 1;
      if (trig.startsWith("back")) return Math.max(0, value - 1);
      if (trig.startsWith("fwd")) return Math.min(max, value + 1);
      if (trig.startsWith("j-zero")) return 0;                // first frame of the window
      const want = {"j-start": "start", "j-peak": "peak", "j-prime": "prime", "j-pass": "pass"}[trig.split(".")[0]];
      if (want) {
        for (const [k, lab] of Object.entries(data.marks || {})) {
          if (lab.split(" / ").includes(want)) return parseInt(k, 10);
        }
      }
      return value;
    },

    playpause: function (n, speed, disabled) {
      const trig = (window.dash_clientside.callback_context.triggered[0] || {}).prop_id || "";
      if (trig.startsWith("play.")) disabled = !disabled;
      return [disabled, disabled ? "Play" : "Pause", speed];
    },

    select: function (click, current, expanded, data, k) {
      // a star: that runner (his details open); the space: back to the best projected runner (his details open);
      // a player: select him (again: back to the default)
      const nu = window.dash_clientside.no_update;
      const pt = click && click.points && click.points[0];
      if (!pt || pt.customdata === undefined || pt.customdata === null) return [nu, nu];
      const f = data && data.frames && data.frames[Math.max(0, Math.min(k || 0, data.frames.length - 1))];
      const topPid = f && f.bens && f.bens[0] ? f.bens[0].pid : null;
      if (Array.isArray(pt.customdata) && pt.customdata[0] === "space") return [null, topPid];
      if (Array.isArray(pt.customdata) && pt.customdata[0] === "star") {
        const pid = pt.customdata[1];
        return [pid === topPid ? null : pid, pid];
      }
      const pid = Array.isArray(pt.customdata) ? pt.customdata[0] : pt.customdata;
      if (current === pid) return [null, null];
      const hasBen = f && [...(f.bens || []), ...(f.pockets || [])].some(b => b.pid === pid);
      return [pid, hasBen ? pid : expanded ?? null];
    },

  }
});
