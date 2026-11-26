// Passer and runner views (used by app/dashboard_passer.py; harmless for app/dashboard.py, which never calls them).
// Uses the helpers in space.js (C, zgrid, heat, ramp, pitchShapes, baseLayout, arrowAnn), which load with it.

const V = {
  value: "18,110,98",      // contour lines
  threat: "120,86,170",    // shading
  veil: "250,252,249",     // fade over what the ball can't reach
  levels: {start: 0.03, end: 1, size: 0.05}
};

function cellOf(g, x, y) {
  const dx = g.xs[1] - g.xs[0], dy = g.ys[1] - g.ys[0];
  const c = Math.max(0, Math.min(g.nx - 1, Math.floor((x - (g.xs[0] - dx / 2)) / dx)));
  const r = Math.max(0, Math.min(g.ny - 1, Math.floor((y - (g.ys[0] - dy / 2)) / dy)));
  return r * g.nx + c;
}

// value, threat and feasibility (0-1) for every cell, from the passer at `origin`
function viewMaps(data, f) {
  const g = data.grid, n = g.nx * g.ny, vg = data.vgrid, pc = f.pc, fe = f.feas;
  const v0 = vg[cellOf(g, f.psr[1], f.psr[2])] / 100;
  const value = new Array(n), threat = new Array(n), feas = new Array(n);
  let best = -1, bestK = 0;
  for (let k = 0; k < n; k++) {
    const t = vg[k] / 100, fz = fe[k] / 100, ctl = pc ? pc[k] / 100 : 1;
    value[k] = t * fz * ctl;
    threat[k] = Math.max(0, t - v0);
    feas[k] = fz;
    if (value[k] > best) { best = value[k]; bestK = k; }
  }
  return {value, threat, feas, v0, best, bestK};
}

function grid2d(arr, g, f) {
  const z = [];
  for (let r = 0; r < g.ny; r++) {
    const row = new Array(g.nx);
    for (let c = 0; c < g.nx; c++) row[c] = f(arr[r * g.nx + c]);
    z.push(row);
  }
  return z;
}

function mapTraces(data, M, Ls) {
  const g = data.grid, t = [];
  if (Ls.has("threat")) {
    // square root so the build-up areas aren't invisible next to the box
    t.push({type: "heatmap", x: g.xs, y: g.ys, z: grid2d(M.threat, g, v => Math.sqrt(v)),
            zmin: 0, zmax: 1, colorscale: [[0, `rgba(${V.threat},0)`], [0.15, `rgba(${V.threat},0.08)`],
                                           [1, `rgba(${V.threat},0.5)`]],
            showscale: false, hoverinfo: "skip", zsmooth: "best"});
  }
  if (Ls.has("feas")) {
    t.push({type: "heatmap", x: g.xs, y: g.ys, z: grid2d(M.feas, g, v => 1 - v), zmin: 0, zmax: 1,
            colorscale: [[0, `rgba(${V.veil},0)`], [0.5, `rgba(${V.veil},0.35)`], [1, `rgba(${V.veil},0.85)`]],
            showscale: false, hoverinfo: "skip", zsmooth: "best"});
  }
  if (Ls.has("value")) {
    t.push({type: "contour", x: g.xs, y: g.ys, z: grid2d(M.value, g, v => v), autocontour: false,
            contours: Object.assign({coloring: "lines", showlabels: false}, V.levels),
            colorscale: [[0, `rgba(${V.value},0.35)`], [0.4, `rgba(${V.value},0.8)`], [1, `rgb(${V.value})`]],
            zmin: 0, zmax: 0.5, line: {width: 1.6, smoothing: 1.1}, showscale: false,
            hovertemplate: "pass value %{z:.2f}<extra></extra>"});
  }
  return t;
}

function playerTraces(data, f, ringIds) {
  const t = [];
  for (const side of ["a", "d"]) {
    const ps = f.players.filter(p => p[1] === side);
    t.push({type: "scatter", mode: "markers+text", x: ps.map(p => p[2]), y: ps.map(p => p[3]),
            text: ps.map(p => p[4]), textfont: {color: "white", size: 9, family: "Barlow Semi Condensed"},
            hoverinfo: "text", hovertext: ps.map(p => `${data.names[p[0]] || p[0]}, ${data.roles[p[0]] || ""}`),
            marker: {size: 15, color: side === "a" ? C.att : C.def, line: {color: "white", width: 1.2}}});
  }
  for (const [pid, color] of ringIds) {
    const p = f.players.find(q => q[0] === pid);
    if (p) t.push({type: "scatter", mode: "markers", x: [p[2]], y: [p[3]], hoverinfo: "skip",
                   marker: {size: 27, color: "rgba(0,0,0,0)", line: {color: color, width: 2.6}}});
  }
  if (f.ball) t.push({type: "scatter", mode: "markers", x: [f.ball[0]], y: [f.ball[1]], hoverinfo: "skip",
                      marker: {size: 8, color: "white", line: {color: C.ink, width: 1.5}}});
  return t;
}

function viewLayout(anns, centre, cx, cy, hx, hy) {
  const L = baseLayout(pitchShapes(), anns);
  delete L.uirevision;                        // the window moves every frame
  L.plot_bgcolor = "#dde4da";                 // off the pitch, so the slid-away area reads as outside the lines
  if (centre) {
    L.xaxis.range = [cx - hx, cx + hx];
    L.yaxis.range = [cy - hy, cy + hy];
  }
  return L;
}

function emptyView(msg) {
  const L = baseLayout(pitchShapes(), [{x: 0, y: 0, xref: "x", yref: "y", showarrow: false, text: msg,
                                        font: {size: 13, color: C.ink}, bgcolor: "rgba(255,255,255,0.85)", borderpad: 6}]);
  delete L.uirevision;
  return {data: [], layout: L};
}

function pct(v) { return `${Math.round(v * 100)}%`; }

// the green-star runner at frame k, or the last one shown before it in this play (within 3 s)
function runnerAt(data, k) {
  for (let j = k; j >= 0 && k - j <= 30; j--) {
    const b = data.frames[j].bens;
    if (b && b.length) return {ben: b[0], held: j !== k};
  }
  return null;
}

window.dash_clientside = Object.assign({}, window.dash_clientside, {
  passer: {
    views: function (data, k, frameMode, layers) {
      const none = emptyView("Pick a play from the list");
      if (!data || !data.frames || !data.frames.length || !data.vgrid) {
        return [none, "Passer view", "", none, "Runner view", ""];
      }
      k = Math.max(0, Math.min(k || 0, data.frames.length - 1));
      const f = data.frames[k], g = data.grid, Ls = new Set(layers || []), centre = frameMode !== "full";
      const nm = id => data.names[id] || String(id);

      // ---------------- passer ----------------
      let pFig, pTitle = "Passer view", pRead = "", M = null;
      if (!f.psr || !f.feas) {
        pFig = emptyView("Nobody on the ball for this team right now");
        pRead = "The passer view returns when a player of the attacking team has the ball.";
      } else {
        const [pid, px, py, holding] = f.psr;
        M = viewMaps(data, f);
        const bx = g.xs[M.bestK % g.nx], by = g.ys[Math.floor(M.bestK / g.nx)];
        const anns = [];
        const traces = mapTraces(data, M, Ls);
        if (M.best > V.levels.start) {
          anns.push(arrowAnn(px, py, bx, by, `rgb(${V.value})`, 2));
          traces.push({type: "scatter", mode: "markers", x: [bx], y: [by], hoverinfo: "text",
                       hovertext: `best pass: value ${M.best.toFixed(2)}`,
                       marker: {symbol: "diamond", size: 13, color: `rgb(${V.value})`, line: {color: "white", width: 1}}});
        }
        pFig = {data: traces.concat(playerTraces(data, f, [[pid, C.ink]])),
                layout: viewLayout(anns, centre, px, py, 32, 21)};
        pTitle = `Passer view: ${nm(pid)}` + (holding ? " (ball travelling)" : "");
        const kb = M.bestK, dist = Math.hypot(bx - px, by - py);
        pRead = M.best > V.levels.start
          ? `**Best pass:** ${dist.toFixed(0)} m ${bx >= px ? "forward" : "back"}, value ${M.best.toFixed(2)}  \n` +
            `Ball gets there safely ${pct(M.feas[kb])} · team control ${pct((f.pc ? f.pc[kb] : 100) / 100)} · ` +
            `threat ${(data.vgrid[kb] / 100).toFixed(2)} (here ${M.v0.toFixed(2)})`
          : "No pass worth much at this moment.";
      }

      // ---------------- runner (green star) ----------------
      let rFig, rTitle = "Runner view", rRead = "";
      const R = runnerAt(data, k);
      if (!R) {
        rFig = emptyView(data.kind === "free" ? "No green-star runner in free exploration"
                                              : "No green-star runner at this moment");
        rRead = "This panel follows the player who gets the green star in the main view.";
      } else if (!M) {
        rFig = emptyView("Waiting for a passer");
        rTitle = `Runner view: ${R.ben.name}`;
      } else {
        const b = R.ben, me = f.players.find(p => p[0] === b.pid);
        const cx = me ? me[2] : b.x0, cy = me ? me[3] : b.y0;
        const traces = mapTraces(data, M, Ls), anns = [arrowAnn(cx, cy, b.x1, b.y1, C.ben, 2.5)];
        traces.push({type: "scatter", mode: "markers", x: [b.x1], y: [b.y1], hoverinfo: "text",
                     hovertext: `${b.name}: best spot`,
                     marker: {symbol: "star", size: 18, color: C.ben, line: {color: "white", width: 1}}});
        rFig = {data: traces.concat(playerTraces(data, f, [[b.pid, C.ben], [f.psr[0], C.ink]])),
                layout: viewLayout(anns, centre, cx, cy, 24, 16)};
        rTitle = `Runner view: ${b.name}` + (R.held ? " (last suggestion)" : "");
        const kt = cellOf(g, b.x1, b.y1);
        rRead = `**At his spot:** pass value ${M.value[kt].toFixed(2)} · ball gets there safely ${pct(M.feas[kt])} · ` +
                `threat ${(data.vgrid[kt] / 100).toFixed(2)}  \n` +
                `He needs ${b.t.toFixed(1)} s and gets there first ${pct(b.first)} · ${pct(b.share)} of the usable space`;
      }
      return [pFig, pTitle, pRead, rFig, rTitle, rRead];
    }
  }
});
