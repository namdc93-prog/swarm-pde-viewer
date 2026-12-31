// Homework 2: neural-network solutions beside the numerical one. Written by Claude (AI).
// The numerical solution is computed here by solver.js; the networks were trained offline
// (PyTorch) and are read from solution files.
//
// Solution file (JSON):
//   { "solver": name, "x": [cell centres], "t": [times], "rho": [time][cell], "s": [time][cell],
//     optional: "t_train_max", "data_points", "seed", "case" }
// Scaled variables, on the fixed case below.

(function () {
  const CASE = { shape: "groups", r: 1, mean: 0.3, L: 30, N: 160 };
  const T_END = 60;
  const T_TRAIN = 50;
  const DIFF_MAX = 0.3;     // same colour scale of the difference for every solver
  const BUILT_IN = [
    { file: "solutions/mlp_surface_fitting.json", color: "--series-1" },
    { file: "solutions/pinn_physics_only.json", color: "--series-2" },
    { file: "solutions/pinn_data_physics.json", color: "--series-3" },
    { file: "solutions/mlp_surface_fitting_200.json", color: "--ink-2" },
  ];

  const FISH = 60;          // fish in a tank that holds the right number of animals
  const EMPTY = 0.02;       // below this density the water counts as empty (as for the fish above)

  let solvers = [];         // { name, color, t, rho, num, err, about }
  let started = false;
  let tankRows = [];        // where each tank was drawn, for clicking
  let current = 0;
  let timer = null;

  // ---------- data --------------------------------------------------------------------------

  const cache = new Map();

  function numericalAt(times) {
    const key = times.join(",");
    if (!cache.has(key)) {
      const sim = makeSimulation(initialDensity(CASE.shape, CASE.N, CASE.L, CASE.mean), CASE.L, CASE.r);
      cache.set(key, times.map((t) => {
        sim.advanceTo(t);
        return sim.snapshot().rho;
      }));
    }
    return cache.get(key);
  }

  function problemWith(d) {
    const dx = CASE.L / CASE.N;
    if (!d || !Array.isArray(d.x) || !Array.isArray(d.t) || !Array.isArray(d.rho)) return "it has no x, t and rho lists";
    if (d.x.length !== CASE.N || d.x.some((v, i) => !(Math.abs(v - (i + 0.5) * dx) < 1e-3))) return "its x grid is not the 160 cells on L = 30";
    if (!d.t.length || d.t.some((v, i) => !(v >= 0 && v <= T_END && (i === 0 || v > d.t[i - 1])))) return "its times are not increasing within 0 to 60";
    if (d.rho.length !== d.t.length || d.rho.some((row) => !Array.isArray(row) || row.length !== CASE.N || !row.every(Number.isFinite))) return "rho does not match x and t";
    return null;
  }

  // relative L2 error of rho over the frames picked by `keep`
  function relativeError(s, keep) {
    let up = 0;
    let down = 0;
    s.t.forEach((t, k) => {
      if (!keep(t)) return;
      for (let i = 0; i < CASE.N; i++) {
        up += (s.rho[k][i] - s.num[k][i]) ** 2;
        down += s.num[k][i] ** 2;
      }
    });
    return down ? Math.sqrt(up / down) : null;
  }

  function makeSolver(d, color, name) {
    const s = { name, color, t: d.t, rho: d.rho, num: numericalAt(d.t) };
    s.err = d.t.map((t) => relativeError(s, (v) => v === t));
    const points = d.data_points === 0 ? "no data points (equation only)"
      : d.data_points ? `${d.data_points} data points` : "";
    s.about = [points, d.seed !== undefined ? `seed ${d.seed}` : ""].filter(Boolean).join(", ");
    return s;
  }

  // ---------- drawing -----------------------------------------------------------------------

  function mix(lo, hi, f) {
    const hex = (c) => [1, 3, 5].map((k) => parseInt(c.slice(k, k + 2), 16));
    const a = hex(css(lo));
    const b = hex(css(hi));
    return a.map((v, i) => Math.round(v + (b[i] - v) * f));
  }

  function nearest(times, t) {
    let best = 0;
    times.forEach((v, k) => { if (Math.abs(v - t) < Math.abs(times[best] - t)) best = k; });
    return best;
  }

  // position across, time downward; `value(k, i)` is drawn with `color(value)`
  function drawMap(id, s, value, color) {
    const canvas = $(id);
    const { g, box } = setupCanvas(canvas);
    if (!canvas.clientWidth) return;
    box.left = 44;
    const rows = 240;
    const image = new ImageData(CASE.N, rows);
    for (let row = 0; row < rows; row++) {
      const k = nearest(s.t, (T_END * (row + 0.5)) / rows);
      for (let i = 0; i < CASE.N; i++) {
        const c = color(value(k, i));
        image.data.set([c[0], c[1], c[2], 255], 4 * (row * CASE.N + i));
      }
    }
    const off = document.createElement("canvas");
    off.width = CASE.N;
    off.height = rows;
    off.getContext("2d").putImageData(image, 0, 0);
    const { Y } = axes(g, box, [0, CASE.L], [0, T_END], "position x", "time t, downward", true);
    g.imageSmoothingEnabled = false;
    g.drawImage(off, box.left, box.top, box.right - box.left, box.bottom - box.top);

    // the held-out window and the time shown below
    g.strokeStyle = css("--ink");
    g.lineWidth = 1.5;
    g.setLineDash([6, 4]);
    g.beginPath();
    g.moveTo(box.left, Y(T_TRAIN));
    g.lineTo(box.right, Y(T_TRAIN));
    g.stroke();
    g.setLineDash([]);
    g.fillStyle = css("--ink");
    g.textAlign = "right";
    g.textBaseline = "top";
    g.fillText("held out", box.right - 4, Y(T_TRAIN) + 3);
    const now = s.t[Number($("netTime").value)];
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(box.left, Y(now));
    g.lineTo(box.left + 14, Y(now));
    g.moveTo(box.right - 14, Y(now));
    g.lineTo(box.right, Y(now));
    g.stroke();

    canvas.hover = (px, py) => {
      const i = Math.min(CASE.N - 1, Math.max(0, Math.floor(((px - box.left) / (box.right - box.left)) * CASE.N)));
      const t = Math.min(T_END, Math.max(0, ((py - box.top) / (box.bottom - box.top)) * T_END));
      const k = nearest(s.t, t);
      return `x = ${fmt(((i + 0.5) * CASE.L) / CASE.N)}\nt = ${fmt(s.t[k])}\nvalue = ${value(k, i).toFixed(3)}`;
    };
  }

  // One tank per solution at the same moment. fish.js places the fish from the density.
  function drawTanks() {
    const base = solvers[current];
    const k = Number($("netTime").value);
    const t = base.t[k];
    const canvas = $("netTanks");
    const narrow = canvas.clientWidth < 520;
    const water = 52;
    const labels = narrow ? 36 : 20;
    const rowH = water + labels + 6;
    const tanks = [{ name: "Numerical solution (the correct one)", rho: base.num[k], before: base.num[Math.max(0, k - 1)], j: null },
      ...solvers.map((s, j) => {
        const m = nearest(s.t, t);
        return { name: s.name, rho: s.rho[m], before: s.rho[Math.max(0, m - 1)], j };
      })];
    canvas.dataset.h = tanks.length * rowH + 30;
    const { g, w } = setupCanvas(canvas);
    const left = 8;
    const right = w - 8;
    const dx = CASE.L / CASE.N;
    const X = (x) => left + (x / CASE.L) * (right - left);
    const total = (rho) => rho.reduce((sum, v) => sum + v, 0) * dx;
    const share = total(numericalAt([0])[0]) / FISH;           // animals per fish
    const size = Math.min(1.15, Math.max(0.7, w / 800));
    const empty = (i) => base.num[k][i] < EMPTY;

    tankRows = tanks.map((tank, row) => {
      const top = row * rowH + labels;
      g.fillStyle = css("--water");
      g.fillRect(left, top, right - left, water);
      g.fillStyle = "rgba(128,128,128,0.18)";                   // where there should be no fish
      for (let i = 0; i < CASE.N; i++) if (empty(i)) g.fillRect(X(i * dx), top, X((i + 1) * dx) - X(i * dx) + 0.3, water);
      if (tank.j === current) {
        g.strokeStyle = css("--ink");
        g.lineWidth = 1.5;
        g.strokeRect(left, top, right - left, water);
      }

      const count = Math.max(0, Math.round(total(tank.rho) / share));
      const where = fishPositions({ rho: tank.rho, passed: 0 }, CASE.L, count);
      const earlier = fishPositions({ rho: tank.before, passed: 0 }, CASE.L, count);
      let wrong = 0;
      where.forEach((x, i) => {
        const bad = tank.j !== null && empty(Math.min(CASE.N - 1, Math.floor(x / dx)));
        if (bad) wrong++;
        const spread = (i * 0.618034) % 1;                      // up-down: only to avoid overlap
        const move = x - earlier[i];
        drawOneFish(g, X(x), top + 7 + spread * (water - 14), size, move < -0.005 ? -1 : 1,
          Math.abs(move) > 0.005 ? Math.sin(k + i) : 0, css(bad ? "--bad" : "--series-1"), css("--water"));
      });

      const extra = count - FISH;
      const note = tank.j === null ? `${count} fish`
        : `${count} fish${extra > 0 ? ` (${extra} too many)` : extra < 0 ? ` (${-extra} missing)` : ""} · ${wrong} in empty water`;
      g.textBaseline = "top";
      g.textAlign = "left";
      g.font = "600 13px system-ui, 'Segoe UI', sans-serif";
      g.fillStyle = css("--ink");
      g.fillText(tank.name, left, top - labels + 2);
      g.font = "12px system-ui, 'Segoe UI', sans-serif";
      g.fillStyle = css(tank.j !== null && (Math.abs(extra) > 2 || wrong > 2) ? "--bad" : "--ink-2");   // red beyond 2 fish
      g.textAlign = narrow ? "left" : "right";
      g.fillText(note, narrow ? left : right, top - labels + (narrow ? 19 : 3));
      return { from: row * rowH, to: (row + 1) * rowH, j: tank.j };
    });

    g.fillStyle = css("--ink-2");
    g.textAlign = "center";
    g.textBaseline = "top";
    for (const v of ticks(0, CASE.L, 6)) g.fillText(fmt(v), Math.min(right - 6, Math.max(left + 4, X(v))), tanks.length * rowH + 2);
    g.fillText("position x", (left + right) / 2, tanks.length * rowH + 16);
  }

  function drawMaps() {
    const s = solvers[current];
    const top = Math.max(...numericalAt([0]).map((row) => Math.max(...row)));
    const density = (v) => rampColor(Math.min(1, Math.max(0, v / top)));
    const difference = (v) => mix("--ramp-lo", "--bad", Math.min(1, v / DIFF_MAX));
    drawMap("mapNum", s, (k, i) => s.num[k][i], density);
    drawMap("mapNet", s, (k, i) => s.rho[k][i], density);
    drawMap("mapDiff", s, (k, i) => Math.abs(s.rho[k][i] - s.num[k][i]), difference);
    $("densityMax").textContent = top.toFixed(2);
  }

  function drawProfileChart() {
    const s = solvers[current];
    const k = Number($("netTime").value);
    const canvas = $("netProfile");
    const { g, box } = setupCanvas(canvas);
    const xs = positions(CASE.N, CASE.L, 1);
    const low = Math.min(0, ...s.rho.map((row) => Math.min(...row)));
    const high = Math.max(...s.num.map((row) => Math.max(...row)), ...s.rho.map((row) => Math.max(...row)));
    const { X, Y } = axes(g, box, [0, CASE.L], [low * 1.1, high * 1.08], "position x", "density ρ");
    line(g, X, Y, xs, s.num[k], css("--ink"), [6, 4]);
    line(g, X, Y, xs, s.rho[k], css(s.color));
    const t = s.t[k];
    $("netTimeLabel").textContent = `t = ${fmt(t)}${t > T_TRAIN ? " (held out)" : ""}`;
    canvas.hover = (px) => {
      const i = Math.min(CASE.N - 1, Math.max(0, Math.floor(((px - box.left) / (box.right - box.left)) * CASE.N)));
      return `x = ${fmt(xs[i])}\nnumerical = ${s.num[k][i].toFixed(3)}\nnetwork = ${s.rho[k][i].toFixed(3)}`;
    };
  }

  // relative error against time, logarithmic axis
  function drawError() {
    const canvas = $("netError");
    const { g, box } = setupCanvas(canvas);
    const lo = -3;       // 0.1 %
    const hi = 0;        // 100 %
    const X = (t) => box.left + (t / T_END) * (box.right - box.left);
    const Y = (e) => box.bottom - ((Math.min(hi, Math.max(lo, Math.log10(e))) - lo) / (hi - lo)) * (box.bottom - box.top);

    g.fillStyle = css("--grid");
    g.fillRect(X(T_TRAIN), box.top, X(T_END) - X(T_TRAIN), box.bottom - box.top);
    g.fillStyle = css("--ink-2");
    g.textAlign = "center";
    g.textBaseline = "top";
    g.fillText("held out", (X(T_TRAIN) + X(T_END)) / 2, box.top + 3);

    g.lineWidth = 1;
    g.strokeStyle = css("--axis");
    g.textAlign = "right";
    g.textBaseline = "middle";
    for (const [e, label] of [[0.001, "0.1 %"], [0.01, "1 %"], [0.1, "10 %"], [1, "100 %"]]) {
      g.beginPath();
      g.moveTo(box.left, Y(e));
      g.lineTo(box.right, Y(e));
      g.stroke();
      g.fillText(label, box.left - 6, Y(e));
    }
    g.textAlign = "center";
    g.textBaseline = "top";
    for (const t of ticks(0, T_END, 6)) g.fillText(fmt(t), X(t), box.bottom + 6);
    g.fillText("time t", (box.left + box.right) / 2, box.bottom + 22);

    solvers.forEach((s, j) => {
      g.strokeStyle = css(s.color);
      g.lineWidth = j === current ? 3 : 1.5;
      g.beginPath();
      s.t.forEach((t, k) => (k ? g.lineTo(X(t), Y(s.err[k])) : g.moveTo(X(t), Y(s.err[k]))));
      g.stroke();
    });
    const now = solvers[current].t[Number($("netTime").value)];
    g.fillStyle = css("--ink");
    g.beginPath();
    g.arc(X(now), Y(solvers[current].err[Number($("netTime").value)]), 4, 0, 2 * Math.PI);
    g.fill();

    canvas.hover = (px) => {
      const t = Math.min(T_END, Math.max(0, ((px - box.left) / (box.right - box.left)) * T_END));
      return [`t ≈ ${fmt(t)}`, ...solvers.map((s) => `${s.name}: ${(100 * s.err[nearest(s.t, t)]).toFixed(1)} %`)].join("\n");
    };
  }

  function legend(id, entries) {
    $(id).replaceChildren(...entries.map(([name, color]) => {
      const span = document.createElement("span");
      span.style.setProperty("--c", `var(${color})`);
      span.textContent = name;
      return span;
    }));
  }

  function fillTable() {
    const row = (cells, tag = "td") => {
      const tr = document.createElement("tr");
      for (const c of cells) {
        const cell = document.createElement(tag);
        cell.textContent = c;
        tr.append(cell);
      }
      return tr;
    };
    const percent = (e) => (e === null ? "–" : `${(100 * e).toFixed(1)} %`);
    $("netTable").replaceChildren(
      row(["solver", "trained with", "error, t ≤ 50", "error, t > 50 (held out)"], "th"),
      ...solvers.map((s) => row([s.name, s.about, percent(relativeError(s, (t) => t <= T_TRAIN)), percent(relativeError(s, (t) => t > T_TRAIN))])),
    );
  }

  // ---------- controls ----------------------------------------------------------------------

  function showTime() {
    if (!solvers.length || !$("hw2").open) return;
    drawTanks();
    drawMaps();
    drawProfileChart();
    drawError();
  }

  function select(j) {
    const t = started ? solvers[current].t[Number($("netTime").value)] : 20;   // t = 20: two swarms and a gap
    started = true;
    current = j;
    const s = solvers[j];
    $("netPick").value = String(j);
    $("netTime").max = s.t.length - 1;
    $("netTime").value = nearest(s.t, t);
    $("mapNetTitle").textContent = s.name;
    $("netAbout").textContent = s.about ? `${s.name}: ${s.about}.` : s.name;
    legend("netLegend", [["numerical (dashed)", "--ink"], [s.name, s.color]]);
    showTime();
  }

  function addSolver(s) {
    solvers.push(s);
    const option = document.createElement("option");
    option.value = String(solvers.length - 1);
    option.textContent = s.name;
    $("netPick").append(option);
    legend("errLegend", solvers.map((v) => [v.name, v.color]));
    fillTable();
  }

  function stop() {
    clearInterval(timer);
    timer = null;
    $("netPlay").textContent = "Play";
  }

  $("netTanks").addEventListener("click", (e) => {
    const y = e.clientY - $("netTanks").getBoundingClientRect().top;
    const hit = tankRows.find((r) => y >= r.from && y < r.to);
    if (hit && hit.j !== null) select(hit.j);
  });
  $("netPick").addEventListener("change", () => select(Number($("netPick").value)));
  $("netTime").addEventListener("input", () => { stop(); showTime(); });
  $("netPlay").addEventListener("click", () => {
    if (timer) return stop();
    if (!solvers.length) return;
    if (Number($("netTime").value) >= Number($("netTime").max)) $("netTime").value = 0;
    $("netPlay").textContent = "Pause";
    timer = setInterval(() => {
      $("netTime").value = Number($("netTime").value) + 1;
      showTime();
      if (Number($("netTime").value) >= Number($("netTime").max)) stop();
    }, 100);
  });
  $("netFile").addEventListener("change", async () => {
    const file = $("netFile").files[0];
    if (!file) return;
    stop();
    let d = null;
    try {
      d = JSON.parse(await file.text());
    } catch {
      $("netMsg").textContent = `${file.name} is not a JSON file.`;
      return;
    }
    const problem = problemWith(d);
    $("netMsg").textContent = problem ? `Cannot show ${file.name}: ${problem}.` : "";
    if (problem) return;
    addSolver(makeSolver(d, "--bad", `${String(d.solver || "solution")} (${file.name})`));
    select(solvers.length - 1);
  });
  window.addEventListener("resize", showTime);
  $("hw2").addEventListener("toggle", () => { if ($("hw2").open) showTime(); else stop(); });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", showTime);

  async function load() {
    try {
      for (const { file, color } of BUILT_IN) {
        const response = await fetch(file);
        if (!response.ok) throw new Error(`${file}: ${response.status}`);
        const d = await response.json();
        const problem = problemWith(d);
        if (problem) throw new Error(`${file}: ${problem}`);
        addSolver(makeSolver(d, color, d.solver));
      }
      $("netMsg").textContent = "";
      select(0);
    } catch (error) {
      console.error(error);
      $("netMsg").textContent = "Could not load the solution files. A page opened straight from disk cannot read them: use the published page, serve this folder (python -m http.server), or open a file with the button above.";
    }
  }

  load();
})();
