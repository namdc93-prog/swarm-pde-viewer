// User interface and drawing for the aggregation viewer. Written by Claude (AI).
// The physics is in solver.js.

const $ = (id) => document.getElementById(id);
const FRAMES = 200;

const PRESETS = [
  { name: "Swarms form (r·ρ̄ < 1)",                 shape: "noise",  r: 1, mean: 0.5,   L: 40, T: 300,  N: 200 },
  { name: "Middle: small noise fades (1 < r·ρ̄ < 1.5)", shape: "noise", r: 1, mean: 1.15, L: 80, T: 600, N: 320 },
  { name: "Middle: a large gap leaves a swarm",     shape: "gap",    r: 1, mean: 1.15,  L: 80, T: 600,  N: 320 },
  { name: "Disturbances die out (r·ρ̄ > 1.5)",      shape: "gap",    r: 1, mean: 1.7,   L: 80, T: 600,  N: 320 },
  { name: "Check: large swarm → density 3/(2r)",    shape: "block",  r: 1, mean: 0.565, L: 80, T: 2000, N: 320 },
  { name: "Check: one clump vs exact shape",        shape: "clump",  r: 1, mean: 0.235, L: 30, T: 300,  N: 160 },
  { name: "Check: growth rate of a small wave",     shape: "wave",   r: 1, mean: 0.3,   L: 20, T: 10,   N: 200 },
  { name: "Two groups merge",                       shape: "groups", r: 1, mean: 0.3,   L: 30, T: 200,  N: 160 },
];

let run = null;       // the current run: parameters, frames, exact solution
let runId = 0;        // increases for every new run, so that an old loop stops
let playing = null;
let chosen = null;              // the fish whose velocity is explained
let drawn = [];                 // where each fish was last drawn (for clicking)

// ---------- running a simulation --------------------------------------------------------

function readParams() {
  const clamp = (id, lo, hi) => {
    const v = Math.min(hi, Math.max(lo, Number($(id).value) || lo));
    $(id).value = v;
    return v;
  };
  return {
    shape: $("shape").value,
    r: Number($("r").value),
    mean: Number($("mean").value),
    L: clamp("L", 10, 100),
    T: clamp("T", 5, 6000),
    N: Number($("N").value),
  };
}

// Run a simulation, giving the browser a chance to redraw in between.
async function simulate(p, N, id, onFrame) {
  const sim = makeSimulation(initialDensity(p.shape, N, p.L, p.mean), p.L, p.r);
  onFrame(sim.snapshot(), 0);
  let last = performance.now();
  for (let k = 1; k <= FRAMES; k++) {
    sim.advanceTo(p.T * (k / FRAMES) ** 2);   // more frames early, when things change fast
    onFrame(sim.snapshot(), k);
    if (performance.now() - last > 60) {
      await new Promise((resolve) => setTimeout(resolve, 0));
      last = performance.now();
      if (id !== runId) return false;
    }
  }
  return true;
}

async function start() {
  const id = ++runId;
  stopPlaying();
  const p = readParams();
  run = { p, dx: p.L / p.N, frames: [], exact: null, done: false };
  headings = [];
  tails = [];
  $("why").hidden = true;
  if (p.shape === "clump" || p.shape === "groups") {
    const M = p.mean * p.L;
    const clump = exactClump(M, p.r);
    // use it only if the bisection really reached this mass and the clump fits the domain
    if (Math.abs(clump.mass - M) < 0.005 * M && clump.halfWidth < 0.4 * p.L) run.exact = clump;
  }
  $("gridCard").hidden = true;
  $("gridCheck").className = "wait";
  $("gridCheck").textContent = "waiting for the run to finish";
  for (const c of ["massCheck", "energyCheck", "handCheck"]) {
    $(c).className = "wait";
    $(c).textContent = "computing";
  }
  const current = run;
  let shown = performance.now();
  const finished = await simulate(p, p.N, id, (frame, k) => {
    current.frames.push(frame);
    $("time").max = k;
    $("time").value = k;
    if (performance.now() - shown > 100 || k === 0) {
      shown = performance.now();
      drawProfile();
      $("timeLabel").textContent = `computing… ${Math.round((100 * k) / FRAMES)} %`;
    }
  });
  if (!finished) return;
  current.done = true;
  prepare(current);
  $("time").value = 0;
  drawAll();
  showChecks();
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) play();
  await gridCheck();   // cheap: half as many cells and four times fewer time steps
}

// Playback gives more time to the moments when the density changes, and hurries through quiet ones.
function prepare(current) {
  const { frames, dx, p } = current;
  const change = frames.map((f, k) => (k ? f.rho.reduce((sum, v, i) => sum + Math.abs(v - frames[k - 1].rho[i]), 0) : 0));
  const total = change.reduce((a, b) => a + b, 0);
  let cum = 0;
  current.schedule = change.map((c, k) => (cum += k ? 0.35 / FRAMES + (total > 0 ? (0.65 * c) / total : 0.65 / FRAMES) : 0));
  // one arrow scale for the whole run, so that a weak pull looks weak
  let biggest = 0.05;
  for (const f of frames) {
    for (let i = 0; i < p.N; i++) biggest = Math.max(biggest, Math.abs(f.s[(i + 1) % p.N] - f.s[i]) / dx);
  }
  current.arrowMax = biggest;
}

// Separate swarms of a frame as [position, animals, peak]; null when there is no empty water.
function swarmsOf(frame, L) {
  const n = frame.rho.length;
  const dx = L / n;
  const start = frame.rho.findIndex((v) => v < 0.02);
  if (start < 0) return null;
  const out = [];
  let mass = 0;
  let moment = 0;
  let peak = 0;
  for (let j = 1; j <= n; j++) {
    const i = (start + j) % n;
    const v = frame.rho[i];
    if (v >= 0.02) {
      const x = (start + j + 0.5) * dx;       // unwrapped, so a swarm across the edge stays together
      mass += v * dx;
      moment += x * v * dx;
      peak = Math.max(peak, v);
    } else {
      if (mass > 0.05) out.push([(moment / mass) % L, mass, peak]);
      mass = moment = peak = 0;
    }
  }
  return out.sort((a, b) => a[0] - b[0]);
}

// Under the badges: why a check did not pass, and what can be tried. The limits are never changed.
function showWhy() {
  const box = $("why");
  box.textContent = "";
  const notes = run ? [run.whyHand, run.whyGrid].filter(Boolean) : [];
  for (const note of notes) {
    const p = document.createElement("p");
    p.textContent = note.text;
    if (note.button) {
      const b = document.createElement("button");
      b.textContent = note.button;
      b.addEventListener("click", () => {
        $(note.field).value = note.value;
        markScenario(-1);
        start();
      });
      p.append(" ", b);
    }
    box.append(p);
  }
  box.hidden = notes.length === 0;
}

function handReason() {
  const { p, frames } = run;
  const last = frames[frames.length - 1];
  if (p.shape === "wave") {
    return { text: "Hand check: the growth-rate formula holds only while the wave is still tiny, and in this run it is not." };
  }
  const swarms = swarmsOf(last, p.L);
  const filled = p.mean / (1.5 / p.r);       // share of the line a single swarm at 3/(2r) would need
  if (p.shape === "block" && filled > 0.9) {
    return { text: `Hand check: a swarm at 3/(2r) = ${(1.5 / p.r).toFixed(2)} would need ${Math.round(100 * filled)} % of the line, which leaves almost no empty water, so this run cannot test the formula for a large swarm.` };
  }
  const longer = p.T < 6000 ? { button: "Run longer, to t = 6000 (scaled)", field: "T", value: 6000 } : {};
  if (swarms === null) {
    return { text: `Hand check: the animals have spread over the whole line (r·ρ̄ = ${(p.r * p.mean).toFixed(2)}), so there is no swarm with empty water around it to compare with.` };
  }
  if (swarms.length > 1) {
    const what = p.shape === "block" ? "3/(2r) is the density inside one very large swarm, so it does not apply to these smaller ones."
      : "The exact shape is for a single resting swarm.";
    return { text: `Hand check: the animals split into ${swarms.length} separate swarms. ${what}` };
  }
  return { text: "Hand check: the swarm is still changing, so its height or shape cannot be compared yet. It changes very slowly, more so when r is large.", ...longer };
}

function gridReason(fine, coarse) {
  const { p } = run;
  const a = swarmsOf(fine, p.L);
  const b = swarmsOf(coarse, p.L);
  const same = a && b && a.length > 0 && a.length === b.length &&
    a.map((s) => s[1]).sort().every((m, i) => Math.abs(m - b.map((s) => s[1]).sort()[i]) <= 0.05 * m);
  const found = same ? "The two grids agree on how many swarms form and how big they are, but not on exactly where they sit, and a small shift of a narrow swarm counts as a large difference."
    : "The two grids do not yet agree on the pattern itself, so do not trust this picture.";
  const cost = p.T > 600 ? "can take a few minutes" : "slower";
  const next = p.N < 800 ? { button: `Run again with 800 cells (${cost})`, field: "N", value: 800 } : {};
  const end = p.N < 800 ? "The limit stays 3 %." : "800 cells is the finest setting here and the limit stays 3 %: read these settings as qualitative only.";
  return { text: `Grid check: ${found} ${end}`, ...next };
}

// ---------- the checks ------------------------------------------------------------------

function verdict(id, ok, text) {
  $(id).className = ok === null ? "wait" : ok ? "pass" : "fail";
  $(id).textContent = text;
}

// Centre of a periodic density (circular mean), so a clump across the edge is handled.
function centreOf(rho, L) {
  let c = 0;
  let s = 0;
  rho.forEach((v, i) => {
    const a = (2 * Math.PI * (i + 0.5)) / rho.length;
    c += v * Math.cos(a);
    s += v * Math.sin(a);
  });
  return ((Math.atan2(s, c) / (2 * Math.PI) + 1) % 1) * L;
}

function exactOnGrid(frame) {
  const { p, dx, exact } = run;
  const centre = centreOf(frame.rho, p.L);
  return Array.from(frame.rho, (_, i) => {
    let d = Math.abs((i + 0.5) * dx - centre);
    d = Math.min(d, p.L - d);
    return clumpValue(exact, d);
  });
}

function showChecks() {
  const { p, frames, dx } = run;
  const first = frames[0];
  const last = frames[frames.length - 1];

  const drift = Math.max(...frames.map((f) => Math.abs(f.mass - first.mass))) / first.mass;
  verdict("massCheck", drift < 1e-9, `largest relative change ${drift.toExponential(1)} (limit 1e-9). M = ${first.mass.toFixed(2)} animals.`);

  let rise = 0;
  for (let k = 1; k < frames.length; k++) rise = Math.max(rise, frames[k].energy - frames[k - 1].energy);
  const tol = 1e-9 * Math.max(1, Math.abs(first.energy));
  verdict("energyCheck", rise <= tol, `E went from ${first.energy.toFixed(4)} to ${last.energy.toFixed(4)}; largest rise between frames ${rise.toExponential(1)}.`);

  const units = unitScale();
  if (p.shape === "wave") {
    const q = (2 * Math.PI * 3) / p.L;
    const theory = p.mean * q * q * (1 / (1 + q * q) - p.r * p.mean);
    const amplitude = (f) => {
      let c = 0;
      let s = 0;
      f.rho.forEach((v, i) => {
        c += v * Math.cos(q * (i + 0.5) * dx);
        s += v * Math.sin(q * (i + 0.5) * dx);
      });
      return (2 * Math.hypot(c, s)) / f.rho.length;
    };
    const measured = Math.log(amplitude(last) / amplitude(first)) / p.T;
    const ok = Math.abs(measured - theory) <= 0.02 * Math.abs(theory) + 1e-4;
    verdict("handCheck", ok, `growth rate σ: by hand ${theory.toFixed(4)}, computed ${measured.toFixed(4)} (in V/ℓ).`);
  } else if (p.shape === "block") {
    const target = 1.5 / p.r;
    const ok = Math.abs(last.max - target) <= 0.02 * target;
    verdict("handCheck", ok, `plateau density: by hand 3/(2r) = ${(target * units.rho).toFixed(3)}, computed peak ${(last.max * units.rho).toFixed(3)} animals/m.` +
      (ok ? "" : " The swarm may not be large or settled enough; raise the end time."));
  } else if (run.exact) {
    const ex = exactOnGrid(last);
    const l1 = (ex.reduce((sum, v, i) => sum + Math.abs(v - last.rho[i]), 0) * dx) / last.mass;
    const peakGap = Math.abs(last.max - run.exact.peak) / run.exact.peak;
    const ok = l1 < 0.03 && peakGap < 0.02;
    verdict("handCheck", ok, `resting shape: exact peak ${(run.exact.peak * units.rho).toFixed(3)}, computed ${(last.max * units.rho).toFixed(3)} animals/m; area between the curves ${(100 * l1).toFixed(2)} % of M.` +
      (ok ? "" : " The groups may not have finished merging or settling."));
  } else {
    verdict("handCheck", null, "No closed result applies to this start. Choose one of the test cases at the top.");
  }
  run.whyHand = $("handCheck").className === "fail" ? handReason() : null;
  showWhy();
}

async function gridCheck() {
  if (!run || !run.done) return;
  const id = runId;
  const current = run;
  const { p } = current;
  const coarseN = p.N / 2;
  $("gridCheck").className = "wait";
  $("gridCheck").textContent = `running with ${coarseN} cells…`;
  let coarse = null;
  const finished = await simulate(p, coarseN, id, (f) => { coarse = f; });
  if (!finished) return;
  const fine = current.frames[current.frames.length - 1];
  // average pairs of fine cells so both live on the coarse grid
  const diff = Array.from({ length: coarseN }, (_, i) => (fine.rho[2 * i] + fine.rho[2 * i + 1]) / 2 - coarse.rho[i]);
  const l1 = (diff.reduce((s, v) => s + Math.abs(v), 0) * (p.L / coarseN)) / fine.mass;
  const worst = Math.max(...diff.map(Math.abs));
  verdict("gridCheck", l1 < 0.03, `${p.N} vs ${coarseN} cells: area between the curves ${(100 * l1).toFixed(2)} % of M (limit 3 %), largest pointwise gap ${(worst * unitScale().rho).toFixed(3)} animals/m.` +
    (l1 < 0.03 ? "" : " Late in a run, narrow swarms are very sensitive to the grid."));
  current.whyGrid = l1 < 0.03 ? null : gridReason(fine, coarse);
  showWhy();
  current.diff = diff;
  $("gridCard").hidden = false;
  drawGrid();
}

// ---------- drawing ---------------------------------------------------------------------

// Scaled variables -> metres and seconds.
function unitScale() {
  const ell = Number($("ell").value) || 1;
  const speed = Number($("speed").value) || 1;
  return { x: ell, t: ell / speed, rho: 1 / ell };
}

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function ticks(lo, hi, count) {
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(Math.abs(v) < step * 1e-6 ? 0 : v);
  return out;
}

const PLAY_MS = 12000;          // length of one playback

const fmt = (v) => (Math.abs(v) >= 1000 ? v.toFixed(0) : String(Number(v.toPrecision(3))));

function setupCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  // remember the designed height: setting canvas.height below overwrites the attribute
  if (!canvas.dataset.h) canvas.dataset.h = canvas.getAttribute("height");
  const height = Number(canvas.dataset.h);
  canvas.width = Math.round(w * ratio);
  canvas.height = Math.round(height * ratio);
  canvas.style.height = height + "px";
  const g = canvas.getContext("2d");
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.font = "12px system-ui, 'Segoe UI', sans-serif";
  return { g, w, h: height, box: { left: 62, top: 8, right: w - 14, bottom: height - 40 } };
}

function axes(g, box, xr, yr, xLabel, yLabel, flipY) {
  const X = (v) => box.left + ((v - xr[0]) / (xr[1] - xr[0])) * (box.right - box.left);
  const Y = (v) => {
    const f = (v - yr[0]) / (yr[1] - yr[0]);
    return flipY ? box.top + f * (box.bottom - box.top) : box.bottom - f * (box.bottom - box.top);
  };
  g.lineWidth = 1;
  g.fillStyle = css("--ink-2");
  g.strokeStyle = css("--grid");
  g.textAlign = "right";
  g.textBaseline = "middle";
  for (const v of ticks(yr[0], yr[1], 5)) {
    g.beginPath();
    g.moveTo(box.left, Y(v));
    g.lineTo(box.right, Y(v));
    g.stroke();
    g.fillText(fmt(v), box.left - 6, Y(v));
  }
  g.textAlign = "center";
  g.textBaseline = "top";
  for (const v of ticks(xr[0], xr[1], 8)) g.fillText(fmt(v), X(v), box.bottom + 6);
  g.strokeStyle = css("--axis");
  g.beginPath();
  g.moveTo(box.left, box.top);
  g.lineTo(box.left, box.bottom);
  g.lineTo(box.right, box.bottom);
  g.stroke();
  g.fillText(xLabel, (box.left + box.right) / 2, box.bottom + 22);
  g.save();
  g.translate(12, (box.top + box.bottom) / 2);
  g.rotate(-Math.PI / 2);
  g.textBaseline = "middle";
  g.fillText(yLabel, 0, 0);
  g.restore();
  return { X, Y };
}

function line(g, X, Y, xs, ys, color, dash = []) {
  g.strokeStyle = color;
  g.lineWidth = 2;
  g.setLineDash(dash);
  g.beginPath();
  xs.forEach((x, i) => (i ? g.lineTo(X(x), Y(ys[i])) : g.moveTo(X(x), Y(ys[i]))));
  g.stroke();
  g.setLineDash([]);
}

const positions = (n, L, scale) => Array.from({ length: n }, (_, i) => ((i + 0.5) * L * scale) / n);

function currentFrame() {
  return run.frames[Math.min(Number($("time").value), run.frames.length - 1)];
}

function drawProfile() {
  if (!$("hw1").open) return;            // a folded section has no width to draw into
  const { p, frames } = run;
  const u = unitScale();
  const frame = currentFrame();
  const { g, box } = setupCanvas($("profile"));
  const xs = positions(p.N, p.L, u.x);
  const top = Math.max(1.6 / p.r, ...frames.map((f) => f.max)) * u.rho * 1.08;
  const { X, Y } = axes(g, box, [0, p.L * u.x], [0, top], "position x (m)", "density (animals/m)");
  const legend = [["density <math><mi>ρ</mi></math>", "--series-1"], ["sensed density <math><mi>s</mi></math>", "--series-2"], ["start", "--axis"]];

  const scale = (a) => Array.from(a, (v) => v * u.rho);
  line(g, X, Y, xs, scale(frames[0].rho), css("--axis"));
  line(g, X, Y, xs, scale(frame.s), css("--series-2"));
  line(g, X, Y, xs, scale(frame.rho), css("--series-1"));
  if (run.exact) {                                       // dashed, on top, so both stay visible
    line(g, X, Y, xs, scale(exactOnGrid(frame)), css("--series-3"), [6, 4]);
    legend.push(["exact resting shape (same M, dashed)", "--series-3"]);
  }

  const ref = (1.5 / p.r) * u.rho;                       // the 3/(2r) level
  g.strokeStyle = css("--ink-2");
  g.lineWidth = 1;
  g.setLineDash([2, 4]);
  g.beginPath();
  g.moveTo(box.left, Y(ref));
  g.lineTo(box.right, Y(ref));
  g.stroke();
  g.setLineDash([]);
  g.fillStyle = css("--ink-2");
  g.textAlign = "right";
  g.textBaseline = "bottom";
  g.fillText("3/(2r), large-swarm density", box.right, Y(ref) - 2);

  drawFish();
  $("legend").innerHTML = legend.map(([name, c]) => `<span style="--c: var(${c})">${name}</span>`).join("");
  $("timeLabel").textContent = `t = ${fmt(frame.t * u.t)} s`;
  $("profile").hover = (px) => {
    const i = Math.min(p.N - 1, Math.max(0, Math.floor(((px - box.left) / (box.right - box.left)) * p.N)));
    return `x = ${fmt(xs[i])} m\nρ = ${(frame.rho[i] * u.rho).toFixed(3)} animals/m\ns = ${(frame.s[i] * u.rho).toFixed(3)} animals/m`;
  };
}

const MOVING = 5e-4;           // slower than this (in V), a fish is drawn at rest
let headings = [];             // which way each fish last swam
let tails = [];                // phase of each tail beat

const schoolSize = (M) => Math.min(120, Math.max(30, Math.round(M)));

// The same density as a swarm of fish, with the same position axis as the chart below it.
function drawFish() {
  if (!$("hw1").open) return;
  const { p, frames } = run;
  const k = Math.min(Number($("time").value), frames.length - 1);
  const { g, w, h } = setupCanvas($("fish"));
  const left = 62;
  const right = w - 14;
  const X = (x) => left + (x / p.L) * (right - left);

  const M = frames[0].mass;
  const count = schoolSize(M);
  const where = fishPositions(frames[k], p.L, count);
  const speeds = frames.length > 1
    ? fishSpeeds(frames[Math.max(0, k - 1)], frames[Math.max(1, k)], p.L, count)
    : where.map(() => 0);
  if (chosen === null || chosen >= count) chosen = Math.floor(count * 0.2);

  g.fillStyle = css("--water");
  g.fillRect(0, 0, w, h);

  const size = Math.min(1.7, Math.max(0.75, w / 560)) * (count > 60 ? 0.72 : 1);   // smaller in big schools
  drawn = where.map((x, i) => {
    const moving = Math.abs(speeds[i]) > MOVING;
    if (moving) headings[i] = Math.sign(speeds[i]);
    const spread = (i * 0.618034) % 1;          // up-down position: only to avoid overlap
    const at = { x: X(x), y: 14 + spread * (h - 28) };
    drawOneFish(g, at.x, at.y, size, headings[i] || 1, moving ? Math.sin(tails[i] || i) : 0,
      css("--series-1"), css("--water"));
    return at;
  });

  const how = Math.abs(M - count) < 0.5 ? "Each fish is one animal."
    : `These ${count} fish together stand for ${fmt(M)} animals.`;
  $("fishNote").textContent = `Click a fish to see what moves it. ${how} Up and down has no meaning.`;

  // arrows for the chosen fish
  const fish = drawn[chosen];
  const terms = velocityTerms(frames[k], p.L, p.r, where[chosen]);
  const net = terms.pull + terms.push;
  if (run.done) {
    g.strokeStyle = css("--ink");
    g.lineWidth = 1.5;
    g.beginPath();
    g.arc(fish.x, fish.y, 14 * size, 0, 2 * Math.PI);
    g.stroke();
    g.font = "600 12px system-ui, 'Segoe UI', sans-serif";
    const scale = Math.min(150, w * 0.22) / run.arrowMax;
    const y = Math.min(h - 32, Math.max(32, fish.y));
    drawArrow(g, fish.x, y - 22, terms.pull * scale, css("--pull"), "pull", w);
    drawArrow(g, fish.x, y + 22, terms.push * scale, css("--push"), "push", w);
  }
  const speed = unitScale().x / unitScale().t;
  const show = (v) => (Math.abs(v * speed) < 5e-4 ? "0.000 m/s"
    : `${v > 0 ? "+" : "−"}${Math.abs(v * speed).toFixed(3)} m/s ${v > 0 ? "→" : "←"}`);
  $("pullVal").textContent = show(terms.pull);
  $("pushVal").textContent = show(terms.push);
  $("netVal").textContent = show(net) + (Math.abs(net) <= 2e-3 && Math.abs(terms.pull) > 0.01 ? " (pull and push cancel)" : "");

  $("status").textContent = run.done ? describe(k, speeds) : "computing…";
}

// One sentence about what is happening at this moment.
function describe(k, speeds) {
  const { p, frames, dx } = run;
  const rho = frames[k].rho;
  const mean = frames[0].mass / p.L;
  const spread = (f) => Math.max(...f.rho) - Math.min(...f.rho);
  const even = spread(frames[k]) < 0.15 * mean;
  if (k === 0) return even ? "Start: the fish are spread out almost evenly." : "Start: the fish are unevenly spread.";
  if (even) return "The fish are spread out almost evenly.";

  const empty = 0.02;                           // below this density the water counts as empty
  const start = rho.findIndex((v) => v < empty);
  if (start < 0) {
    const before = frames[Math.max(0, k - 1)];
    const after = frames[Math.max(1, k)];
    return spread(after) < spread(before) ? "The fish are spreading back out." : "The fish are starting to bunch up.";
  }
  let schools = 0;
  let mass = 0;
  for (let j = 1; j <= p.N; j++) {
    const v = rho[(start + j) % p.N];
    if (v >= empty) mass += v * dx;
    else {
      if (mass >= 0.5) schools++;
      mass = 0;
    }
  }
  const resting = Math.max(...speeds.map(Math.abs)) <= 2e-3;
  const state = resting ? "almost at rest." : "still moving.";
  if (schools > 1) return `${schools} swarms with empty water between them, ${state}`;
  const emptyShare = rho.filter((v) => v < empty).length / p.N;
  return emptyShare < 0.5 ? `One big swarm with a gap in it, ${state}` : `One swarm with empty water around it, ${state}`;
}

// Advance the tail beats by one playback step.
function beatTails() {
  const { p, frames } = run;
  const k = Math.min(Number($("time").value), frames.length - 1);
  if (k < 1) return;
  const count = schoolSize(frames[0].mass);
  fishSpeeds(frames[k - 1], frames[k], p.L, count).forEach((v, i) => {
    if (Math.abs(v) > MOVING) tails[i] = (tails[i] || i) + Math.min(1.5, 0.6 + 6 * Math.abs(v));
  });
}

function rampColor(f) {
  const hex = (c) => [1, 3, 5].map((k) => parseInt(c.slice(k, k + 2), 16));
  const [lo, mid, hi] = ["--ramp-lo", "--ramp-mid", "--ramp-hi"].map((n) => hex(css(n)));
  const [a, b, w] = f < 0.5 ? [lo, mid, f * 2] : [mid, hi, f * 2 - 1];
  return a.map((v, i) => Math.round(v + (b[i] - v) * w));
}

function frameAt(t) {
  const { frames } = run;
  let k = 0;
  while (k < frames.length - 1 && frames[k + 1].t <= t) k++;
  return frames[k];
}

function drawHeat() {
  if (!$("hw1").open) return;
  const { p, frames } = run;
  const u = unitScale();
  const { g, box } = setupCanvas($("heat"));
  if (!$("heat").clientWidth) return;
  box.right -= 90;                                       // room for the colour scale
  const rows = 240;
  const max = Math.max(...frames.map((f) => f.max));
  const image = new ImageData(p.N, rows);
  const lut = Array.from({ length: 256 }, (_, i) => rampColor(i / 255));
  for (let row = 0; row < rows; row++) {
    const f = frameAt((p.T * (row + 0.5)) / rows);       // linear time axis
    for (let i = 0; i < p.N; i++) {
      const c = lut[Math.min(255, Math.max(0, Math.round((f.rho[i] / max) * 255)))];
      image.data.set([c[0], c[1], c[2], 255], 4 * (row * p.N + i));
    }
  }
  const off = document.createElement("canvas");
  off.width = p.N;
  off.height = rows;
  off.getContext("2d").putImageData(image, 0, 0);
  const { Y } = axes(g, box, [0, p.L * u.x], [0, p.T * u.t], "position x (m)", "time t (s), downward", true);
  g.imageSmoothingEnabled = false;
  g.drawImage(off, box.left, box.top, box.right - box.left, box.bottom - box.top);

  const height = box.bottom - box.top;
  for (let y = 0; y < height; y++) {
    g.fillStyle = `rgb(${rampColor(1 - y / height).join(",")})`;
    g.fillRect(box.right + 30, box.top + y, 12, 1.5);
  }
  g.strokeStyle = css("--axis");
  g.strokeRect(box.right + 30, box.top, 12, height);
  g.fillStyle = css("--ink-2");
  g.textAlign = "left";
  g.textBaseline = "top";
  g.fillText(fmt(max * u.rho), box.right + 46, box.top);
  g.textBaseline = "bottom";
  g.fillText("0", box.right + 46, box.bottom);
  g.fillText("animals/m", box.right + 26, box.bottom + 18);

  // mark the time shown in the chart above
  g.strokeStyle = css("--ink");
  g.lineWidth = 1;
  g.beginPath();
  g.moveTo(box.left, Y(currentFrame().t * u.t));
  g.lineTo(box.right, Y(currentFrame().t * u.t));
  g.stroke();

  $("heat").hover = (px, py) => {
    const i = Math.min(p.N - 1, Math.max(0, Math.floor(((px - box.left) / (box.right - box.left)) * p.N)));
    const t = Math.min(p.T, Math.max(0, ((py - box.top) / height) * p.T));
    return `x = ${fmt(((i + 0.5) * p.L * u.x) / p.N)} m\nt = ${fmt(t * u.t)} s\nρ = ${(frameAt(t).rho[i] * u.rho).toFixed(3)} animals/m`;
  };
}

function drawEnergy() {
  if (!$("hw1").open) return;
  const { p, frames } = run;
  const u = unitScale();
  const { g, box } = setupCanvas($("energy"));
  if (!$("energy").clientWidth) return;
  const ts = frames.map((f) => f.t * u.t);
  const es = frames.map((f) => f.energy);
  let lo = Math.min(...es);
  let hi = Math.max(...es);
  const pad = Math.max((hi - lo) * 0.08, 1e-9);
  const { X, Y } = axes(g, box, [0, p.T * u.t], [lo - pad, hi + pad], "time t (s)", "energy E (dimensionless)");
  line(g, X, Y, ts, es, css("--series-1"));
  g.fillStyle = css("--ink");
  g.beginPath();
  g.arc(X(currentFrame().t * u.t), Y(currentFrame().energy), 4, 0, 2 * Math.PI);
  g.fill();
  $("energy").hover = (px) => {
    const f = frameAt(Math.min(p.T, Math.max(0, ((px - box.left) / (box.right - box.left)) * p.T)));
    return `t = ${fmt(f.t * u.t)} s\nE = ${f.energy.toFixed(4)}`;
  };
}

function drawGrid() {
  if (!$("hw1").open) return;
  const { p, diff } = run;
  const u = unitScale();
  const { g, box } = setupCanvas($("gridPlot"));
  if (!$("gridPlot").clientWidth) return;
  const ys = diff.map((v) => v * u.rho);
  const m = Math.max(...ys.map(Math.abs), 1e-6) * 1.1;
  const { X, Y } = axes(g, box, [0, p.L * u.x], [-m, m], "position x (m)", "difference (animals/m)");
  const xs = positions(diff.length, p.L, u.x);
  line(g, X, Y, xs, ys, css("--series-1"));
  $("gridPlot").hover = (px) => {
    const i = Math.min(diff.length - 1, Math.max(0, Math.floor(((px - box.left) / (box.right - box.left)) * diff.length)));
    return `x = ${fmt(xs[i])} m\ndifference = ${ys[i].toExponential(2)} animals/m`;
  };
}

function fillTables() {
  const { p, frames } = run;
  const u = unitScale();
  const frame = currentFrame();
  const row = (cells, tag = "td") => `<tr>${cells.map((c) => `<${tag}>${c}</${tag}>`).join("")}</tr>`;
  $("profileTable").innerHTML = row(["x (m)", "ρ (animals/m)", "s (animals/m)"], "th") +
    positions(p.N, p.L, u.x).map((x, i) => row([fmt(x), (frame.rho[i] * u.rho).toFixed(4), (frame.s[i] * u.rho).toFixed(4)])).join("");
  $("historyTable").innerHTML = row(["t (s)", "M (animals)", "E", "peak ρ"], "th") +
    frames.filter((_, k) => k % 10 === 0).map((f) => row([fmt(f.t * u.t), f.mass.toFixed(6), f.energy.toFixed(4), (f.max * u.rho).toFixed(3)])).join("");
}

function drawAll() {
  if (!run || !run.done) return;
  drawProfile();
  drawHeat();
  drawEnergy();
  if (run.diff) drawGrid();
  if ($("dataDetails").open) fillTables();
}

// ---------- controls ----------------------------------------------------------------------

function showRegime() {
  const r = Number($("r").value);
  const mean = Number($("mean").value);
  const L = Number($("L").value);
  $("rOut").textContent = r.toFixed(2);
  $("meanOut").textContent = mean.toFixed(3);
  $("countOut").textContent = `(${fmt(mean * L)} animals on ${L} sensing ranges)`;
  const k = r * mean;
  const [sign, regime] = k < 1 ? [`${k.toFixed(2)} &lt; 1`, "an even spread is unstable, so swarms form"]
    : k < 1.5 ? [`1 &lt; ${k.toFixed(2)} &lt; 1.5`, "small ripples fade, but a large disturbance can leave a swarm"]
    : [`${k.toFixed(2)} &gt; 1.5`, "disturbances are expected to die out"];
  $("regime").innerHTML = `<math><mrow><mi>r</mi><mover accent="true"><mi>ρ</mi><mo stretchy="true">‾</mo></mover></mrow></math> = ${sign}: ${regime}.`;
}

function markScenario(i) {
  for (const b of document.querySelectorAll(".scenarios button")) b.setAttribute("aria-pressed", String(Number(b.dataset.i) === i));
}

function applyPreset(i) {
  const p = PRESETS[i];
  for (const key of ["shape", "r", "mean", "L", "T", "N"]) $(key).value = p[key];
  markScenario(i);
  chosen = null;
  showRegime();
  start();
}

function stopPlaying() {
  clearInterval(playing);
  playing = null;
  const atEnd = run && run.done && Number($("time").value) >= FRAMES;
  $("play").textContent = atEnd ? "Replay" : "Play";
}

function play() {
  if (!run || !run.done) return;
  if (Number($("time").value) >= FRAMES) $("time").value = 0;
  stopPlaying();
  const from = run.schedule[Number($("time").value)] * PLAY_MS;
  const began = performance.now();
  $("play").textContent = "Pause";
  playing = setInterval(() => {
    const share = (from + performance.now() - began) / PLAY_MS;
    let k = Number($("time").value);
    while (k < FRAMES && run.schedule[k] < share) k++;
    if (share >= 1) k = FRAMES;
    if (k !== Number($("time").value)) {
      $("time").value = k;
      beatTails();
      showTime();
    }
    if (k >= FRAMES) stopPlaying();
  }, 40);
}

function showTime() {
  if (!run || !run.done) return;
  drawProfile();
  drawHeat();
  drawEnergy();
  if ($("dataDetails").open) fillTables();
}

for (const b of document.querySelectorAll(".scenarios button")) b.addEventListener("click", () => applyPreset(Number(b.dataset.i)));
for (const id of ["r", "mean", "L"]) $(id).addEventListener("input", showRegime);
for (const id of ["r", "mean", "L", "T", "N", "shape"]) $(id).addEventListener("change", () => { markScenario(-1); start(); });
for (const id of ["ell", "speed"]) $(id).addEventListener("change", () => { drawAll(); if (run && run.done) showChecks(); });
$("run").addEventListener("click", start);
$("time").addEventListener("input", () => { stopPlaying(); showTime(); });
$("play").addEventListener("click", () => (playing ? stopPlaying() : play()));
$("dataDetails").addEventListener("toggle", () => { if (run && run.done) fillTables(); });
$("more").addEventListener("toggle", () => { drawAll(); });
$("hw1").addEventListener("toggle", () => { if ($("hw1").open) drawAll(); else stopPlaying(); });
$("fish").addEventListener("click", (e) => {
  if (!run || !run.done) return;
  const b = $("fish").getBoundingClientRect();
  const dist = (f) => Math.hypot(f.x - (e.clientX - b.left), f.y - (e.clientY - b.top));
  chosen = drawn.reduce((best, f, i) => (dist(f) < dist(drawn[best]) ? i : best), 0);
  drawFish();
});

// the short version of each check, shown as a badge
for (const [check, badge, name, value] of [
  ["massCheck", "badgeMass", "Fish conserved", /change (\S+)/],
  ["energyCheck", "badgeEnergy", "Energy never rises", /from (\S+ to [^;]+)/],
  ["handCheck", "badgeHand", "Matches hand result", null],
  ["gridCheck", "badgeGrid", "Coarser grid agrees", /curves ([\d.]+ %)/],
]) {
  new MutationObserver(() => {
    const text = $(check).textContent;
    const none = text.startsWith("No closed result");
    const found = value && text.match(value);
    $(badge).className = `badge ${none ? "na" : $(check).className}`;
    $(badge).textContent = none ? "Hand check: in test cases" : found ? `${name} (${found[1]})` : name;
    $(badge).title = text;
  }).observe($(check), { attributes: true, childList: true });
}

for (const canvas of document.querySelectorAll("canvas")) {
  canvas.addEventListener("mousemove", (e) => {
    if (!canvas.hover) return;
    const b = canvas.getBoundingClientRect();
    const tip = $("tooltip");
    tip.textContent = canvas.hover(e.clientX - b.left, e.clientY - b.top);
    tip.style.display = "block";
    tip.style.left = Math.min(e.clientX + 12, window.innerWidth - tip.offsetWidth - 4) + "px";
    tip.style.top = e.clientY + 12 + "px";
  });
  canvas.addEventListener("mouseleave", () => { $("tooltip").style.display = "none"; });
}
window.addEventListener("resize", drawAll);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", drawAll);

applyPreset(0);
