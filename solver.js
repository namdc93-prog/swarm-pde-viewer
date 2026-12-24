// Numerical solver for the 1D animal aggregation model (Topaz, Bertozzi & Lewis, eq. 9),
// in scaled variables, on a periodic domain of length L:
//
//     rho_t + ( rho * s_x  -  r * rho^2 * rho_x )_x = 0        (conservation of animals)
//     s - s_xx = rho                                           (s = K*rho, K = exp(-|x|)/2)
//
// Written by Claude (AI).

// --- the sensed density s ---------------------------------------------------------------
// Returns a function that solves s - s_xx = rho on a periodic grid with n cells of size dx.
// The matrix is "cyclic tridiagonal" and never changes, so it is factorised only once
// (Thomas algorithm plus the Sherman-Morrison correction for the two corner entries).
function makeSensor(n, dx) {
  const off = -1 / (dx * dx);
  const main = 1 + 2 / (dx * dx);
  const gamma = -main;

  const diag = new Float64Array(n).fill(main);
  diag[0] = main - gamma;
  diag[n - 1] = main - (off * off) / gamma;

  const upper = new Float64Array(n);
  const pivot = new Float64Array(n);
  pivot[0] = 1 / diag[0];
  upper[0] = off * pivot[0];
  for (let i = 1; i < n; i++) {
    pivot[i] = 1 / (diag[i] - off * upper[i - 1]);
    upper[i] = off * pivot[i];
  }

  function thomas(rhs, out) {
    out[0] = rhs[0] * pivot[0];
    for (let i = 1; i < n; i++) out[i] = (rhs[i] - off * out[i - 1]) * pivot[i];
    for (let i = n - 2; i >= 0; i--) out[i] -= upper[i] * out[i + 1];
  }

  const corner = new Float64Array(n);
  corner[0] = gamma;
  corner[n - 1] = off;
  const z = new Float64Array(n);
  thomas(corner, z);
  const denom = 1 + z[0] + (off * z[n - 1]) / gamma;

  return function sense(rho, s) {
    thomas(rho, s);
    const f = (s[0] + (off * s[n - 1]) / gamma) / denom;
    for (let i = 0; i < n; i++) s[i] -= f * z[i];
  };
}

// --- time stepping ------------------------------------------------------------------------
// Explicit finite volumes. What leaves one cell enters its neighbour, so mass is conserved.
// "Upwind": each face carries the density of the cell the animals are coming from.
function makeSimulation(rho0, L, r) {
  const n = rho0.length;
  const dx = L / n;
  const sense = makeSensor(n, dx);
  const rho = Float64Array.from(rho0);
  const s = new Float64Array(n);
  const vel = new Float64Array(n);  // velocity at the face between cell i and cell i+1
  const flux = new Float64Array(n);
  let t = 0;
  let passed = 0;  // animals that have crossed x = 0 rightwards (used to follow individuals)
  sense(rho, s);

  function advanceTo(target) {
    while (t < target - 1e-12) {
      let vmax = 0;
      let rmax = 0;
      for (let i = 0; i < n; i++) {
        const j = i + 1 === n ? 0 : i + 1;
        const face = 0.5 * (rho[i] + rho[j]);
        const v = (s[j] - s[i]) / dx - r * face * (rho[j] - rho[i]) / dx;
        vel[i] = v;
        flux[i] = (v > 0 ? rho[i] : rho[j]) * v;
        if (Math.abs(v) > vmax) vmax = Math.abs(v);
        if (rho[i] > rmax) rmax = rho[i];
      }
      // stability limits: spreading (dx^2) and transport (dx)
      const dt = Math.min((0.2 * dx * dx) / (r * rmax * rmax + 1e-9), (0.4 * dx) / (vmax + 1e-9), target - t);
      for (let i = 0; i < n; i++) rho[i] -= (dt / dx) * (flux[i] - flux[i === 0 ? n - 1 : i - 1]);
      passed += dt * flux[n - 1];
      t += dt;
      sense(rho, s);
    }
  }

  // Snapshot of the current state with the quantities used by the checks.
  function snapshot() {
    let mass = 0;
    let energy = 0;  // paper eq. 13:  integral of (r/3) rho^3 - rho * s
    let max = 0;
    for (let i = 0; i < n; i++) {
      mass += rho[i] * dx;
      energy += ((r / 3) * rho[i] ** 3 - rho[i] * s[i]) * dx;
      if (rho[i] > max) max = rho[i];
    }
    return { t, passed, rho: Float64Array.from(rho), s: Float64Array.from(s), mass, energy, max };
  }

  return { advanceTo, snapshot };
}

// --- starting densities -------------------------------------------------------------------
// All of them are functions of x (not of the grid), so a finer grid gets the same start,
// and all are rescaled to have the requested mean density.
function seededRandom(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function initialDensity(shape, n, L, mean) {
  const x = Array.from({ length: n }, (_, i) => (L / n) * (i + 0.5));
  const step = (u) => 0.5 * (1 + Math.tanh(u));       // smooth 0 -> 1 edge
  let f;
  if (shape === "noise") {
    const rand = seededRandom(7);
    const waves = Array.from({ length: 8 }, () => ({ a: rand() - 0.5, p: 2 * Math.PI * rand() }));
    f = x.map((xi) => 1 + 0.02 * waves.reduce((sum, w, k) => sum + w.a * Math.cos((2 * Math.PI * (k + 1) * xi) / L + w.p), 0));
  } else if (shape === "gap") {
    f = x.map((xi) => 1 - 0.95 * (step(xi - 0.35 * L) - step(xi - 0.65 * L)));
  } else if (shape === "wave") {
    return Float64Array.from(x, (xi) => mean + 1e-4 * Math.cos((2 * Math.PI * 3 * xi) / L));
  } else if (shape === "clump") {
    f = x.map((xi) => Math.exp(-(((xi - L / 2) / 3) ** 2)));
  } else if (shape === "block") {                       // lopsided on purpose
    const a = 0.1875 * L;
    const b = 0.75 * L;
    f = x.map((xi) => (step(xi - a) - step(xi - b)) * (0.8 + (0.4 * (xi - a)) / (b - a)));
  } else {                                              // "groups": two unequal groups
    f = x.map((xi) => Math.exp(-(((xi - 0.38 * L) / 2) ** 2)) + 0.6 * Math.exp(-(((xi - 0.62 * L) / 2) ** 2)));
  }
  const avg = f.reduce((a, b) => a + b, 0) / n;
  return Float64Array.from(f, (v) => (v * mean) / avg);
}

// --- exact resting clump (whole line) -----------------------------------------------------
// A clump at rest with peak density m obeys, on the region where rho > 0,
//     (r rho rho')^2 = P(rho) = r^2 rho^4/4 - 2 r rho^3/3 + r lam rho^2 + lam^2 ,
// where lam is fixed by rho' = 0 at the peak. Integrating dx = r rho d rho / sqrt(P) gives x(rho).
// The substitution rho = m - tau^2 removes the singularity at the peak.
function clumpFromPeak(m, r, steps = 4000) {
  const lam = (-r * m * m + Math.sqrt((8 * r * m ** 3) / 3)) / 2;
  const dTau = Math.sqrt(m) / steps;
  const rhoTab = [m];
  const xTab = [0];
  let x = 0;
  let mass = 0;
  for (let k = 0; k < steps; k++) {
    const tau = (k + 0.5) * dTau;
    const v = m - tau * tau;
    const P = (r * r * v ** 4) / 4 - (2 * r * v ** 3) / 3 + r * lam * v * v + lam * lam;
    const dx = ((r * v) / Math.sqrt(P)) * 2 * tau * dTau;
    x += dx;
    mass += 2 * v * dx;                                 // both halves
    rhoTab.push(m - ((k + 1) * dTau) ** 2);
    xTab.push(x);
  }
  return { peak: m, mass, halfWidth: x, rhoTab, xTab };
}

// Find the peak that gives the wanted mass (bisection), and return the profile.
function exactClump(mass, r) {
  let lo = 1e-6;
  let hi = (1.5 / r) * (1 - 1e-9);
  for (let k = 0; k < 50; k++) {
    const mid = (lo + hi) / 2;
    if (clumpFromPeak(mid, r).mass < mass) lo = mid;
    else hi = mid;
  }
  return clumpFromPeak(lo, r);
}

// Density of the exact clump at distance d from its centre.
function clumpValue(clump, d) {
  const { xTab, rhoTab, halfWidth } = clump;
  if (d >= halfWidth) return 0;
  let lo = 0;
  let hi = xTab.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xTab[mid] <= d) lo = mid;
    else hi = mid;
  }
  const w = (d - xTab[lo]) / (xTab[hi] - xTab[lo]);
  return rhoTab[lo] + w * (rhoTab[hi] - rhoTab[lo]);
}
