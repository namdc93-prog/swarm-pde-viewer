// Rebuilds the table of numerical checks in the report, with the same solver as the viewer.
// Written by Claude (AI).

const pause = () => new Promise((resolve) => setTimeout(resolve, 0));

// Run one case and return the first and the last state.
function solve({ shape, r, mean, L, N, T }) {
  const sim = makeSimulation(initialDensity(shape, N, L, mean), L, r);
  const first = sim.snapshot();
  sim.advanceTo(T);
  return { first, last: sim.snapshot() };
}

// Growth rate of the third Fourier mode, measured from how much its amplitude grew.
function growthRate(c) {
  const { first, last } = solve(c);
  const q = (2 * Math.PI * 3) / c.L;
  const amplitude = (f) => {
    let a = 0;
    let b = 0;
    f.rho.forEach((v, i) => {
      const x = ((i + 0.5) * c.L) / c.N;
      a += v * Math.cos(q * x);
      b += v * Math.sin(q * x);
    });
    return (2 * Math.hypot(a, b)) / c.N;
  };
  return Math.log(amplitude(last) / amplitude(first)) / c.T;
}

const q3 = (2 * Math.PI * 3) / 20;
const clump = (M) => ({ shape: "clump", r: 1, mean: M / 30, L: 30, N: 320, T: 300 });

const CASES = [
  { name: "growth rate, r = 1, mean 0.3, third mode", c: { shape: "wave", r: 1, mean: 0.3, L: 20, N: 200, T: 10 },
    predicted: () => (0.3 * q3 * q3 * (1 / (1 + q3 * q3) - 0.3)).toFixed(4), computed: (c) => growthRate(c).toFixed(4) },
  { name: "large-swarm density, r = 1 (mean 0.565)", c: { shape: "block", r: 1, mean: 0.565, L: 80, N: 320, T: 2000 },
    predicted: () => (1.5).toFixed(3), computed: (c) => solve(c).last.max.toFixed(3) },
  { name: "large-swarm density, r = 2 (mean 0.565)", c: { shape: "block", r: 2, mean: 0.565, L: 80, N: 320, T: 6000 },
    predicted: () => (0.75).toFixed(3), computed: (c) => solve(c).last.max.toFixed(3) },
  { name: "resting clump peak, mass 2.51", c: clump(2.51),
    predicted: () => exactClump(2.51, 1).peak.toFixed(3), computed: (c) => solve(c).last.max.toFixed(3) },
  { name: "resting clump peak, mass 7", c: clump(7),
    predicted: () => exactClump(7, 1).peak.toFixed(3), computed: (c) => solve(c).last.max.toFixed(3) },
];

// Behaviour for r·mean between 1 and 1.5 and above 1.5: spread of the final density (max - min).
for (const mean of [1.15, 1.7]) {
  for (const [shape, start] of [["noise", "small noise"], ["gap", "large gap"]]) {
    CASES.push({ name: `r·mean = ${mean}, ${start}: final max − min`, c: { shape, r: 1, mean, L: 80, N: 320, T: 600 },
      predicted: () => (mean === 1.15 && shape === "gap" ? "stays apart" : "evens out"),
      computed: (c) => { const f = solve(c).last; return (f.max - Math.min(...f.rho)).toFixed(3); } });
  }
}

(async () => {
  const table = document.getElementById("results");
  for (const k of CASES) {
    const row = table.insertRow();
    const cells = [k.name, k.c.N, k.c.L, k.c.T, k.predicted(), "running…"].map((text) => {
      const td = row.insertCell();
      td.textContent = text;
      return td;
    });
    await pause();
    cells[5].textContent = k.computed(k.c);
    await pause();
  }
  document.getElementById("state").textContent = "Done.";
})();
