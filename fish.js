// The density drawn as a school of fish. Written by Claude (AI).
//
// Where the fish are is not invented. In one dimension a tracer that moves with the model's own
// velocity, dX/dt = s_x - r rho rho_x, keeps a fixed amount of density behind it:
//
//     integral of rho from 0 to X(t)  =  its value at t = 0  +  what has flowed in through x = 0.
//
// So each fish is found directly from the density, with no extra time stepping. Only the drawing
// is decoration: the fish shape, the tail beat and the up-down position have no meaning.

// Positions (in 0..L) of `count` fish that each carry the same share of the animals.
function fishPositions(frame, L, count) {
  const n = frame.rho.length;
  const dx = L / n;
  const behind = new Float64Array(n + 1);      // animals between 0 and each cell face
  for (let i = 0; i < n; i++) behind[i + 1] = behind[i] + Math.max(0, frame.rho[i]) * dx;
  const M = behind[n];

  return Array.from({ length: count }, (_, k) => {
    const q = ((((k + 0.5) / count) * M + frame.passed) % M + M) % M;
    let lo = 0;
    let hi = n;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (behind[mid] <= q) lo = mid;
      else hi = mid;
    }
    const inCell = behind[lo + 1] - behind[lo];
    return (lo + (inCell > 0 ? (q - behind[lo]) / inCell : 0.5)) * dx;
  });
}

// Mean speed of every fish between two frames, taking the short way round the periodic domain.
function fishSpeeds(before, after, L, count) {
  const a = fishPositions(before, L, count);
  const b = fishPositions(after, L, count);
  const dt = after.t - before.t;
  return a.map((x, k) => {
    let d = b[k] - x;
    d -= L * Math.round(d / L);
    return dt > 0 ? d / dt : 0;
  });
}

// One fish, nose towards +x when heading = 1. `bend` moves the tail, -1..1.
function drawOneFish(g, x, y, size, heading, bend, body, eye) {
  g.save();
  g.translate(x, y);
  g.scale(heading * size, size);
  g.fillStyle = body;
  g.beginPath();                                // body
  g.moveTo(8, 0);
  g.bezierCurveTo(4, -5, -3, -4, -6, 0);
  g.bezierCurveTo(-3, 4, 4, 5, 8, 0);
  g.fill();
  g.beginPath();                                // tail
  g.moveTo(-5, 0);
  g.lineTo(-10, -3.5 + 2.5 * bend);
  g.lineTo(-10, 3.5 + 2.5 * bend);
  g.closePath();
  g.fill();
  g.fillStyle = eye;
  g.beginPath();
  g.arc(4.5, -1, 1, 0, 2 * Math.PI);
  g.fill();
  g.restore();
}

// The two parts of the velocity at position x, built from the same face values the solver uses.
function velocityTerms(frame, L, r, x) {
  const n = frame.rho.length;
  const dx = L / n;
  const at = (j) => {                               // face between cell j and cell j+1
    const a = ((j % n) + n) % n;
    const b = (a + 1) % n;
    return {
      pull: (frame.s[b] - frame.s[a]) / dx,
      push: (-r * 0.5 * (frame.rho[a] + frame.rho[b]) * (frame.rho[b] - frame.rho[a])) / dx,
    };
  };
  const u = x / dx - 1;
  const i = Math.floor(u);
  const w = u - i;
  const left = at(i);
  const right = at(i + 1);
  return { pull: (1 - w) * left.pull + w * right.pull, push: (1 - w) * left.push + w * right.push };
}

// A horizontal arrow of signed length `len` starting at (x, y), with a short name at its tip.
function drawArrow(g, x, y, len, color, name, width) {
  g.strokeStyle = color;
  g.fillStyle = color;
  g.lineWidth = 3;
  const way = len < 0 ? -1 : 1;
  const tip = Math.min(width - 4, Math.max(4, x + len));
  if (Math.abs(tip - x) >= 5) {
    g.beginPath();
    g.moveTo(x, y);
    g.lineTo(tip - way * 6, y);
    g.stroke();
    g.beginPath();
    g.moveTo(tip, y);
    g.lineTo(tip - way * 8, y - 5);
    g.lineTo(tip - way * 8, y + 5);
    g.closePath();
    g.fill();
  }
  const room = way > 0 ? width - tip : tip;
  g.textBaseline = "middle";
  g.textAlign = (way > 0) === (room > 40) ? "left" : "right";
  g.fillText(name, tip + (room > 40 ? way : -way) * 5, room > 40 ? y : y - 10);
}
