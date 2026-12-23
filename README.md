# How a swarm forms: an animal aggregation PDE

Web viewer for the 1D aggregation model of Topaz, Bertozzi and Lewis
([arXiv:q-bio/0504001](https://arxiv.org/abs/q-bio/0504001), eq. 9):

    rho_t + ( rho s_x - r rho^2 rho_x )_x = 0,     s - s_xx = rho,     periodic in x

Homework 1, MECH0790 (Physics-Aware Deep Learning).

## Run it

Open `index.html` in a browser. There is nothing to install and nothing to build.
Everything is computed in the browser.

## Files

| File | Contents |
|---|---|
| `solver.js` | sensing equation, finite-volume time stepping, starting shapes, exact resting clump |
| `app.js` | controls, checks and charts |
| `index.html` | page layout |

## Method

- Cell-centred finite volumes with upwind fluxes and explicit time steps, so the number of
  animals is conserved to round-off.
- `s - s_xx = rho` is a cyclic tridiagonal system, solved directly at every step.
- The time step satisfies `dt <= 0.2 dx^2 / (r max(rho)^2)` and `dt <= 0.4 dx / max|velocity|`.

## Checks shown on the page

1. Number of animals is conserved.
2. The energy `E = integral (r/3) rho^3 - rho s` never increases (paper eq. 13).
3. A result worked out by hand (presets beginning with "Check"): large-swarm density `3/(2r)`,
   exact shape of a resting clump, growth rate of a small wave.
4. Grid halving: the same run with N/2 cells.

## Limits

- The model cannot make a group migrate, and it is not fitted to animal data.
- Late in a run, separate swarms drift together very slowly; where they end up then depends
  on the grid, and check 4 reports it.

## AI use

The code and this file were written by Claude (AI).
