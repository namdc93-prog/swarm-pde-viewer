# How a swarm forms: an animal aggregation PDE

Web viewer for the 1D aggregation model of Topaz, Bertozzi and Lewis
([arXiv:q-bio/0504001](https://arxiv.org/abs/q-bio/0504001), eq. 9):

    rho_t + ( rho s_x - r rho^2 rho_x )_x = 0,     s - s_xx = rho,     periodic in x

Homeworks 1 and 2, MECH0790 (Physics-Aware Deep Learning).

## Run it

Open `index.html` in a browser. There is nothing to install and nothing to build.
The numerical solution is computed in the browser.

## Files

| File | Contents |
|---|---|
| `solver.js` | sensing equation, finite-volume time stepping, starting shapes, exact resting clump |
| `fish.js` | the density drawn as fish that move with the model's velocity |
| `app.js` | controls, checks and charts |
| `index.html` | page layout |
| `compare.js` | Homework 2: neural-network solutions beside the numerical one |
| `solutions/*.json` | the trained networks' solutions |
| `check.html`, `check.js` | rebuild the table of numerical checks |

## Method

- Cell-centred finite volumes with upwind fluxes and explicit time steps, so the number of
  animals is conserved to round-off.
- `s - s_xx = rho` is a cyclic tridiagonal system, solved directly at every step.
- The time step satisfies `dt <= 0.2 dx^2 / (r max(rho)^2)` and `dt <= 0.4 dx / max|velocity|`.

## Using it

Pick a situation at the top and it plays by itself. Click a fish to see the two parts of its velocity:
the pull toward others (`s_x`) and the push away from crowding (`-r rho rho_x`). The two sliders change
crowd avoidance `r` and mean density. The four badges show the checks; their numbers, the other
charts, the data and the remaining settings are in the panels below.

## The fish

Above the density chart, the same density is drawn as fish. Their positions come from the solution:
a fish moving with the velocity `s_x - r rho rho_x` always has the same number of animals between
itself and `x = 0`, apart from those that have flowed through `x = 0`. The shape, the tail beat and
the up-down position are only illustration. The paper's model is not specific to fish.

## Reproducing the numbers

Open `check.html` in a browser. It runs `solver.js` itself for the table of numerical checks in the
report and prints each value with its grid `N`, domain length `L` and end time `T`. Nothing to
install; it takes about a minute.

## Checks shown on the page

1. Number of animals is conserved.
2. The energy `E = integral (r/3) rho^3 - rho s` never increases (paper eq. 13).
3. A result worked out by hand (the test cases): large-swarm density `3/(2r)`,
   exact shape of a resting clump, growth rate of a small wave.
4. Grid halving: the same run with N/2 cells.

## Homework 2: neural-network solvers

One fixed case (two swarms merge, `r = 1`, mean 0.3, `L = 30`, 160 cells, `t` from 0 to 60). The numerical
solution is computed in the browser; the networks (tanh MLP, 4 layers of 64) were trained on `t <= 50` with
PyTorch, so `t > 50` is held out.

| solver | trained with |
|---|---|
| MLP surface fitting | 2000 data points |
| PINN physics only | equation, initial and periodic conditions |
| PINN data + physics | 200 data points and the above |
| MLP surface fitting (200 points) | the same 200 data points only, for a fair comparison |

Solution file format (JSON): `solver` (name), `x` (160 cell centres), `t` (times), `rho` and `s`
(one list of 160 values per time); optionally `t_train_max`, `data_points`, `seed`, `case`. Any file in this
format, such as a snapshot saved during training, can be opened with the button on the page.
The comparison also draws one tank of fish per solution (the fish of `fish.js`): the right number of fish is 60,
and red fish are where the numerical solution has no animals.
Opening `index.html` straight from disk cannot read `solutions/`; serve the folder (`python -m http.server`).

## Limits

- The model cannot make a group migrate, and it is not fitted to animal data.
- Late in a run, separate swarms drift together very slowly; where they end up then depends
  on the grid, and check 4 reports it.

## AI use

The code and this file were written by Claude (AI).
