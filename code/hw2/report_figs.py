"""HW2 보고서(PDF)용 작은 그림 3장. Claude(AI)가 작성.

실행:  python report_figs.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from train_mlp import L, OUT, T_TRAIN, make_data, make_net
from train_pinn import DEPTH, PINN, WIDTH, fields_of, residuals

DEST = OUT.parent / "보고서"
DEST.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 6.8, "axes.titlesize": 7.2, "legend.fontsize": 6, "lines.linewidth": 1.1,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})

times, x, inputs, outputs = make_data()
truth = outputs[:, 0].reshape(len(times), len(x))
dx = x[1] - x[0]
extent = [0, L, times[0], times[-1]]
COLOR = {"MLP, 2000 points": "C0", "MLP, 200 points": "0.45", "physics only": "C1", "data + physics": "C2"}


def mlp(name):
    return np.array(json.loads((OUT / f"mlp_{name}.json").read_text(encoding="utf-8"))["rho"])


def pinn(name):
    return np.load(PINN / f"{name}_seed0_pred.npy")[:, 0].reshape(truth.shape)


pred = {"MLP, 2000 points": mlp("ai_full"), "MLP, 200 points": mlp("ai_scarce"),
        "physics only": pinn("phys_col50"), "data + physics": pinn("both_col50")}


def heat(ax, field, title, error=True):
    im = ax.imshow(field, origin="lower", aspect="auto", extent=extent,
                   cmap="magma" if error else "viridis", vmin=0, vmax=0.3 if error else 1.3)
    ax.axhline(T_TRAIN, color="white", ls="--", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel("x")
    return im


def error_curves(ax, names):
    for name in names:
        err = np.linalg.norm(pred[name] - truth, axis=1) / np.linalg.norm(truth, axis=1)
        ax.semilogy(times, err, color=COLOR[name], label=name)
    ax.axvspan(T_TRAIN, times[-1], color="0.9")
    ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:g}%")
    ax.set_title("relative error of ρ at each time")
    ax.set_xlabel("t   (grey: held out)")


def colorbar(fig, im, ax):
    bar = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
    bar.ax.tick_params(labelsize=6)


# ---- Part A ----
fig, ax = plt.subplots(1, 4, figsize=(7.2, 1.75), layout="constrained", width_ratios=[1, 1, 1, 1.35])
a = heat(ax[0], truth, "numerical ρ(x, t)", error=False)
colorbar(fig, a, ax[0])
heat(ax[1], np.abs(pred["MLP, 2000 points"] - truth), "|error|, MLP 2000 points")
b = heat(ax[2], np.abs(pred["MLP, 200 points"] - truth), "|error|, MLP 200 points")
colorbar(fig, b, ax[2])
ax[0].set_ylabel("t")
error_curves(ax[3], ["MLP, 2000 points", "MLP, 200 points"])
ax[3].legend(loc="upper center")
fig.savefig(DEST / "fig1.png", dpi=300)

# ---- Part B ----
fig, ax = plt.subplots(1, 4, figsize=(7.2, 1.75), layout="constrained", width_ratios=[1, 1, 1.35, 1.1])
heat(ax[0], np.abs(pred["physics only"] - truth), "|error|, physics only")
b = heat(ax[1], np.abs(pred["data + physics"] - truth), "|error|, data + physics")
colorbar(fig, b, ax[1])
ax[0].set_ylabel("t")
error_curves(ax[2], ["MLP, 200 points", "physics only", "data + physics"])
ax[2].legend(loc="center", bbox_to_anchor=(0.57, 0.48))
for name in ("MLP, 200 points", "physics only", "data + physics"):
    ax[3].plot(times, pred[name].sum(axis=1) * dx, color=COLOR[name])
ax[3].plot(times, truth.sum(axis=1) * dx, "k:")
ax[3].axvspan(T_TRAIN, times[-1], color="0.9")
ax[3].set_title("total animals (true: 9)")
ax[3].set_xlabel("t")
fig.savefig(DEST / "fig2.png", dpi=300)

# ---- Part C ----
history = json.loads((PINN / "phys_col50_seed0.json").read_text(encoding="utf-8"))["history"]
steps = [h["step"] for h in history]
TERMS = {"res_rho": "ρ equation", "res_s": "s equation", "ic": "initial", "bc": "periodic"}

fig, ax = plt.subplots(2, 3, figsize=(7.2, 3.5), layout="constrained")
for key, label in TERMS.items():
    ax[0, 0].semilogy(steps, [h[key] for h in history], label=label, lw=0.8)
    ax[0, 1].semilogy(steps, [h["grad_" + key] for h in history], label=label, lw=0.8)
ax[0, 0].set_title("(a) loss terms, physics only")
ax[0, 1].set_title("(b) gradient size of each term")
ax[0, 0].legend(ncols=2)
for a_ in ax[0, :2]:
    a_.set_xlabel("training step")

SNAP = PINN / "rerun400" / "snapshots"
if not (SNAP / "both_col50_step20000.json").exists():
    SNAP = PINN / "snapshots"
snaps = {}
for name in ("phys_col50", "both_col50"):
    files = sorted(SNAP.glob(f"{name}_step*.json"))
    snaps[name] = [(int(f.stem.split("step")[1]), json.loads(f.read_text(encoding="utf-8"))) for f in files]
    snaps[name] = [(s, d) for s, d in snaps[name] if s > 0]
print("snapshot folder:", SNAP.name, "| spacing:", snaps["phys_col50"][1][0] - snaps["phys_col50"][0][0])

BANDS = {"0–3 waves": slice(0, 4), "4–8 waves": slice(4, 9), "9 or more": slice(9, None)}
curves = {k: [] for k in BANDS}
for step, d in snaps["phys_col50"]:
    t, rho = np.array(d["t"]), np.array(d["rho"])
    keep = t <= T_TRAIN
    ref = truth[np.isin(times, t)][keep]
    e_hat, ref_hat = np.fft.rfft(rho[keep] - ref, axis=1), np.fft.rfft(ref, axis=1)
    for k, band in BANDS.items():
        curves[k].append(np.linalg.norm(e_hat[:, band]) / np.linalg.norm(ref_hat[:, band]))
for k, v in curves.items():
    ax[0, 2].semilogy([s for s, _ in snaps["phys_col50"]], v, label=k)
ax[0, 2].set_title("(c) error by wavelength, physics only")
ax[0, 2].set_xlabel("training step")
ax[0, 2].yaxis.set_major_formatter(lambda v, _: f"{v:g}")
ax[0, 2].yaxis.set_minor_formatter(lambda v, _: f"{v:g}" if f"{v:e}"[0] in "25" else "")
ax[0, 2].tick_params(axis="y", which="minor", labelsize=6)
ax[0, 2].legend()

i20 = int(np.argmin(abs(times - 20)))
ax[1, 0].plot(x, truth[i20], "k:", label="numerical")
for name in ("physics only", "data + physics"):
    ax[1, 0].plot(x, pred[name][i20], color=COLOR[name], label=name)
ax[1, 0].set_title("(d) profile at t = 20")
ax[1, 0].set_xlabel("x")
ax[1, 0].set_ylim(top=1.55)
ax[1, 0].legend(loc="upper right")


def edge_width(profile):
    """큰 떼 왼쪽 가장자리에서 최댓값의 10%에서 90%까지의 거리. 10% 아래로 안 내려가면 nan."""
    top = profile.max()
    fine = np.linspace(x[0], x[int(np.argmax(profile))], 2000)
    values = np.interp(fine, x, profile)
    low = np.flatnonzero(values < 0.1 * top)
    high = np.flatnonzero(values < 0.9 * top)
    return float(fine[high[-1]] - fine[low[-1]]) if low.size and high.size else np.nan


for name, label in (("phys_col50", "physics only"), ("both_col50", "data + physics")):
    widths = [edge_width(np.array(d["rho"])[np.array(d["t"]) == 20][0]) for _, d in snaps[name]]
    ax[1, 1].plot([s for s, _ in snaps[name]], widths, color=COLOR[label], label=label)
    print(label, "final edge width", round(widths[-1], 2))
ax[1, 1].axhline(edge_width(truth[i20]), color="k", ls=":")
ax[1, 1].set_title("(e) edge width at t = 20 (dotted: true)")
ax[1, 1].set_xlabel("training step")
ax[1, 1].legend()

inside = times <= T_TRAIN
net = make_net(WIDTH, DEPTH)
net.load_state_dict(torch.load(PINN / "both_col50_seed0.pt", weights_only=True))
tt, xx = np.meshgrid(times[inside], x, indexing="ij")
a_ = torch.tensor(xx.ravel(), dtype=torch.float32, requires_grad=True)
b_ = torch.tensor(tt.ravel(), dtype=torch.float32, requires_grad=True)
r = np.abs(residuals(fields_of(net), a_, b_)[0].detach().numpy().reshape(tt.shape))
im = ax[1, 2].imshow(r, origin="lower", aspect="auto", extent=[0, L, 0, T_TRAIN], cmap="magma",
                     norm=matplotlib.colors.LogNorm(1e-4, 1e-1))
ax[1, 2].contour(x, times[inside], truth[inside], levels=[0.05], colors="cyan", linewidths=0.4)
ax[1, 2].set_title("(f) |residual|, data + physics")
ax[1, 2].set_xlabel("x   (cyan: true swarm edges)")
bar = fig.colorbar(im, ax=ax[1, 2], pad=0.02, format=lambda v, _: f"{v:g}")
bar.ax.tick_params(labelsize=6)
fig.savefig(DEST / "fig3.png", dpi=300)
print("saved to", DEST)
