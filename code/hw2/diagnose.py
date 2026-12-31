"""HW2 Part C: PINN 병리 진단 그래프. Claude(AI)가 작성.

실행:  python diagnose.py
"""
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from train_mlp import L, OUT, STEPS, T_TRAIN, make_data, make_net, rel_error, scale, split
from train_pinn import DEPTH, LR, PINN, WIDTH, fields_of, predict, residuals

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

times, x, inputs, outputs = make_data()
truth = outputs[:, 0].reshape(len(times), len(x))
inside = times <= T_TRAIN
dx = x[1] - x[0]


def save(fig, name):
    (OUT / "backup").mkdir(parents=True, exist_ok=True)   # 새로 받은 저장소에는 이 폴더가 없다
    for ext in ("png", "pdf"):
        fig.savefig(PINN / f"diag_{name}.{ext}", dpi=300)
        shutil.copy(PINN / f"diag_{name}.{ext}", OUT / "backup" / f"pinn_diag_{name}.{ext}")


def load_net(name):
    net = make_net(WIDTH, DEPTH)
    net.load_state_dict(torch.load(PINN / f"{name}_seed0.pt", weights_only=True))
    return net


def accurate_mlp():
    """비교용: 방정식을 전혀 쓰지 않았지만 정확한 신경망 (Part A의 AI 추측, 2000점, seed 0)."""
    torch.manual_seed(0)
    _, pool, _ = split(inputs)
    train = np.random.default_rng(100).permutation(pool)[:2000]
    X = torch.tensor(scale(inputs), dtype=torch.float32)[train]
    Y = torch.tensor(outputs, dtype=torch.float32)[train]
    net = make_net(WIDTH, DEPTH)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=LR / 10)
    for _ in range(STEPS):
        opt.zero_grad()
        torch.mean((net(X) - Y) ** 2).backward()
        opt.step()
        sched.step()
    return net


def residual_map(net):
    """학습 구간 격자에서 rho 식의 잔차. 모양 (시각, 칸)."""
    tt, xx = np.meshgrid(times[inside], x, indexing="ij")
    xs = torch.tensor(xx.ravel(), dtype=torch.float32, requires_grad=True)
    ts = torch.tensor(tt.ravel(), dtype=torch.float32, requires_grad=True)
    r1, _ = residuals(fields_of(net), xs, ts)
    return r1.detach().numpy().reshape(tt.shape)


# 가장자리: 정답의 rho가 0.05를 지나는 곳에서 1(감지 거리) 이내
crossing = (truth[inside] > 0.05) != (np.roll(truth[inside], -1, axis=1) > 0.05)
near = np.zeros_like(crossing)
for k in range(-int(round(1 / dx)), int(round(1 / dx)) + 1):
    near |= np.roll(crossing, k, axis=1)

nets = {"정확한 MLP (방정식 미사용)": accurate_mlp(),
        "물리만 (0~50)": load_net("phys_col50"),
        "데이터+물리 (0~50)": load_net("both_col50")}
residual = {k: residual_map(v) for k, v in nets.items()}
pred = {k: predict(v, inputs)[:, 0].reshape(truth.shape) for k, v in nets.items()}

# ---- 그림 1: 잔차 지도 (작은 영역 놓침) ----
fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
extent = [x[0], x[-1], 0, T_TRAIN]
print(f"가장자리 근처가 차지하는 면적: {near.mean():.1%}")
for a, (name, r) in zip(ax, residual.items()):
    err = rel_error(pred[name][inside], truth[inside])
    share = (r[near] ** 2).sum() / (r ** 2).sum()
    im = a.imshow(np.abs(r), origin="lower", aspect="auto", extent=extent, cmap="magma",
                  norm=matplotlib.colors.LogNorm(1e-4, 1e-1))
    a.contour(x, times[inside], truth[inside], levels=[0.05], colors="cyan", linewidths=0.6)
    rms = np.sqrt((r ** 2).mean())
    a.set_title(f"{name}\nρ 오차 {err:.1%}, 잔차 rms {rms:.4f}", fontsize=10)
    a.set_xlabel("x")
    print(f"{name}: err={err:.3f} residual_rms={rms:.4f} "
          f"rms(t>=3)={np.sqrt((r[times[inside] >= 3] ** 2).mean()):.4f} edge_share={share:.1%}")
ax[0].set_ylabel("t")
fig.colorbar(im, ax=ax, label="|방정식 잔차| (하늘색 선: 정답의 떼 가장자리)",
             format=lambda v, _: f"{v:g}")
save(fig, "residual_map")

# ---- 그림 2: 시간별 오차·잔차·총 개체 수 (인과성) ----
true_rate = np.sqrt((np.gradient(truth[inside], times[1], axis=0) ** 2).mean(axis=1))
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), layout="constrained")
for name in nets:
    err = np.linalg.norm(pred[name] - truth, axis=1) / np.linalg.norm(truth, axis=1)
    ax[0].semilogy(times[inside], err[inside], label=name)
    ax[1].semilogy(times[inside], np.sqrt((residual[name] ** 2).mean(axis=1)), label=name)
    mass = pred[name].sum(axis=1) * dx
    ax[2].plot(times[inside], mass[inside], label=name)
    print(f"{name}: mass at t=0,10,30,50 = "
          f"{[round(float(mass[times == t][0]), 2) for t in (0, 10, 30, 50)]} (정답 9.0)")
ax[1].semilogy(times[inside], true_rate, "k:", label="정답의 변화 속도 |ρ_t|")
ax[2].axhline(9.0, color="k", ls=":", label="정답 (보존)")
for a, title in zip(ax, ["ρ 상대오차", "잔차 rms", "총 개체 수 ∫ρ dx"]):
    a.set_title(title)
    a.set_xlabel("t")
    a.legend(fontsize=8)
for a in ax[:2]:
    a.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
save(fig, "time")

# ---- 그림 3: 파장별 오차 (스펙트럼 편향), 단면과 가장자리 폭 (날카로운 특징) ----
steps = list(range(1000, STEPS + 1, 1000))   # 스냅샷 간격
BANDS = {"긴 파장 (파동 0~3개)": slice(0, 4), "중간 (4~8개)": slice(4, 9), "짧은 파장 (9개 이상)": slice(9, None)}


def snapshot(name, step):
    d = json.loads((PINN / "snapshots" / f"{name}_step{step:05d}.json").read_text(encoding="utf-8"))
    return np.array(d["t"]), np.array(d["rho"])


def edge_width(profile):
    """큰 떼의 왼쪽 가장자리에서 최댓값의 10%에서 90%까지 올라가는 거리."""
    top = profile.max()
    peak = int(np.argmax(profile))
    fine = np.linspace(x[0], x[peak], 2000)
    values = np.interp(fine, x, profile)
    below = lambda level: fine[np.flatnonzero(values < level * top)[-1]] if (values < level * top).any() else np.nan
    return float(below(0.9) - below(0.1))


fig, ax = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
for j, name in enumerate(["phys_col50", "both_col50"]):
    title = {"phys_col50": "물리만", "both_col50": "데이터+물리"}[name]
    band_error = {k: [] for k in BANDS}
    for step in steps:
        t, rho = snapshot(name, step)
        keep = t <= T_TRAIN
        ref = truth[np.isin(times, t)][keep]
        e_hat = np.fft.rfft(rho[keep] - ref, axis=1)
        ref_hat = np.fft.rfft(ref, axis=1)
        for k, band in BANDS.items():
            band_error[k].append(np.linalg.norm(e_hat[:, band]) / np.linalg.norm(ref_hat[:, band]))
    for k, v in band_error.items():
        ax[0, j].semilogy(steps, v, label=k)
    ax[0, j].set_title(f"{title}: 파장별 상대오차")
    ax[0, j].set_xlabel("학습 스텝")
    ax[0, j].yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    ax[0, j].yaxis.set_minor_formatter(lambda v, _: f"{v:g}" if f"{v:e}"[0] in "25" else "")
    ax[0, j].legend(fontsize=8)
    print(name, {k: round(float(v[-1]), 3) for k, v in band_error.items()})

    ax[1, j].plot(x, truth[times == 20][0], "k:", label="정답")
    for step in (1000, 5000, 20000):
        t, rho = snapshot(name, step)
        ax[1, j].plot(x, rho[t == 20][0], label=f"{step} 스텝")
    ax[1, j].set_title(f"{title}: t = 20 단면")
    ax[1, j].set_xlabel("x")
    ax[1, j].legend(fontsize=8)

    widths = []
    for step in steps:
        t, rho = snapshot(name, step)
        widths.append(edge_width(rho[t == 20][0]))
    ax[0, 2].plot(steps, widths, label=title)
    print(name, "edge width at 20000:", round(widths[-1], 2))
ax[0, 2].axhline(edge_width(truth[times == 20][0]), color="k", ls=":", label="정답")
ax[0, 2].set_title("t = 20 가장자리 폭 (10%→90%)")
ax[0, 2].set_xlabel("학습 스텝")
ax[0, 2].legend(fontsize=8)
ax[1, 2].axis("off")
save(fig, "freq_edge")
