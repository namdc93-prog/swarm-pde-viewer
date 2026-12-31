"""PINN 결과를 MLP(데이터 200점)와 비교해 그린다. Claude(AI)가 작성.

실행:  python plot_pinn.py
"""
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from train_mlp import OUT, T_TRAIN, make_data

PINN = OUT / "pinn"
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

times, x, inputs, outputs = make_data()
truth = outputs[:, 0].reshape(len(times), len(x))
extent = [x[0], x[-1], times[0], times[-1]]

mlp = np.array(json.loads((OUT / "mlp_ai_scarce.json").read_text(encoding="utf-8"))["rho"])
NAMES = {"phys_col50": "물리만, 배치점 0~50", "both_col50": "데이터+물리, 배치점 0~50",
         "phys_col60": "물리만, 배치점 0~60", "both_col60": "데이터+물리, 배치점 0~60"}
preds = {"MLP (데이터 200점만)": mlp}
for key, label in NAMES.items():
    preds[label] = np.load(PINN / f"{key}_seed0_pred.npy")[:, 0].reshape(truth.shape)
runs = {key: [json.loads((PINN / f"{key}_seed{s}.json").read_text(encoding="utf-8"))
              for s in (0, 1, 2)] for key in NAMES}


def save(fig, name):
    (OUT / "backup").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(PINN / f"{name}.{ext}", dpi=300)
        shutil.copy(PINN / f"{name}.{ext}", OUT / "backup" / f"pinn_{name}.{ext}")


# 1) 6패널: 해(위)와 오차(아래), seed 0
fig, ax = plt.subplots(2, 6, figsize=(19, 6.5), sharex=True, sharey=True, layout="constrained")
for j, (title, field) in enumerate([("수치해 (정답)", truth)] + list(preds.items())):
    top = ax[0, j].imshow(field, origin="lower", aspect="auto", extent=extent, vmin=0, vmax=1.3)
    ax[0, j].set_title(title, fontsize=11)
    bottom = ax[1, j].imshow(np.abs(field - truth), origin="lower", aspect="auto",
                             extent=extent, cmap="magma", vmin=0, vmax=0.3)
    for row in (0, 1):
        ax[row, j].axhline(T_TRAIN, color="white", ls="--", lw=1)
    ax[1, j].set_xlabel("x")
ax[0, 0].set_ylabel("t")
ax[1, 0].set_ylabel("t")
fig.suptitle("신경망: AI 추측 설정 (폭 64, 깊이 4, 학습률 0.001)")
fig.colorbar(top, ax=ax[0], label="밀도 ρ")
fig.colorbar(bottom, ax=ax[1], label="|오차| (0.3 이상은 같은 색)")
save(fig, "maps")

# 2) 시간에 따른 상대오차
fig, axis = plt.subplots(figsize=(9, 4.2), layout="constrained")
styles = [("k", "-"), ("C0", "-"), ("C1", "-"), ("C0", "--"), ("C1", "--")]
for (label, field), (color, ls) in zip(preds.items(), styles):
    err = np.linalg.norm(field - truth, axis=1) / np.linalg.norm(truth, axis=1)
    axis.semilogy(times, err, color=color, ls=ls, label=label)
axis.axvspan(T_TRAIN, times[-1], color="0.9")
axis.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
axis.set_xlabel("t (회색: 외삽 구간)")
axis.set_ylabel("ρ 상대오차 (seed 0)")
axis.legend(fontsize=8)
save(fig, "error_time")

# 3) 학습 중 손실 항, 수치해 대비 오차, 항별 기울기 크기 (seed 0)
TERMS = {"res_rho": "잔차 (ρ 식)", "res_s": "잔차 (s 식)", "ic": "초기조건",
         "bc": "경계조건", "data": "데이터"}
fig, ax = plt.subplots(3, 4, figsize=(16, 9), sharex=True, sharey="row", layout="constrained")
for j, (key, title) in enumerate(NAMES.items()):
    history = runs[key][0]["history"]
    step = [h["step"] for h in history]
    for i, (term, label) in enumerate(TERMS.items()):
        if term in history[0]:
            ax[0, j].semilogy(step, [h[term] for h in history], color=f"C{i}", label=label)
            ax[2, j].semilogy(step, [h["grad_" + term] for h in history], color=f"C{i}", label=label)
    ax[1, j].semilogy(step, [h["err_interp"] for h in history], color="k", label="내삽")
    ax[1, j].semilogy(step, [h["err_extrap"] for h in history], color="0.6", label="외삽")
    ax[0, j].set_title(title, fontsize=11)
    ax[2, j].set_xlabel("학습 스텝")
for i, name in enumerate(["손실 항", "ρ 상대오차", "항별 기울기 크기"]):
    ax[i, 0].set_ylabel(name)
    ax[i, 0].yaxis.set_major_formatter(lambda v, _: f"{v:g}")
ax[0, 1].legend(fontsize=8)
ax[1, 0].legend(fontsize=8)
save(fig, "training")

# 4) 표: 3번 평균과 범위, 마지막 손실 항
for key, label in NAMES.items():
    for metric in ("err_interp", "err_extrap"):
        a = [r[metric] for r in runs[key]]
        print(f"{label:22s} {metric}: {np.mean(a):.3f} [{min(a):.3f}, {max(a):.3f}]")
    last = runs[key][0]["history"][-1]
    print("   last terms (seed0):", {t: f"{last[t]:.1e}" for t in TERMS if t in last})
