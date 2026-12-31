"""train_mlp.py의 결과를 그래프로 그린다. Claude(AI)가 작성."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from train_mlp import OUT, T_TRAIN

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

NAMES = {"mine_full": "학생 추측 (점 100개)", "mine_scarce": "학생 추측 (점 10개)",
         "ai_full": "AI 추측 (점 2000개)", "ai_scarce": "AI 추측 (점 200개)"}


def load(name):
    d = json.loads((OUT / name).read_text(encoding="utf-8"))
    return np.array(d["x"]), np.array(d["t"]), np.array(d["rho"])


x, t, truth = load("numerical.json")
preds = {k: load(f"mlp_{k}.json")[2] for k in NAMES}
extent = [x[0], x[-1], t[0], t[-1]]

# 1) 해(위)와 오차(아래). 점선 위쪽이 학습 때 본 적 없는 시간 구간
fig, ax = plt.subplots(2, 5, figsize=(16, 6.5), sharex=True, sharey=True, layout="constrained")
for j, (title, field) in enumerate([("수치해 (정답)", truth)] + [(NAMES[k], preds[k]) for k in NAMES]):
    top = ax[0, j].imshow(field, origin="lower", aspect="auto", extent=extent, vmin=0, vmax=1.3)
    ax[0, j].set_title(title)
    bottom = ax[1, j].imshow(np.abs(field - truth), origin="lower", aspect="auto",
                             extent=extent, cmap="magma", vmin=0, vmax=0.3)
    for row in (0, 1):
        ax[row, j].axhline(T_TRAIN, color="white", ls="--", lw=1)
    ax[1, j].set_xlabel("x")
ax[1, 0].set_title("(정답과의 차이 = 0)")
ax[0, 0].set_ylabel("t")
ax[1, 0].set_ylabel("t")
fig.colorbar(top, ax=ax[0], label="밀도 ρ")
fig.colorbar(bottom, ax=ax[1], label="|오차| (0.3 이상은 같은 색)")
fig.savefig(OUT / "mlp_maps.png", dpi=130)

# 2) 시간에 따른 상대오차(왼쪽), 학습 손실(오른쪽)
runs = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))["runs"]
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
for k, label in NAMES.items():
    err = np.linalg.norm(preds[k] - truth, axis=1) / np.linalg.norm(truth, axis=1)
    line, = left.semilogy(t, err, label=label)
    for r in runs:
        if r["name"] == k:
            h = np.array(r["history"])
            right.semilogy(h[:, 0], h[:, 1], color=line.get_color(), lw=0.8,
                           label=label if r["seed"] == 0 else None)
for axis in (left, right):
    axis.yaxis.set_major_formatter(lambda v, _: f"{v:g}")   # 한글 글꼴에서 지수의 -가 깨지지 않게
left.axvspan(T_TRAIN, t[-1], color="0.9")
left.set_xlabel("t (회색: 외삽 구간)")
left.set_ylabel("ρ 상대오차 (seed 0)")
left.legend(fontsize=8)
right.set_xlabel("학습 스텝")
right.set_ylabel("학습 데이터 MSE (seed 3개)")
right.legend(fontsize=8)
fig.savefig(OUT / "mlp_curves.png", dpi=130)

for k in NAMES:
    err = np.linalg.norm(preds[k] - truth, axis=1) / np.linalg.norm(truth, axis=1)
    print(k, {float(tt): round(float(err[t == tt][0]), 3) for tt in (0, 10, 30, 50, 55, 60)},
          "max|err|", round(float(np.abs(preds[k] - truth).max()), 3))
