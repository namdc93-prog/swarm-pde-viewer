"""Part C 해결책 비교: 강형식 PINN과 약형식 PINN. Claude(AI)가 작성.

실행:  python compare_weak.py
"""
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from train_mlp import OUT, T_TRAIN, make_data, rel_error, split
from train_pinn import PINN

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

times, x, inputs, outputs = make_data()
truth = outputs[:, 0].reshape(len(times), len(x))
test_in, _, later = split(inputs)
dx = x[1] - x[0]
i20, i50 = int(np.argmin(abs(times - 20))), int(np.argmin(abs(times - 50)))


def edge_width(profile):
    """큰 떼의 왼쪽 가장자리에서 최댓값의 10%에서 90%까지 올라가는 거리. 10% 아래로 안 가면 nan."""
    top = profile.max()
    fine = np.linspace(x[0], x[int(np.argmax(profile))], 2000)
    values = np.interp(fine, x, profile)

    def below(level):
        index = np.flatnonzero(values < level * top)
        return fine[index[-1]] if index.size else np.nan

    return float(below(0.9) - below(0.1))


def load(name, seed):
    return np.load(PINN / f"{name}_seed{seed}_pred.npy")[:, 0].reshape(truth.shape)


NAMES = {"phys_col50": "물리만, 강형식", "weak_phys_col50": "물리만, 약형식",
         "both_col50": "데이터+물리, 강형식", "weak_both_col50": "데이터+물리, 약형식"}
print(f"정답: 개체 수 {truth[i50].sum() * dx:.2f}, t=20 가장자리 폭 {edge_width(truth[i20]):.2f}")
for name, label in NAMES.items():
    rows = []
    for seed in (0, 1, 2):
        p = load(name, seed)
        rows.append([rel_error(p.ravel()[test_in], truth.ravel()[test_in]),
                     rel_error(p.ravel()[later], truth.ravel()[later]),
                     p[i50].sum() * dx, edge_width(p[i20]),
                     rel_error(p[times <= 10], truth[times <= 10])])
    a = np.array(rows)
    print(label)
    for j, key in enumerate(["내삽", "외삽", "개체 수(t=50)", "가장자리 폭(t=20)", "오차 t<=10"]):
        print(f"    {key:14s} 평균 {a[:, j].mean():.3f}   seed별 {np.round(a[:, j], 3).tolist()}")


def save(fig, name):
    (OUT / "backup").mkdir(parents=True, exist_ok=True)   # 새로 받은 저장소에는 이 폴더가 없다
    for ext in ("png", "pdf"):
        fig.savefig(PINN / f"{name}.{ext}", dpi=300)
        shutil.copy(PINN / f"{name}.{ext}", OUT / "backup" / f"pinn_{name}.{ext}")


# 6패널
mlp = np.array(json.loads((OUT / "mlp_ai_scarce.json").read_text(encoding="utf-8"))["rho"])
preds = {"MLP (데이터 200점)": mlp, **{label: load(name, 0) for name, label in NAMES.items()}}
extent = [x[0], x[-1], times[0], times[-1]]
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
fig.suptitle("신경망: AI 추측 설정 (폭 64, 깊이 4, 학습률 0.001), 배치 구간 t = 0~50")
fig.colorbar(top, ax=ax[0], label="밀도 ρ")
fig.colorbar(bottom, ax=ax[1], label="|오차| (0.3 이상은 같은 색)")
save(fig, "weak_maps")

# 예상한 지표: 단면, 개체 수, 시간별 오차
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), layout="constrained")
styles = {"phys_col50": "C0--", "weak_phys_col50": "C0-", "both_col50": "C1--", "weak_both_col50": "C1-"}
ax[0].plot(x, truth[i20], "k:", label="정답")
ax[1].plot(times, truth.sum(axis=1) * dx, "k:", label="정답")
for name, label in NAMES.items():
    p = load(name, 0)
    ax[0].plot(x, p[i20], styles[name], label=label)
    ax[1].plot(times, p.sum(axis=1) * dx, styles[name], label=label)
    ax[2].semilogy(times, np.linalg.norm(p - truth, axis=1) / np.linalg.norm(truth, axis=1),
                   styles[name], label=label)
for a, title, xlabel in zip(ax, ["t = 20 단면", "총 개체 수 ∫ρ dx", "ρ 상대오차"], ["x", "t", "t"]):
    a.set_title(title)
    a.set_xlabel(xlabel)
    a.legend(fontsize=8)
for a in ax[1:]:
    a.axvspan(T_TRAIN, times[-1], color="0.9")
ax[2].yaxis.set_major_formatter(lambda v, _: f"{v:g}")
save(fig, "weak_checks")
