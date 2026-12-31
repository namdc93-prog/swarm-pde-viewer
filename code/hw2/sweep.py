"""학생 추측에서 한 가지 값만 바꾸는 실험. Claude(AI)가 작성.

실행:  python sweep.py depth     깊이만 변경   (폭 8, 학습률 0.1, 학습점 100 고정)
       python sweep.py lr        학습률만 변경 (폭 8, 깊이 8, 학습점 100 고정)
결과:  hw2/results/ 에 <이름>_metrics.json, <이름>_pred.npz, 그래프(300 dpi png, pdf)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import train_mlp as tm

# 값 목록, (폭, 깊이, 학습률, 학습점), 그래프 이름, 원래 값
SWEEPS = {
    "depth": ([1, 2, 4, 8, 16], lambda v: (8, v, 0.1, 100), "깊이", 8),
    "lr": ([0.1, 0.01, 0.001, 0.0005, 0.0001], lambda v: (8, 8, v, 100), "학습률", 0.1),
    # 학습점 실험은 학습률을 0.1이 아니라 0.001로 고정 (0.1에서는 깊이 8이 학습되지 않음)
    "points": ([10, 50, 100, 500, 2000], lambda v: (8, 8, 0.001, v), "학습점", 100),
}
COLORS = ["C4", "C0", "C1", "C2", "C3"]


def main(kind):
    values, config, word, original = SWEEPS[kind]
    times, x, inputs, outputs = tm.make_data()
    truth = outputs[:, 0].reshape(len(times), len(x))
    jobs = [(f"{kind}_{v:g}", seed, config(v)) for v in values for seed in tm.SEEDS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(tm.run, jobs))
    for r in results:
        r["points"] = r["n_train"]
    preds ={r[kind]: r["pred"][:, 0].reshape(truth.shape) for r in results if r["seed"] == 0}
    for r in results:
        r.pop("pred")
    (tm.OUT / f"{kind}_metrics.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    np.savez_compressed(tm.OUT / f"{kind}_pred.npz", x=x, t=times, truth=truth,
                        **{f"{v:g}": preds[v] for v in values})

    for v in values:
        group = [r for r in results if r[kind] == v]
        line = f"{kind} {v:<7g}"
        for key in ("err_train", "err_interp", "err_extrap", "saturation"):
            a = [r[key] for r in group]
            line += f"  {key}={np.mean(a):.3f} [{min(a):.3f}, {max(a):.3f}]"
        # 마지막 4000스텝 동안 학습 손실이 몇 배가 됐는지 (1보다 작으면 아직 줄고 있음)
        line += "  mse_last/mse_16000=" + " ".join(
            f"{r['history'][-1][1] / r['history'][-21][1]:.2f}" for r in group)
        print(line)

    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    extent = [x[0], x[-1], times[0], times[-1]]
    label = {v: f"학생 추측, {word} {v:g}" + (" (원래)" if v == original else "") for v in values}

    # 1) 해(위)와 오차(아래), seed 0
    fig, ax = plt.subplots(2, 1 + len(values), figsize=(19, 6.5), sharex=True, sharey=True,
                           layout="constrained")
    panels = [("수치해 (정답)", truth)] + [(label[v], preds[v]) for v in values]
    for j, (title, field) in enumerate(panels):
        top = ax[0, j].imshow(field, origin="lower", aspect="auto", extent=extent, vmin=0, vmax=1.3)
        ax[0, j].set_title(title, fontsize=11)
        bottom = ax[1, j].imshow(np.abs(field - truth), origin="lower", aspect="auto",
                                 extent=extent, cmap="magma", vmin=0, vmax=0.3)
        for row in (0, 1):
            ax[row, j].axhline(tm.T_TRAIN, color="white", ls="--", lw=1)
        ax[1, j].set_xlabel("x")
    ax[0, 0].set_ylabel("t")
    ax[1, 0].set_ylabel("t")
    if kind == "points":
        fig.suptitle("폭 8, 깊이 8, 학습률 0.001 고정")
    fig.colorbar(top, ax=ax[0], label="밀도 ρ")
    fig.colorbar(bottom, ax=ax[1], label="|오차| (0.3 이상은 같은 색)")
    for ext in ("png", "pdf"):
        fig.savefig(tm.OUT / f"{kind}_maps.{ext}", dpi=300)

    # 2) 학습 손실, seed 3개
    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    for v, color in zip(values, COLORS):
        for r in results:
            if r[kind] == v:
                h = np.array(r["history"])
                axis.semilogy(h[:, 0], h[:, 1], color=color, lw=0.9,
                              label=label[v] if r["seed"] == 0 else None)
    axis.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    axis.set_xlabel("학습 스텝")
    axis.set_ylabel("학습 데이터 MSE (seed 3개)")
    axis.legend(fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(tm.OUT / f"{kind}_loss.{ext}", dpi=300)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        main(name)
