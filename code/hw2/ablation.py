"""PINN과 조건을 맞춘 비교: 데이터+물리에서 방정식 잔차만 뺀다. Claude(AI)가 작성.

같은 seed에서는 신경망 초기 가중치, 데이터 200점, 초기조건 160점, 경계점이 PINN과 똑같다.

실행:  python ablation.py
"""
import json
import shutil
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from train_mlp import OUT, SEEDS, STEPS, T_TRAIN, make_data, make_net, rel_error
from train_pinn import DEPTH, LR, PINN, WIDTH, Problem, predict

# 이름: (경계조건 사용 여부, 경계점의 마지막 시각)
CONFIGS = {
    "mlp_ic": (False, 50.0),           # 데이터 + 초기조건
    "mlp_ic_bc50": (True, 50.0),       # 데이터 + 초기 + 경계  (= 데이터+물리 0~50 에서 잔차만 뺀 것)
    "mlp_ic_bc60": (True, 60.0),       #                        (= 데이터+물리 0~60 에서 잔차만 뺀 것)
}


def run(job):
    name, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    use_bc, t_col = CONFIGS[name]
    p = Problem(seed, True, t_col)
    net = make_net(WIDTH, DEPTH)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=LR / 10)
    for _ in range(STEPS):
        opt.zero_grad()
        sum(p.terms(net, use_residual=False, use_bc=use_bc).values()).backward()
        opt.step()
        sched.step()
    pred = predict(net, p.inputs)
    np.save(PINN / f"{name}_seed{seed}_pred.npy", pred.astype(np.float32))
    return {"name": name, "seed": seed,
            "err_interp": rel_error(pred[p.test_in, 0], p.outputs[p.test_in, 0]),
            "err_extrap": rel_error(pred[p.later, 0], p.outputs[p.later, 0])}


def plot():
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    times, x, inputs, outputs = make_data()
    truth = outputs[:, 0].reshape(len(times), len(x))
    extent = [x[0], x[-1], times[0], times[-1]]
    load = lambda key: np.load(PINN / f"{key}_seed0_pred.npy")[:, 0].reshape(truth.shape)
    mlp = np.array(json.loads((OUT / "mlp_ai_scarce.json").read_text(encoding="utf-8"))["rho"])
    preds = {
        "MLP (데이터 200점)": mlp,
        "MLP + 초기조건": load("mlp_ic"),
        "MLP + 초기·경계 (0~50)": load("mlp_ic_bc50"),
        "데이터+물리 (0~50)": load("both_col50"),
        "데이터+물리 (0~60)": load("both_col60"),
    }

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
    for ext in ("png", "pdf"):
        fig.savefig(PINN / f"ablation_maps.{ext}", dpi=300)

    fig2, axis = plt.subplots(figsize=(9, 4.2), layout="constrained")
    for (label, field), style in zip(preds.items(), ["k-", "C2-", "C4-", "C1-", "C1--"]):
        err = np.linalg.norm(field - truth, axis=1) / np.linalg.norm(truth, axis=1)
        axis.semilogy(times, err, style, label=label)
    axis.axvspan(T_TRAIN, times[-1], color="0.9")
    axis.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    axis.set_xlabel("t (회색: 외삽 구간)")
    axis.set_ylabel("ρ 상대오차 (seed 0)")
    axis.legend(fontsize=8)
    for ext in ("png", "pdf"):
        fig2.savefig(PINN / f"ablation_error_time.{ext}", dpi=300)

    (OUT / "backup").mkdir(parents=True, exist_ok=True)   # 새로 받은 저장소에는 이 폴더가 없다
    for name in ("ablation_maps", "ablation_error_time"):
        for ext in ("png", "pdf"):
            shutil.copy(PINN / f"{name}.{ext}", OUT / "backup" / f"pinn_{name}.{ext}")


def main():
    jobs = [(name, seed) for name in CONFIGS for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=9) as pool:
        results = list(pool.map(run, jobs))
    (PINN / "ablation_metrics.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    for name in CONFIGS:
        for key in ("err_interp", "err_extrap"):
            a = [r[key] for r in results if r["name"] == name]
            print(f"{name:12s} {key}: {np.mean(a):.3f} [{min(a):.3f}, {max(a):.3f}]  "
                  f"seeds {[round(v, 3) for v in a]}")
    plot()


if __name__ == "__main__":
    main()
