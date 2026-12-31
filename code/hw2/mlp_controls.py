"""HW2: 선택 바꾸기 실험의 비교 상대를 공평하게 맞추는 MLP(200점) 대조. Claude(AI)가 작성.

PINN에서 결과를 바꾼 선택 중 MLP에도 있는 것(학습 횟수, 학습률 감소, s 데이터)을
MLP에도 똑같이 바꿔 본다. "base"는 원래 MLP(200점) 결과가 다시 나오는지 확인용.

실행:  python mlp_controls.py
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from train_mlp import OUT, SEEDS, STEPS, make_data, make_net, rel_error, scale, split

# 이름: (스텝 수, 학습률 감소 여부, rho만 학습)
VARIANTS = {
    "base":      (STEPS, True, False),
    "steps_40k": (40_000, True, False),
    "lr_const":  (STEPS, False, False),
    "data_rho":  (STEPS, True, True),
}
WIDTH, DEPTH, LR, N_POINTS = 64, 4, 0.001, 200


def run(job):
    name, seed = job
    steps, decay, rho_only = VARIANTS[name]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    _, _, inputs, outputs = make_data()
    test_in, pool, later = split(inputs)
    train = np.random.default_rng(100 + seed).permutation(pool)[:N_POINTS]
    X = torch.tensor(scale(inputs), dtype=torch.float32)
    Y = torch.tensor(outputs, dtype=torch.float32)
    net = make_net(WIDTH, DEPTH)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=LR / 10)
    for _ in range(steps):
        opt.zero_grad()
        if rho_only:      # PINN의 data_rho와 같은 무게 (rho 오차의 1/2)
            loss = 0.5 * torch.mean((net(X[train])[:, 0] - Y[train, 0]) ** 2)
        else:
            loss = torch.mean((net(X[train]) - Y[train]) ** 2)
        loss.backward()
        opt.step()
        if decay:
            sched.step()
    with torch.no_grad():
        pred = net(X).numpy()
    return {"name": name, "seed": seed,
            "err_interp": rel_error(pred[test_in, 0], outputs[test_in, 0]),
            "err_extrap": rel_error(pred[later, 0], outputs[later, 0])}


def main():
    jobs = [(name, seed) for name in VARIANTS for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, jobs))
    (OUT / "choices" / "mlp_controls.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    for name in VARIANTS:
        for key in ("err_interp", "err_extrap"):
            v = [100 * r[key] for r in results if r["name"] == name]
            print(f"{name:10s} {key:10s} {np.mean(v):5.1f}% ({min(v):4.1f}-{max(v):4.1f})  "
                  + " ".join(f"{a:.2f}" for a in v))


if __name__ == "__main__":
    main()
