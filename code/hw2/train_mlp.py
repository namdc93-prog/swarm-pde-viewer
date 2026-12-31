"""HW2 Part A: 단순 MLP (데이터 MSE만 사용, 물리식 없음). Claude(AI)가 작성.

실행:  python train_mlp.py
결과:  ../../hw2/results/ 에 metrics.json, 예측 파일(json), 그래프(png)
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

import solver

OUT = Path(__file__).resolve().parents[2] / "hw2" / "results"
L, T_TRAIN, T_END = 30.0, 50.0, 60.0
STEPS = 20_000
N_TEST = 2_000          # 내삽 시험점 (어떤 설정도 학습에 쓰지 않음)
SEEDS = [0, 1, 2]       # 초기 가중치와 학습점 뽑기를 바꿔 세 번 반복

# 이름: (폭, 깊이=은닉층 수, 학습률, 학습점 수)
CONFIGS = {
    "mine_full":   (8, 8, 0.1, 100),      # 내 추측
    "mine_scarce": (8, 8, 0.1, 10),
    "ai_full":     (64, 4, 0.001, 2000),  # AI 선택
    "ai_scarce":   (64, 4, 0.001, 200),
}


def make_data():
    times = np.arange(0, T_END + 0.25, 0.5)                 # 0, 0.5, ..., 60
    x, rho, s = solver.solve(times, n=160, L=L, mean=0.3)
    tt, xx = np.meshgrid(times, x, indexing="ij")
    inputs = np.stack([xx.ravel(), tt.ravel()], axis=1)     # (점, [x, t])
    outputs = np.stack([rho.ravel(), s.ravel()], axis=1)    # (점, [rho, s])
    return times, x, inputs, outputs


def scale(inputs):
    """x: [0, L] -> [-1, 1],  t: [0, T_TRAIN] -> [-1, 1]. 학습 구간만 보고 정한다."""
    return np.stack([inputs[:, 0] / (L / 2) - 1, inputs[:, 1] / (T_TRAIN / 2) - 1], axis=1)


def make_net(width, depth):
    layers, size = [], 2
    for _ in range(depth):
        layers += [torch.nn.Linear(size, width), torch.nn.Tanh()]
        size = width
    layers.append(torch.nn.Linear(size, 2))
    return torch.nn.Sequential(*layers)


def rel_error(pred, true):
    return float(np.linalg.norm(pred - true) / np.linalg.norm(true))


def split(inputs):
    """학습 구간(t<=50)의 점을 시험용 2000개와 나머지로 나눈다. 외삽점은 t>50 전부."""
    inside = np.flatnonzero(inputs[:, 1] <= T_TRAIN + 1e-9)
    later = np.flatnonzero(inputs[:, 1] > T_TRAIN + 1e-9)
    shuffled = np.random.default_rng(1234).permutation(inside)
    return shuffled[:N_TEST], shuffled[N_TEST:], later


def run(job):
    name, seed, *config = job          # config를 직접 주지 않으면 CONFIGS에서 찾는다
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    width, depth, lr, n_train = config[0] if config else CONFIGS[name]
    times, x, inputs, outputs = make_data()
    test_in, pool, later = split(inputs)
    # 같은 seed에서는 부족 데이터가 전체 데이터의 앞부분이 되도록 뽑는다
    train = np.random.default_rng(100 + seed).permutation(pool)[:n_train]

    X = torch.tensor(scale(inputs), dtype=torch.float32)
    Y = torch.tensor(outputs, dtype=torch.float32)
    net = make_net(width, depth)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    # 학습률은 cosine 모양으로 처음 값의 1/10까지 줄인다
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=lr / 10)

    def predict(index):
        with torch.no_grad():
            return net(X[index]).numpy()

    history, start = [], time.perf_counter()
    for step in range(STEPS + 1):
        loss = torch.mean((net(X[train]) - Y[train]) ** 2)
        if step % 200 == 0:
            history.append([step, loss.item(),
                            rel_error(predict(test_in)[:, 0], outputs[test_in, 0]),
                            rel_error(predict(later)[:, 0], outputs[later, 0])])
        if step == STEPS:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    pred = predict(np.arange(len(inputs)))

    # 포화율: 학습 구간에서 tanh 출력의 크기가 0.99를 넘는 비율 (넘으면 기울기가 거의 0)
    saturated = []
    with torch.no_grad():
        h = X[np.concatenate([test_in, pool])]
        for layer in net:
            h = layer(h)
            if isinstance(layer, torch.nn.Tanh):
                saturated.append(float((h.abs() > 0.99).float().mean()))
    return {
        "saturation": float(np.mean(saturated)),
        "name": name, "seed": seed, "width": width, "depth": depth, "lr": lr,
        "n_train": n_train,
        "n_params": sum(p.numel() for p in net.parameters()),
        "seconds": time.perf_counter() - start,
        "train_mse": loss.item(),
        "err_train": rel_error(pred[train, 0], outputs[train, 0]),
        "err_interp": rel_error(pred[test_in, 0], outputs[test_in, 0]),
        "err_extrap": rel_error(pred[later, 0], outputs[later, 0]),
        "history": history,
        "pred": pred,
    }


def save_prediction(path, label, times, x, pred):
    """뷰어에서 읽을 해 파일 형식: x, t 와 [시각][칸] 모양의 rho, s."""
    shape = (len(times), len(x))
    data = {"solver": label, "x": x.round(5).tolist(), "t": times.tolist(),
            "rho": pred[:, 0].reshape(shape).round(5).tolist(),
            "s": pred[:, 1].reshape(shape).round(5).tolist()}
    path.write_text(json.dumps(data), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    times, x, inputs, outputs = make_data()
    test_in, _, later = split(inputs)

    # 비교 기준: 아무것도 배우지 않은 두 가지 답
    rho = outputs[:, 0].reshape(len(times), len(x))
    i50 = int(np.argmin(np.abs(times - T_TRAIN)))
    baselines = {
        "flat_mean_interp": rel_error(np.full(N_TEST, 0.3), outputs[test_in, 0]),
        "flat_mean_extrap": rel_error(np.full(later.size, 0.3), outputs[later, 0]),
        "hold_t50_extrap": rel_error(np.tile(rho[i50], len(times) - i50 - 1), outputs[later, 0]),
    }

    jobs = [(name, seed) for name in CONFIGS for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(run, jobs))

    save_prediction(OUT / "numerical.json", "numerical", times, x, outputs)
    for r in results:
        pred = r.pop("pred")
        if r["seed"] == 0:
            save_prediction(OUT / f"mlp_{r['name']}.json", "MLP surface fitting", times, x, pred)

    (OUT / "metrics.json").write_text(
        json.dumps({"baselines": baselines, "runs": results}, indent=1), encoding="utf-8")

    print("baselines", {k: round(v, 3) for k, v in baselines.items()})
    for r in results:
        print(f"{r['name']:12s} seed{r['seed']}  params={r['n_params']:6d}  "
              f"train={r['err_train']:.3f}  interp={r['err_interp']:.3f}  "
              f"extrap={r['err_extrap']:.3f}  mse={r['train_mse']:.2e}  {r['seconds']:.0f}s")


if __name__ == "__main__":
    main()
