"""HW2 Part B: PINN. Claude(AI)가 작성.

신경망과 학습 예산은 Part A의 AI 추측 설정과 같다.
    손실 = 방정식 잔차 + 초기조건 + 경계조건 (+ 데이터, "데이터+물리"에서만), 가중치는 모두 1
    잔차:  rho_t + (rho s_x - r rho^2 rho_x)_x = 0,   s - s_xx - rho = 0

실행:  python train_pinn.py check     잔차 코드를 답을 아는 함수로 검산
       python train_pinn.py bench     한 스텝에 걸리는 시간 측정
       python train_pinn.py           4가지 조건 x seed 3개 학습
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

from train_mlp import (L, OUT, SEEDS, STEPS, T_TRAIN, make_data, make_net, rel_error,
                       save_prediction, split)

PINN = OUT / "pinn"
R = 1.0
WIDTH, DEPTH, LR = 64, 4, 0.001
N_COL, N_BC, N_SCARCE = 10_000, 100, 200
N_BATCH = 2_000          # 한 스텝에는 배치점 10,000개 중 2,000개를 무작위로 사용 (CPU 시간 때문)
WORKERS, THREADS = 3, 4
BOX, N_QUAD = 1.0, 4     # 약형식: 시공간 칸의 한 변(x, t 모두)과 변마다의 Gauss 적분점 수
N_BOX = 500              # 약형식: 한 스텝에 쓰는 칸 수 (칸마다 점 16개)

# 이름: (데이터 사용 여부, 배치점을 찍는 마지막 시각)
CONFIGS = {
    "phys_col50": (False, 50.0),     # 물리만
    "phys_col60": (False, 60.0),
    "both_col50": (True, 50.0),      # 데이터 200점 + 물리
    "both_col60": (True, 60.0),
    "phys_col10": (False, 10.0),     # Part C 반증 실험: 짧은 시간 구간만
    "weak_phys_col50": (False, 50.0),  # Part C 해결책: rho 식을 약형식으로
    "weak_both_col50": (True, 50.0),
    "both_col50_w02": (True, 50.0),    # 대조: 강형식 그대로, rho 잔차 가중치만 줄임
    "both_col50_w005": (True, 50.0),
}
RHO_WEIGHT = {"both_col50_w02": 0.2, "both_col50_w005": 0.05}   # 없으면 1


def fields_of(net):
    """(x, t) -> (rho, s). 입력 스케일을 여기서 바꾸므로 미분은 원래 x, t 기준이 된다."""
    def fields(x, t):
        out = net(torch.stack([x / (L / 2) - 1, t / (T_TRAIN / 2) - 1], dim=1))
        return out[:, 0], out[:, 1]
    return fields


def grad(y, *inputs):
    return torch.autograd.grad(y.sum(), inputs, create_graph=True)


def residuals(fields, x, t):
    """보존형 그대로 자동미분한다 (손으로 전개하지 않는다)."""
    rho, s = fields(x, t)
    rho_x, rho_t = grad(rho, x, t)
    (s_x,) = grad(s, x)
    (s_xx,) = grad(s_x, x)
    (flux_x,) = grad(rho * s_x - R * rho**2 * rho_x, x)
    return rho_t + flux_x, s - s_xx - rho


def points(x, t):
    return (torch.tensor(x, dtype=torch.float32, requires_grad=True),
            torch.tensor(t, dtype=torch.float32, requires_grad=True))


class Problem:
    """손실 항을 계산하는 데 필요한 점들."""

    def __init__(self, seed, use_data, t_col):
        times, x, inputs, outputs = make_data()
        self.times, self.x, self.inputs, self.outputs = times, x, inputs, outputs
        self.test_in, pool, self.later = split(inputs)
        rng = np.random.default_rng(200 + seed)
        self.col = points(rng.uniform(0, L, N_COL), rng.uniform(0, t_col, N_COL))
        t_bc = rng.uniform(0, t_col, N_BC)
        self.left = points(np.zeros(N_BC), t_bc)
        self.right = points(np.full(N_BC, L), t_bc)
        n = x.size                                     # 처음 n개가 t = 0
        self.ic = points(x, np.zeros(n))
        self.rho0 = torch.tensor(outputs[:n, 0], dtype=torch.float32)
        self.use_data = use_data
        # Part A의 부족 데이터(ai_scarce)와 똑같은 점
        train = np.random.default_rng(100 + seed).permutation(pool)[:N_SCARCE]
        self.data = points(inputs[train, 0], inputs[train, 1])
        self.data_y = torch.tensor(outputs[train], dtype=torch.float32)

    def terms(self, net, batch=None, use_residual=True, use_bc=True):
        """batch: 이번 스텝에 쓸 배치점 번호. 없으면 10,000개 전부(기록용).
        use_residual, use_bc: ablation.py에서 항을 빼고 비교할 때 False."""
        fields = fields_of(net)
        out = {}
        if use_residual:
            col = self.col
            if batch is not None:
                col = tuple(v.detach()[batch].requires_grad_() for v in col)
            r1, r2 = residuals(fields, *col)
            out = {"res_rho": torch.mean(r1**2), "res_s": torch.mean(r2**2)}
        out["ic"] = torch.mean((fields(*self.ic)[0] - self.rho0) ** 2)
        if use_bc:
            bc = 0.0
            sides = []
            for x, t in (self.left, self.right):
                rho, s = fields(x, t)
                sides.append((rho, s, grad(rho, x)[0], grad(s, x)[0]))
            for a, b in zip(*sides):                   # rho, s, rho_x, s_x 가 양 끝에서 같아야 함
                bc = bc + torch.mean((a - b) ** 2)
            out["bc"] = bc
        if self.use_data:
            rho, s = fields(*self.data)
            out["data"] = torch.mean((torch.stack([rho, s], dim=1) - self.data_y) ** 2)
        return out


def box_residual(fields, x1, t1, size=BOX, n_quad=N_QUAD):
    """rho 식의 약형식. 칸 [x1, x1+size] x [t1, t1+size] 마다
        (끝 시각의 양 - 처음 시각의 양) + (오른쪽으로 나간 flux - 왼쪽에서 들어온 flux)
    를 칸 넓이로 나눈 값 (= 칸 안 강형식 잔차의 평균). 필요한 미분은 1차뿐이다."""
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    u = torch.tensor((nodes + 1) / 2, dtype=x1.dtype)      # [0, 1] 위의 적분점
    w = torch.tensor(weights / 2, dtype=x1.dtype)
    n = x1.numel()
    xs = (x1[:, None] + size * u).ravel()
    ts = (t1[:, None] + size * u).ravel()

    def amount(t):                                         # x 방향 적분 / size
        return fields(xs, t.repeat_interleave(n_quad))[0].reshape(n, n_quad) @ w

    def flux(x):                                           # t 방향 적분 / size
        xf = x.repeat_interleave(n_quad).requires_grad_()
        rho, s = fields(xf, ts)
        (rho_x,) = grad(rho, xf)
        (s_x,) = grad(s, xf)
        return (rho * s_x - R * rho**2 * rho_x).reshape(n, n_quad) @ w

    return (amount(t1 + size) - amount(t1) + flux(x1 + size) - flux(x1)) / size


class WeakProblem(Problem):
    """rho 식만 약형식으로 바꾼다. s 식과 초기·경계·데이터 항은 Problem과 같다."""

    def __init__(self, seed, use_data, t_col):
        super().__init__(seed, use_data, t_col)
        rng = np.random.default_rng(400 + seed)
        self.x1 = torch.tensor(rng.uniform(0, L - BOX, N_COL), dtype=torch.float32)
        self.t1 = torch.tensor(rng.uniform(0, t_col - BOX, N_COL), dtype=torch.float32)

    def terms(self, net, batch=None):
        fields = fields_of(net)
        if batch is None:                                  # 기록용: 앞쪽 칸·점을 고정해서 사용
            batch = torch.arange(N_BATCH)
        boxes = batch[:N_BOX]
        r_box = box_residual(fields, self.x1[boxes], self.t1[boxes])
        x, t = (v.detach()[batch].requires_grad_() for v in self.col)
        rho, s = fields(x, t)
        (s_x,) = grad(s, x)
        (s_xx,) = grad(s_x, x)
        out = {"res_rho": torch.mean(r_box**2), "res_s": torch.mean((s - s_xx - rho) ** 2)}
        out.update(super().terms(net, use_residual=False))
        return out


def predict(net, inputs):
    with torch.no_grad():
        x = torch.tensor(inputs[:, 0], dtype=torch.float32)
        t = torch.tensor(inputs[:, 1], dtype=torch.float32)
        rho, s = fields_of(net)(x, t)
    return np.stack([rho.numpy(), s.numpy()], axis=1)


def run(job):
    name, seed = job
    done = PINN / f"{name}_seed{seed}.json"
    if done.exists():                                  # 중간에 끊겼다가 다시 실행하면 건너뜀
        return json.loads(done.read_text(encoding="utf-8"))
    torch.set_num_threads(THREADS)
    torch.manual_seed(seed)                            # 같은 seed면 MLP와 같은 초기 가중치
    use_data, t_col = CONFIGS[name]
    p = (WeakProblem if name.startswith("weak_") else Problem)(seed, use_data, t_col)
    net = make_net(WIDTH, DEPTH)
    params = list(net.parameters())
    opt = torch.optim.Adam(params, lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=LR / 10)

    history, start = [], time.perf_counter()
    picker = torch.Generator().manual_seed(300 + seed)
    for step in range(STEPS + 1):
        if step % 200 == 0:
            terms = p.terms(net)                       # 기록은 배치점 전부로
            pred = predict(net, p.inputs)
            row = {"step": step, **{k: v.item() for k, v in terms.items()},
                   "err_interp": rel_error(pred[p.test_in, 0], p.outputs[p.test_in, 0]),
                   "err_extrap": rel_error(pred[p.later, 0], p.outputs[p.later, 0])}
            for k, v in terms.items():                 # 항별 기울기 크기 (손실 경쟁 진단용)
                g = torch.autograd.grad(v, params, retain_graph=True, allow_unused=True)
                row["grad_" + k] = float(sum((a**2).sum() for a in g if a is not None) ** 0.5)
            history.append(row)
            del terms
            if seed == 0 and step % 1000 == 0:
                print(f"{name} step {step}", flush=True)
            every_snap = 400     # "몇백 스텝마다"
            if seed == 0 and step % every_snap == 0:   # 뷰어 파일 형식의 중간 스냅샷 (t는 1 간격)
                every = slice(None, None, 2)
                grid = pred.reshape(len(p.times), p.x.size, 2)[every].reshape(-1, 2)
                save_prediction(PINN / "snapshots" / f"{name}_step{step:05d}.json",
                                f"{name} step {step}", p.times[every], p.x, grid)
        if step == STEPS:
            break
        opt.zero_grad()
        batch = torch.randint(N_COL, (N_BATCH,), generator=picker)
        losses = p.terms(net, batch)
        losses["res_rho"] = RHO_WEIGHT.get(name, 1.0) * losses["res_rho"]
        sum(losses.values()).backward()
        opt.step()
        sched.step()

    pred = predict(net, p.inputs)
    result = {"name": name, "seed": seed, "seconds": time.perf_counter() - start,
              "err_interp": rel_error(pred[p.test_in, 0], p.outputs[p.test_in, 0]),
              "err_extrap": rel_error(pred[p.later, 0], p.outputs[p.later, 0]),
              "history": history}
    (PINN / f"{name}_seed{seed}.json").write_text(json.dumps(result), encoding="utf-8")
    torch.save(net.state_dict(), PINN / f"{name}_seed{seed}.pt")
    np.save(PINN / f"{name}_seed{seed}_pred.npy", pred.astype(np.float32))
    if seed == 0:
        label = "PINN physics only" if not use_data else "PINN data + physics"
        save_prediction(PINN / f"viewer_{name}.json", label, p.times, p.x, pred)
    return result


def check():
    """답을 아는 함수를 넣어 residuals()를 검산."""
    torch.set_default_dtype(torch.float64)
    x = (30 * torch.rand(500)).requires_grad_()
    t = (2 * torch.rand(500)).requires_grad_()

    # 1) 아무 매끄러운 함수: 손으로 전개한 식과 같아야 한다
    def made(x, t):
        e = torch.exp(-0.1 * t)
        return 0.5 + 0.3 * torch.sin(x) * e, 0.4 + 0.2 * torch.cos(2 * x) * e

    e = torch.exp(-0.1 * t)
    rho, s = made(x, t)
    rho_t = -0.03 * torch.sin(x) * e
    rho_x, rho_xx = 0.3 * torch.cos(x) * e, -0.3 * torch.sin(x) * e
    s_x, s_xx = -0.4 * torch.sin(2 * x) * e, -0.8 * torch.cos(2 * x) * e
    hand1 = rho_t + rho_x * s_x + rho * s_xx - R * (2 * rho * rho_x**2 + rho**2 * rho_xx)
    r1, r2 = residuals(made, x, t)
    print("손 전개식과의 최대 차이:", float((r1 - hand1).abs().max()),
          float((r2 - (s - s_xx - rho)).abs().max()))

    # 1-2) 약형식: 칸 안 강형식 잔차의 평균과 같아야 한다
    x1, t1 = 29 * torch.rand(50), 2 * torch.rand(50)
    nodes, weights = np.polynomial.legendre.leggauss(12)
    u, w = torch.tensor((nodes + 1) / 2), torch.tensor(weights / 2)
    xx = (x1[:, None, None] + u[None, :, None]).expand(50, 12, 12).ravel().requires_grad_()
    tt = (t1[:, None, None] + u[None, None, :]).expand(50, 12, 12).ravel().requires_grad_()
    mean_strong = torch.einsum("nij,i,j->n", residuals(made, xx, tt)[0].reshape(50, 12, 12), w, w)
    for q in (4, 8):
        diff = box_residual(made, x1, t1, 1.0, q) - mean_strong
        print(f"약형식(적분점 {q}개)과 강형식 평균의 최대 차이: {float(diff.abs().max()):.1e} "
              f"(잔차 크기 {float(mean_strong.abs().max()):.1e})")

    # 2) 작은 파동 해: 상대 잔차가 진폭에 비례해 줄어야 한다
    m, q = 0.3, 2 * np.pi * 3 / 20
    sigma = m * q * q * (1 / (1 + q * q) - R * m)
    for eps in (1e-2, 1e-3, 1e-4):
        def wave(x, t):
            a = eps * torch.exp(sigma * t) * torch.cos(q * x)
            return m + a, m + a / (1 + q * q)
        r1, r2 = residuals(wave, x, t)
        rho_t = sigma * (wave(x, t)[0] - m)
        print(f"진폭 {eps:g}: 상대 잔차 {float(r1.norm() / rho_t.norm()):.1e}, "
              f"s 식 최대 {float(r2.abs().max()):.1e}")


def bench():
    torch.set_num_threads(1)
    for use_data in (False, True):
        p = Problem(0, use_data, 50.0)
        net = make_net(WIDTH, DEPTH)
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        for i in range(12):
            if i == 2:
                start = time.perf_counter()
            opt.zero_grad()
            sum(p.terms(net).values()).backward()
            opt.step()
        print(f"use_data={use_data}: {(time.perf_counter() - start) / 10 * 1000:.0f} ms/step (PINN)")
    X, Y = torch.rand(2000, 2), torch.rand(2000, 2)
    net = make_net(WIDTH, DEPTH)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    start = time.perf_counter()
    for _ in range(100):
        opt.zero_grad()
        torch.mean((net(X) - Y) ** 2).backward()
        opt.step()
    print(f"{(time.perf_counter() - start) * 10:.1f} ms/step (MLP, 2000점)")


def main():
    (PINN / "snapshots").mkdir(parents=True, exist_ok=True)
    jobs = [(name, seed) for seed in SEEDS for name in CONFIGS]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(run, job) for job in jobs]
        for f in as_completed(futures):
            r = f.result()
            print(f"DONE {r['name']} seed{r['seed']} interp={r['err_interp']:.3f} "
                  f"extrap={r['err_extrap']:.3f} {r['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    {"check": check, "bench": bench, "": main}[sys.argv[1] if len(sys.argv) > 1 else ""]()
