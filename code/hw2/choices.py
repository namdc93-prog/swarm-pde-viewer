"""HW2: AI가 말없이 정한 선택을 하나씩 바꿔 보는 실험 (데이터+물리, 배치 구간 t = 0~50). Claude(AI)가 작성.

train_pinn.py는 고치지 않고 가져다 쓴다. "base"는 아무것도 바꾸지 않은 것으로,
이 코드가 원래 결과(both_col50)를 그대로 다시 내는지 확인하는 용도다.

실행:  python choices.py smoke    모든 조건을 200스텝만 돌려 점검
       python choices.py          9가지 조건 x seed 3개 학습
       python choices.py report   표 출력
결과:  ../../hw2/results/choices/
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

import train_pinn as tp
from train_mlp import L, SEEDS, STEPS, T_TRAIN, rel_error

OUT = tp.PINN.parent / "choices"
WORKERS = max(1, min(8, (os.cpu_count() or 2) // 2))
ORIGINAL_FIELDS = tp.fields_of

# 이름: (바꾼 것 설명, 바꾸는 값)  -- 나머지는 모두 원래 설정
VARIANTS = {
    "base":      ("바꾸지 않음", {}),
    "batch_all": ("배치점 2,000개씩 → 10,000개 전부", {"batch_all": True}),
    "steps_40k": ("20,000 스텝 → 40,000 스텝", {"steps": 40_000}),
    "act_silu":  ("tanh → SiLU", {"activation": torch.nn.SiLU}),
    "noscale":   ("입력 조정 없음 (x, t 그대로)", {"raw_input": True}),
    "data_rho":  ("데이터를 ρ만 줌 (s는 안 줌)", {"rho_only": True}),
    "data_w10":  ("데이터 가중치 1 → 10", {"data_weight": 10.0}),
    "icbc_half": ("초기점 160→80, 경계 시각 100→50", {"half_icbc": True}),
    "lr_const":  ("학습률 감소 없음 (0.001 고정)", {"constant_lr": True}),
}


def raw_fields(net):
    def fields(x, t):
        out = net(torch.stack([x, t], dim=1))
        return out[:, 0], out[:, 1]
    return fields


def make_net(activation):
    """train_mlp.make_net과 같고 활성함수만 고를 수 있다 (초기 가중치는 같은 seed면 동일)."""
    layers, size = [], 2
    for _ in range(tp.DEPTH):
        layers += [torch.nn.Linear(size, tp.WIDTH), activation()]
        size = tp.WIDTH
    layers.append(torch.nn.Linear(size, 2))
    return torch.nn.Sequential(*layers)


def loss_terms(p, net, batch, change):
    out = p.terms(net, batch)
    if change.get("rho_only"):
        rho = tp.fields_of(net)(*p.data)[0]
        # 원래 데이터 항은 (rho 오차 + s 오차)/2 이므로 rho 쪽 무게는 그대로 1/2
        out["data"] = 0.5 * torch.mean((rho - p.data_y[:, 0]) ** 2)
    out["data"] = change.get("data_weight", 1.0) * out["data"]
    return out


def run(job):
    name, seed, smoke = job
    done = OUT / f"{name}_seed{seed}.json"
    if done.exists() and not smoke:                    # 중간에 끊겼다가 다시 실행하면 건너뜀
        return json.loads(done.read_text(encoding="utf-8"))
    change = VARIANTS[name][1]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    tp.fields_of = raw_fields if change.get("raw_input") else ORIGINAL_FIELDS
    p = tp.Problem(seed, True, T_TRAIN)
    if change.get("half_icbc"):
        t_bc = p.left[1].detach().numpy()[: tp.N_BC // 2]
        p.ic = tp.points(p.x[::2], np.zeros(p.x[::2].size))
        p.rho0 = p.rho0[::2]
        p.left = tp.points(np.zeros(t_bc.size), t_bc)
        p.right = tp.points(np.full(t_bc.size, L), t_bc)
    steps = change.get("steps", STEPS)
    net = make_net(change.get("activation", torch.nn.Tanh))
    opt = torch.optim.Adam(net.parameters(), lr=tp.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=tp.LR / 10)
    picker = torch.Generator().manual_seed(300 + seed)
    if smoke:
        steps = 200

    history, start = [], time.perf_counter()
    for step in range(steps + 1):
        if step % 200 == 0:
            pred = tp.predict(net, p.inputs)
            history.append([step, rel_error(pred[p.test_in, 0], p.outputs[p.test_in, 0]),
                            rel_error(pred[p.later, 0], p.outputs[p.later, 0])])
        if step == steps:
            break
        opt.zero_grad()
        batch = None
        if not change.get("batch_all"):
            batch = torch.randint(tp.N_COL, (tp.N_BATCH,), generator=picker)
        sum(loss_terms(p, net, batch, change).values()).backward()
        opt.step()
        if not change.get("constant_lr"):
            sched.step()

    pred = tp.predict(net, p.inputs)
    rho = pred[:, 0].reshape(len(p.times), p.x.size)
    result = {"name": name, "seed": seed, "seconds": time.perf_counter() - start,
              "err_interp": history[-1][1], "err_extrap": history[-1][2],
              "min_rho": float(rho.min()),
              "animals_t50": float(rho[np.flatnonzero(p.times == T_TRAIN)[0]].sum() * L / p.x.size),
              "history": history}
    if not smoke:
        done.write_text(json.dumps(result), encoding="utf-8")
        np.save(OUT / f"{name}_seed{seed}_pred.npy", pred.astype(np.float32))
    return result


def train(smoke):
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = [0] if smoke else SEEDS
    # 오래 걸리는 조건(batch_all, steps_40k)이 VARIANTS 앞쪽에 있어 먼저 시작한다
    jobs = [(name, seed, smoke) for name in VARIANTS for seed in seeds]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(run, job) for job in jobs]
        for f in as_completed(futures):
            r = f.result()
            line = (f"DONE {r['name']} seed{r['seed']} interp={r['err_interp']:.4f} "
                    f"extrap={r['err_extrap']:.4f} {r['seconds']:.0f}s")
            print(line if smoke else f"{line}  [{sum(x.done() for x in futures)}/{len(futures)}]", flush=True)
            if not smoke:
                with (OUT / "progress.txt").open("a", encoding="utf-8") as log:
                    log.write(line + "\n")
    if smoke:                                          # 원래 학습 기록의 200스텝과 비교
        old = json.loads((tp.PINN / "both_col50_seed0.json").read_text(encoding="utf-8"))["history"][1]
        print(f"원래 기록 step 200: interp={old['err_interp']:.4f} extrap={old['err_extrap']:.4f}")


def report():
    rows = {}
    for name in VARIANTS:
        files = [OUT / f"{name}_seed{s}.json" for s in SEEDS]
        if all(f.exists() for f in files):
            rows[name] = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    for name, runs in rows.items():
        line = f"{name:10s}"
        for key in ("err_interp", "err_extrap"):
            v = [100 * r[key] for r in runs]
            line += f" {np.mean(v):5.1f}% ({min(v):4.1f}-{max(v):4.1f})"
            if "base" in rows:
                better = sum(r[key] < b[key] for r, b in zip(runs, rows["base"]))
                line += f" [{better}/3]"
        line += (f"  animals {np.mean([r['animals_t50'] for r in runs]):.2f}"
                 f"  min_rho {np.mean([r['min_rho'] for r in runs]):+.3f}"
                 f"  {np.mean([r['seconds'] for r in runs]):.0f}s  {VARIANTS[name][0]}")
        print(line)
    old = [json.loads((tp.PINN / f"both_col50_seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    print("원래 both_col50:", [round(100 * r["err_interp"], 2) for r in old],
          [round(100 * r["err_extrap"], 2) for r in old])
    if "base" in rows:
        print("이번 base      :", [round(100 * r["err_interp"], 2) for r in rows["base"]],
              [round(100 * r["err_extrap"], 2) for r in rows["base"]])


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "report":
        report()
    else:
        train(mode == "smoke")
