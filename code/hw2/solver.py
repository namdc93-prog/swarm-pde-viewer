"""과제 1 뷰어의 수치 솔버(viewer/solver.js)를 Python으로 옮긴 것. Claude(AI)가 작성.

    rho_t + ( rho * s_x - r * rho^2 * rho_x )_x = 0     (개체 수 보존)
    s - s_xx = rho                                      (s: 감지 밀도)

주기 경계, 유한체적 + upwind, 양해법 시간 전진.
"""
import numpy as np


def initial_two_groups(n=160, L=30.0, mean=0.3):
    """뷰어의 'Two swarms merge' 초기조건(크기가 다른 두 무리)."""
    dx = L / n
    x = dx * (np.arange(n) + 0.5)
    f = np.exp(-((x - 0.38 * L) / 2) ** 2) + 0.6 * np.exp(-((x - 0.62 * L) / 2) ** 2)
    return x, f * mean / f.mean()


def sense(rho, dx):
    """s - s_xx = rho 를 푼다. 주기 격자에서는 FFT로 중심차분 식을 정확히 풀 수 있다."""
    n = rho.size
    k = np.arange(n // 2 + 1)
    eig = 1 + (2 - 2 * np.cos(2 * np.pi * k / n)) / dx**2
    return np.fft.irfft(np.fft.rfft(rho) / eig, n)


def solve(times, n=160, L=30.0, mean=0.3, r=1.0):
    """times에 적힌 시각마다 (rho, s)를 저장해 돌려준다. 모양은 (시각 수, n)."""
    x, rho = initial_two_groups(n, L, mean)
    dx = L / n
    s = sense(rho, dx)
    t = 0.0
    rhos, ss = [], []
    for target in times:
        while t < target - 1e-12:
            rho_r = np.roll(rho, -1)                      # 오른쪽 칸
            v = (np.roll(s, -1) - s) / dx - r * 0.5 * (rho + rho_r) * (rho_r - rho) / dx
            flux = np.where(v > 0, rho, rho_r) * v        # 오는 쪽 칸의 밀도를 사용
            dt = min(0.2 * dx * dx / (r * rho.max() ** 2 + 1e-9),
                     0.4 * dx / (np.abs(v).max() + 1e-9), target - t)
            rho = rho - dt / dx * (flux - np.roll(flux, 1))
            t += dt
            s = sense(rho, dx)
        rhos.append(rho.copy())
        ss.append(s.copy())
    return x, np.array(rhos), np.array(ss)
