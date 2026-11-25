# -*- coding: utf-8 -*-
"""自检夹具：谐波 + 共振峰 + 音节包络的**类语音**信号。

只用来验证链路正确性与测耗时，**不代表真实语音的分离精度**。
真实精度必须在板上用真人录音 + 真声纹模型复测（见 docs/multi_speaker_pipeline_v2.md §11）。
"""

from __future__ import annotations

import numpy as np

from .audio import TARGET_SR, Pcm


def speaker_wave(seconds: float = 3.0, f0: float = 120.0, formants=(600., 1500., 2600.),
                 bw=(110., 160., 240.), seed: int = 0, sr: int = TARGET_SR,
                 syll_rate: float = 3.2) -> np.ndarray:
    """一路「像人」的信号：基频微滑 + 共振峰加权谐波 + 通断音节包络。"""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    f = f0 * (1.0 + 0.05 * np.sin(2 * np.pi * 0.6 * t + rng.uniform(0, 6.28)))
    ph = 2 * np.pi * np.cumsum(f) / sr
    H = np.arange(1, min(int(sr / 2 / f0), 200))
    amp = np.prod([1.0 / (1.0 + ((H * f0 - c) / b) ** 2) for c, b in zip(formants, bw)], axis=0)
    amp = amp / (amp.max() + 1e-12)                       # 相对增益：共振峰形状与绝对量级解耦
    sel = np.flatnonzero(amp > 1e-2)
    phi = rng.uniform(0, 2 * np.pi, sel.size)
    y = (amp[sel, None] * np.cos(H[sel, None] * ph[None, :] + phi[:, None])).sum(0)
    env = np.sin(2 * np.pi * syll_rate * t + rng.uniform(0, 6.28))
    gate = (env > -0.2).astype(float)
    gate = np.convolve(gate, np.ones(sr // 200) / (sr // 200), mode="same")   # 去咔哒
    y = y * gate
    return (y / (np.abs(y).max() + 1e-9) * 0.6).astype(np.float32)


def make_talkers(n: int = 3, seconds: float = 4.0, seed: int = 0) -> tuple[list[np.ndarray], list[tuple]]:
    """n 路音色互不相同的类语音 + (f0, 共振峰) 参数，用于构造混合与算 SI-SDR。"""
    rng = np.random.default_rng(seed)
    base = rng.uniform(90, 220, n)
    fm = [(tuple(np.sort(rng.uniform(400, 900, 1)) + rng.uniform(0, 100)),
           tuple(rng.uniform(1300, 1900, 1)), tuple(rng.uniform(2400, 3100, 1))) for _ in range(n)]
    out = [speaker_wave(seconds, float(base[i]), fm[i][0] + fm[i][1] + fm[i][2], seed=seed + i)
           for i in range(n)]
    return out, [(float(base[i]), fm[i]) for i in range(n)]


def mix(claims: list[np.ndarray], gains=(0.8, 1.0, 0.9), offsets_s=(0.0, 0.4, 0.8),
        sr: int = TARGET_SR, noise: float = 0.002) -> Pcm:
    """把若干路按增益/延迟叠起来（重叠区就是题面说的「交叉重叠」）。"""
    n = max(len(c) + int(o * sr) for c, o in zip(claims, offsets_s))
    y = np.zeros(n)
    for c, g, o in zip(claims, gains, offsets_s):
        a = int(o * sr)
        y[a:a + len(c)] += g * c
    y += noise * np.random.default_rng(0).standard_normal(n)
    y = y / (np.abs(y).max() + 1e-9) * 0.9
    return Pcm(np.ascontiguousarray(y, np.float32)[None], sr)


def padded(claim: np.ndarray, offset_s: float, total: int, sr: int = TARGET_SR) -> np.ndarray:
    """把某一路对齐到混合的时间轴上，作为算 SI-SDR 的参考。"""
    out = np.zeros(total)
    a = int(offset_s * sr)
    out[a:a + len(claim)] = claim
    return out
