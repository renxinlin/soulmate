# -*- coding: utf-8 -*-
"""音频底座：16 kHz 单声道 Pcm、WAV 读写、STFT、能量断句。纯 numpy + scipy，无模型。"""
from __future__ import annotations

import wave

import numpy as np
from scipy.signal import resample_poly

TARGET_SR = 16000
EPS = 1e-8


class Pcm:
    """(channels, n) float32、±1.0。整条链路只吃这一种形态。"""

    def __init__(self, samples, sample_rate: int = TARGET_SR):
        s = np.asarray(samples, dtype=np.float32)
        self.samples = s[None, :] if s.ndim == 1 else s
        self.sample_rate = int(sample_rate)

    @property
    def channels(self) -> int:
        return int(self.samples.shape[0])

    @property
    def duration_ms(self) -> float:
        return 1000.0 * self.samples.shape[1] / self.sample_rate

    def mono(self) -> "Pcm":
        if self.channels == 1:
            return self
        return Pcm(self.samples.mean(axis=0, keepdims=True), self.sample_rate)

    def resample(self, sample_rate: int = TARGET_SR) -> "Pcm":
        if sample_rate == self.sample_rate:
            return self
        g = int(np.gcd(sample_rate, self.sample_rate))
        y = resample_poly(self.samples, sample_rate // g, self.sample_rate // g, axis=1)
        return Pcm(y, sample_rate)

    def trim_ms(self, start_ms: float, end_ms: float) -> "Pcm":
        n = self.samples.shape[1]
        a = int(max(start_ms, 0.0) * self.sample_rate / 1000.0)
        b = int(min(end_ms, self.duration_ms) * self.sample_rate / 1000.0)
        a, b = min(a, n - 1), max(min(b, n), a + 1)
        return Pcm(self.samples[:, a:b], self.sample_rate)


def load_wav(path: str, sample_rate: int | None = None) -> Pcm:
    with wave.open(path, "rb") as w:
        ch, width, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(width)
    if dtype is None:
        raise ValueError("不支持的采样位宽：%d 字节（%s）" % (width, path))
    x = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if width == 1:
        x = (x - 128.0) / 128.0
    else:
        x /= float(1 << (8 * width - 1))
    pcm = Pcm(x.reshape(-1, ch).T, sr)
    return pcm.resample(sample_rate) if sample_rate else pcm


def save_wav(path: str, pcm: Pcm) -> None:
    x = np.clip(pcm.samples, -1.0, 1.0)
    data = (x.T * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(pcm.channels)
        w.setsampwidth(2)
        w.setframerate(pcm.sample_rate)
        w.writeframes(data.tobytes())


class Stft:
    """幅度谱 / 复数谱 / 逆变换。窗长 32 ms、帧移 10 ms（16 kHz 下 512/160）。"""

    def __init__(self, n_fft: int = 512, hop: int = 160):
        self.n_fft, self.hop = n_fft, hop
        self.win = np.hanning(n_fft).astype(np.float32)
        self.n_bins = n_fft // 2 + 1

    @property
    def hop_ms(self) -> float:
        return 1000.0 * self.hop / TARGET_SR

    def forward(self, y: np.ndarray) -> np.ndarray:
        """(n,) 波形 → (F, T) 复数谱。两端各补半窗，逆变换按同一位移还原。"""
        pad = self.n_fft // 2
        y = np.pad(np.asarray(y, np.float32), (pad, pad))
        n = 1 + (len(y) - self.n_fft) // self.hop
        idx = np.arange(self.n_fft)[None, :] + self.hop * np.arange(n)[:, None]
        return np.fft.rfft(y[idx] * self.win, axis=1).T

    def inverse(self, spec: np.ndarray, n_samples: int) -> np.ndarray:
        """(F, T) 复数谱 → (n_samples,) 波形（按窗能量归一的重叠相加）。"""
        frames = np.fft.irfft(spec.T, n=self.n_fft, axis=1) * self.win
        total = self.n_fft + self.hop * (frames.shape[0] - 1)
        out, wsum = np.zeros(total, np.float64), np.zeros(total, np.float64)
        for i, fr in enumerate(frames):
            a = i * self.hop
            out[a:a + self.n_fft] += fr
            wsum[a:a + self.n_fft] += self.win ** 2
        out /= np.maximum(wsum, EPS)
        pad = self.n_fft // 2
        return out[pad:pad + n_samples].astype(np.float32)


def energy_spans(pcm: Pcm, hop_ms: float = 10.0, rel: float = 0.25,
                 min_ms: float = 300.0, gap_ms: float = 200.0,
                 pad_ms: float = 100.0) -> list[tuple[float, float]]:
    """按短时能量取语音区间 (start_ms, end_ms)；全静音时返回整段（宁可多算不可漏算）。"""
    y = pcm.samples[0]
    hop = max(int(hop_ms * pcm.sample_rate / 1000.0), 1)
    n = len(y) // hop
    if n < 4:
        return [(0.0, pcm.duration_ms)]
    e = np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(1) + EPS)
    on = e > rel * float(np.percentile(e, 95))
    edge = np.flatnonzero(np.diff(np.concatenate(([0], on.astype(np.int8), [0]))))
    spans: list[list[float]] = []
    for a, b in zip(edge[::2], edge[1::2]):
        if spans and a * hop_ms - spans[-1][1] <= gap_ms:
            spans[-1][1] = b * hop_ms
        else:
            spans.append([a * hop_ms, b * hop_ms])
    spans = [s for s in spans if s[1] - s[0] >= min_ms] or [[0.0, pcm.duration_ms]]
    dur = pcm.duration_ms
    return [(max(s[0] - pad_ms, 0.0), min(s[1] + pad_ms, dur)) for s in spans]
