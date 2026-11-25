# -*- coding: utf-8 -*-
"""音频底座：WAV 读写、重采样、STFT/iSTFT、分离质量度量。

只依赖 numpy / scipy / 标准库 wave，K11C(RK3566) 上纯 CPU 可跑。
16 kHz 是硬前提：DOA 混叠、声纹模型、模板谱都按 16 kHz 标定。
"""

from __future__ import annotations

import wave
from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly

TARGET_SR = 16000


@dataclass(frozen=True)
class Pcm:
    samples: np.ndarray  # (C, n) float32 in [-1, 1]；单通道时 C == 1
    sample_rate: int

    @property
    def channels(self) -> int:
        return self.samples.shape[0]

    @property
    def duration_ms(self) -> float:
        return 1000.0 * self.samples.shape[1] / self.sample_rate

    def mono(self) -> "Pcm":
        """多通道取均值；仅用于「先下混再分离」的退化路径，阵列主路径不要用它。"""
        if self.channels == 1:
            return self
        return Pcm(self.samples.mean(axis=0, keepdims=True).astype(np.float32), self.sample_rate)

    def resample(self, sr: int) -> "Pcm":
        if sr == self.sample_rate:
            return self
        g = np.gcd(sr, self.sample_rate)
        out = resample_poly(self.samples, sr // g, self.sample_rate // g, axis=1)
        return Pcm(out.astype(np.float32), sr)

    def trim_ms(self, start_ms: float, end_ms: float) -> "Pcm":
        a = int(start_ms * self.sample_rate / 1000)
        b = min(int(end_ms * self.sample_rate / 1000), self.samples.shape[1])
        return Pcm(self.samples[:, a:b], self.sample_rate)


def load_wav(path: str, target_sr: int = TARGET_SR) -> Pcm:
    with wave.open(path, "rb") as w:
        n_ch, width, sr, n_fr = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n_fr)
    if width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"仅支持 8/16 bit PCM：{path} 是 {width * 8} bit")
    samples = data.reshape(-1, n_ch).T if n_ch > 1 else data.reshape(1, -1)
    return Pcm(np.ascontiguousarray(samples, dtype=np.float32), sr).resample(target_sr)


def save_wav(path: str, pcm: Pcm) -> None:
    data = np.clip(pcm.samples, -1.0, 1.0)
    with wave.open(path, "wb") as w:
        w.setnchannels(pcm.channels)
        w.setsampwidth(2)
        w.setframerate(pcm.sample_rate)
        w.writeframes((data.T.reshape(-1) * 32767.0).astype("<i2").tobytes())


class Stft:
    """定长帧 + 重叠相加。RKNN 侧同理：帧长必须固定，不许动态 shape。"""

    def __init__(self, frame_ms: float = 32.0, hop_ms: float = 16.0, n_fft: int = 512):
        self.frame = int(frame_ms * TARGET_SR / 1000)
        self.hop = int(hop_ms * TARGET_SR / 1000)
        self.n_fft = n_fft
        self.win = np.hanning(self.frame + 1)[:-1].astype(np.float32)

    def forward(self, y: np.ndarray) -> np.ndarray:
        """(n,) -> (F, T) complex64"""
        y = np.asarray(y, dtype=np.float32)
        pad = self.frame if y.shape[0] < self.frame else 0
        y = np.pad(y, (0, pad))
        idx = np.arange(self.frame)[None, :] + self.hop * np.arange(
            1 + (y.shape[0] - self.frame) // self.hop)[:, None]
        frames = y[idx] * self.win
        spec = np.fft.rfft(frames, n=self.n_fft, axis=1).T
        return np.ascontiguousarray(spec, dtype=np.complex64)

    def inverse(self, spec: np.ndarray, n_out: int) -> np.ndarray:
        frames = np.fft.irfft(spec.T, n=self.n_fft, axis=1) * self.win
        out = np.zeros(n_out + self.frame, dtype=np.float32)
        for i, f in enumerate(frames):
            out[i * self.hop: i * self.hop + self.frame] += f
        denom = np.zeros_like(out)
        for i in range(len(frames)):
            denom[i * self.hop: i * self.hop + self.frame] += self.win ** 2
        return out[:n_out] / np.maximum(denom[:n_out], 1e-8)

    @property
    def freqs(self) -> np.ndarray:
        return np.fft.rfftfreq(self.n_fft, 1.0 / TARGET_SR)


def mel_bank(n_bands: int, n_fft: int, fmax: float = 8000.0) -> np.ndarray:
    """(n_bands, n_fft/2+1) mel 三角滤波器组（未归一，退化带自然变窄）。

    声纹前端和分离的带域拟合共用这一张表：单通道分离要在「像人耳」的粗谱上判归属，
    在 257 个细 bin 上拟合一路平均谱模板只会得到一堆谐波梳齿残差。
    """
    mel = np.linspace(0.0, 2595.0 * np.log10(1 + fmax / 700.0), n_bands + 2)
    e = (700.0 * (10 ** (mel / 2595.0) - 1.0)) * n_fft / TARGET_SR
    f = np.arange(n_fft // 2 + 1)[None, :]
    l, c, r = e[:-2][:, None], e[1:-1][:, None], e[2:][:, None]
    up = np.clip((f - l) / np.maximum(c - l, 1e-6), 0.0, 1.0)
    dn = np.clip((r - f) / np.maximum(r - c, 1e-6), 0.0, 1.0)
    return np.minimum(up, dn)


def si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    """尺度不变信噪比（dB）。分离质量的标准度量，SI-SDRi = 分离后 − 混合基线。"""
    n = min(ref.shape[0], est.shape[0])
    ref, est = ref[-n:], est[-n:]
    ref = ref - ref.mean()
    est = est - est.mean()
    s = np.dot(est, ref) / max(np.dot(ref, ref), 1e-12) * ref
    noise = est - s
    return float(10 * np.log10(max(np.dot(s, s), 1e-12) / max(np.dot(noise, noise), 1e-12)))


def energy_activity(mask: np.ndarray, threshold: float = 0.35) -> np.ndarray:
    """谱掩码 (F, T) -> 逐帧 0/1 活动，用于活动线与 ASR 送帧裁剪。"""
    return (mask.mean(axis=0) > threshold).astype(np.uint8)
