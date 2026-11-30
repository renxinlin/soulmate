# -*- coding: utf-8 -*-
"""分离层：录入谱模板当固定字典，只解激活 H，Wiener 掩码出每路波形。

不做盲源分离、不迭代字典、不投影到 mel 带域 —— 二十行乘性更新 + 一次掩码就是全部。
各轨掩码按成分归一 ⇒ 各轨之和恒等于混合（差 iSTFT 重构误差），所以「残差」只能取
拟合意义上的总变差距离 ``Σ|V-GH| / (2ΣV)``，不能拿时域相减去量。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .audio import EPS, TARGET_SR, Pcm, Stft
from .voiceprint import SpeakerRecord, active_frames


@dataclass
class Track:
    """一路分离结果：谁（可空）、波形、占混合的能量份额、有声时长。"""

    cue: SpeakerRecord | None
    samples: np.ndarray
    share: float
    activity_ms: float

    @property
    def speaker_id(self) -> str | None:
        return self.cue.speaker_id if self.cue else None


class TemplateSeparator:
    def __init__(self, stft: Stft, iters: int = 30, mask_power: float = 2.0,
                 min_share: float = 0.02):
        self.stft, self.iters, self.mask_power, self.min_share = stft, iters, mask_power, min_share

    def separate(self, mix: Pcm, cues: Sequence[SpeakerRecord]) -> tuple[list[Track], float]:
        """返回 (每路 Track, 未解释残差 TV)。无 cue 时返回 ([], 1.0)。"""
        y = mix.resample(TARGET_SR).mono().samples[0]
        if not cues or len(y) < self.stft.n_fft:
            return [], 1.0
        spec = self.stft.forward(y)
        v = np.abs(spec)
        on = active_frames(v)
        g = np.stack([c.template for c in cues], axis=1).astype(np.float64)   # (F, K)
        h = self._fit(v, g)                                                  # (K, T)
        comp = g[:, :, None] * h[None, :, :]                                 # (F, K, T)
        tot = float(v[:, on].sum()) + EPS
        # 未解释 = 拟合谱与观测谱的总变差距离（形状差，不是能量差）：
        # 只差一人时 "ΣGH/ΣV" 恒≈1、毫无判别力，TV 距离才有区分度（实测 0.10 vs 0.25）
        residual = float(np.abs(v[:, on] - comp[:, :, on].sum(axis=1)).sum() / (2.0 * tot))
        masks = self._masks(comp)                                            # (K, F, T)
        tracks = []
        for k, cue in enumerate(cues):
            share = float((masks[k] * v)[:, on].sum() / tot)
            if share < self.min_share:
                continue
            act = on & (masks[k].max(axis=0) >= 0.5 * masks[k].max(axis=0).max())
            tracks.append(Track(cue, self.stft.inverse(masks[k] * spec, len(y)), share,
                                float(act.sum()) * self.stft.hop_ms))
        return tracks, residual

    # ---- 内部 -----------------------------------------------------------
    def _fit(self, v: np.ndarray, g: np.ndarray) -> np.ndarray:
        """固定 G 解 H（KL 型乘性更新，30 次），返回 (K, T)。"""
        h = np.full((g.shape[1], v.shape[1]), 1.0 / g.shape[1])
        for _ in range(self.iters):
            h *= (g.T @ (v / (g @ h + EPS))) / (g.sum(axis=0)[:, None] + EPS)
        return h

    def _masks(self, comp: np.ndarray) -> np.ndarray:
        """(F,K,T) 成分幅度 → (K,F,T) 掩码，按成分维归一到 1。"""
        p = np.maximum(comp, EPS) ** self.mask_power
        p /= p.sum(axis=1, keepdims=True)
        return np.transpose(p, (1, 0, 2))
