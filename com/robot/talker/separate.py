# -*- coding: utf-8 -*-
"""分离层：声纹驱动的目标提取 + 盲源分离，两条腿同一接口（拟合都在 mel 带域，掩码升回细 bin）。

现实约束：板上没有可商用的中文 TSE 权重（WeSep master 不提供预训练权重），
所以本文件给三种可实现的东西——
  NmfSeparator("exemplar")  用录入语音的谱模板当固定字典 ⇒ 真正的「声纹驱动分离」，零权重、可跑
  NmfSeparator("blind")     无监督 NMF ⇒ 题面要求的「盲源分离」，人数未知时先过它再贴声纹
  OnnxTargetExtractor       真 TSE 模型插槽（ONNX/RKNN 导出即插即用），无权重时明确不可用
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .audio import Pcm, Stft, energy_activity, mel_bank
from .voiceprint import SpeakerRecord

EPS = 1e-10


@dataclass
class SeparatedSource:
    samples: np.ndarray          # (n,) float32
    activity: np.ndarray         # (T,) uint8 逐帧活动
    mask_mean: float             # 平均掩码增益，≈ 该路占混合能量的比例
    method: str
    speaker_id: str | None = None
    residual_of: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def is_residual(self) -> bool:
        return self.residual_of is not None


class ISeparator(ABC):
    name: str = "abstract"

    @abstractmethod
    def separate(self, mix: Pcm, cues: Sequence[SpeakerRecord]) -> list[SeparatedSource]:
        """cues 为空 ⇒ 走无监督分支；非空 ⇒ 走目标条件分支。"""

    def unexplained(self, mix: Pcm, cues: Sequence[SpeakerRecord]) -> float | None:
        """已知 cue 解释不了的**谱域**能源占比。None = 该后端给不出这个量 ⇒ 不得建临时声纹。"""
        return None

    def share_of(self, mix: Pcm, cues: Sequence[SpeakerRecord], target: int) -> float | None:
        """cue[target] 参与联合分离时拿到的能量份额，反身验证用（下限＝有解释力，上限＝别是混合本身）。
        同上，None 表示测不了。"""
        return None


def _masks(vh: np.ndarray, v: np.ndarray, beta: float) -> np.ndarray:
    """vh (·, K, T) 各成分谱 → Wiener 掩码，逐帧在成分维归一。"""
    m = vh / (vh.sum(axis=1, keepdims=True) + EPS)
    return m ** beta if beta != 1.0 else m


def _apply(spec: np.ndarray, mask: np.ndarray, stft: Stft, n: int) -> np.ndarray:
    return stft.inverse(spec * mask, n)


def _band_weights(bank: np.ndarray) -> np.ndarray:
    """(nb, F) → (F, nb)：每个细 bin 按覆盖它的 mel 滤波器加权 ⇒ 带域结果升回细 bin。"""
    return np.ascontiguousarray(bank.T / (bank.sum(axis=1) + EPS)[None, :])


class NmfSeparator(ISeparator):
    """KL 乘法更新 NMF，拟合在 mel 带域做，掩码升回细 bin。

    为什么在带域：单列「平均谱」模板在 257 个细 bin 上根本拟合不了谐波梳齿，欠拟合残差
    常年 ≈0.50，把「有人没录入」的信号整个淹没；投到 32 个 mel 带后覆盖齐全 ≈0.20、
    缺一人 ≈0.30+，残差量才开始有用，顺带把每次乘加从 257×T 降到 32×T（RK3566 上更省）。
    exemplar 模式只解激活 H（字典钉死在录入模板上）；blind 模式 G/H 都解。
    """

    name = "nmf"

    def __init__(self, stft: Stft, mode: str = "exemplar", n_iters: int = 60,
                 blind_k: int = 3, mask_beta: float = 1.0, active_threshold: float = 0.35,
                 n_bands: int = 32, seed: int = 0):
        assert mode in ("exemplar", "blind"), mode
        self.stft, self.mode, self.n_iters = stft, mode, n_iters
        self.blind_k, self.mask_beta = blind_k, mask_beta
        self.active_threshold, self.seed = active_threshold, seed
        bank = mel_bank(n_bands, stft.n_fft)
        self.bank = np.ascontiguousarray(bank / (bank.sum(axis=1, keepdims=True) + EPS))
        self.up = _band_weights(self.bank)

    def separate(self, mix: Pcm, cues: Sequence[SpeakerRecord]) -> list[SeparatedSource]:
        y, spec, v = self._spectra(mix)
        vb = self.bank @ v                                    # (nb, T) 带域功率
        if self.mode == "exemplar" and cues:
            g, ids = self._templates(cues), [c.speaker_id for c in cues]
            h = self._solve_h(vb, g, self.n_iters)
        else:
            g, ids = self._blind(vb.shape[0]), [None] * self.blind_k
            h = self._solve_gh(vb, g, self.n_iters)

        mb = _masks(g[:, :, None] * h[None, :, :], vb, self.mask_beta)   # (nb, K, T)
        masks = self._to_bins(mb, v.shape[0], g.shape[1])
        tot = v.sum() + EPS
        # 活动门限按成分数折算：K 路的平均份额是 1/K，固定 0.35 时 K=4 会把正常人算成没说话
        act_thr = self.active_threshold * 2.0 / g.shape[1]
        return [SeparatedSource(_apply(spec, masks[:, k, :], self.stft, len(y)),
                                energy_activity(masks[:, k, :], act_thr),
                                float((v * masks[:, k, :]).sum() / tot),  # 按能量加权的掩码占比
                                self.mode, ids[k], meta={"nmf_iters": self.n_iters,
                                                         "bands": self.bank.shape[0]})
                for k in range(g.shape[1])]

    def unexplained(self, mix: Pcm, cues: Sequence[SpeakerRecord]) -> float:
        """已知模板解释不了的带域能源占比 —— 残差状态机的输入量。

        两处都不能用「混合减去各轨」：掩码在成分维归一，有能量处各路之和就是混合，
        时域相减只剩 iSTFT 的固定重构误差（实测 ≈-29 dB，缺不缺人都是这个数）；
        细 bin 上的拟合误差也不行，谐波梳齿让常年 0.5 的模型噪声盖过缺人信号。
        """
        if not cues:
            return 1.0
        return self._fit_error(self._spectra(mix)[2], cues)

    def share_of(self, mix: Pcm, cues: Sequence[SpeakerRecord], target: int) -> float:
        """第 target 个 cue 在「cues 一起分」时拿到的能量份额 —— 反身验证的判据。

        匹配层要同时卡下限和上限：份额太小 = 解释不了东西，份额≈1 = 它就是混合本身。
        """
        _, _, v = self._spectra(mix)
        return self.share_from(v, cues, target)

    def share_from(self, v: np.ndarray, cues: Sequence[SpeakerRecord], target: int) -> float:
        """同上，但直接吃细域功率，省一次 STFT。"""
        vb = self.bank @ v
        g = self._templates(cues)
        mb = _masks(g[:, :, None] * self._solve_h(vb, g, self.n_iters)[None, :, :],
                    vb, self.mask_beta)
        m = self._to_bins(mb, v.shape[0], g.shape[1])[:, target, :]
        return float((v * m).sum() / (v.sum() + EPS))

    def _fit_error(self, v: np.ndarray, cues: Sequence[SpeakerRecord]) -> float:
        vb, g = self.bank @ v, self._templates(cues)
        rec = g @ self._solve_h(vb, g, self.n_iters)
        return float(min(np.maximum(vb - rec, 0.0).sum() / (vb.sum() + EPS), 1.0))

    def _to_bins(self, mb: np.ndarray, f: int, k: int) -> np.ndarray:
        """带域掩码 (nb,K,T) → 细 bin 掩码 (F,K,T)。

        升回来之后必须在成分维重新归一：一是插值本身会改变总量，二是少数 bin 落在所有
        mel 三角形之外（响应为 0）。加 EPS 下限再归一，这些 bin 退化成等分而不是整段丢失，
        分割性 Σ_k m_k ≡ 1 才真正成立 ——「混合减去各轨」之所以量不到人，根子就在这里。
        """
        m = (self.up @ mb.reshape(self.bank.shape[0], -1)).reshape(f, k, -1) + EPS
        return m / m.sum(axis=1, keepdims=True)

    # ---- 内部 -----------------------------------------------------------
    def _spectra(self, mix: Pcm) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = mix.resample(16000).mono().samples[0]
        spec = self.stft.forward(y)
        return y, spec, (np.abs(spec) ** 2).astype(np.float64)

    # ---- 字典构造与求解 -------------------------------------------------
    def _templates(self, cues: Sequence[SpeakerRecord]) -> np.ndarray:
        """录入模板（细 bin 平均谱）投到带域并按列归一 —— 字典列钉死，只让激活动。"""
        f = self.bank.shape[1]
        cols = []
        for c in cues:
            tpl = np.asarray(c.template, dtype=np.float64)
            cols.append(self.bank @ (tpl / (tpl.mean() + EPS) if len(tpl) == f else np.ones(f)))
        g = np.stack(cols, axis=1)
        return np.ascontiguousarray(g / (g.mean(0, keepdims=True) + EPS))

    def _blind(self, nb: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        g = rng.random((nb, self.blind_k)) + 0.1
        return g / (g.mean(0, keepdims=True) + EPS)

    def _solve_h(self, v: np.ndarray, g: np.ndarray, iters: int) -> np.ndarray:
        """固定字典解激活：H ← H · (Gᵀ (V/ĜH)) / (Gᵀ 1)。"""
        k = g.shape[1]
        h = np.maximum(v.mean(0), EPS)[None, :] * np.ones((k, 1)) / k
        gt1 = g.sum(0)[:, None] + EPS
        for _ in range(iters):
            r = v / (g @ h + EPS)
            h = np.maximum(h * ((g.T @ r) / gt1), EPS)
        return h

    def _solve_gh(self, v: np.ndarray, g: np.ndarray, iters: int) -> np.ndarray:
        """盲分支：G、H 交替乘法更新。H ← H·(Gᵀ r)/(Gᵀ1)，G ← G·(r Hᵀ)/(1 Hᵀ)。"""
        h = np.maximum(v.mean(0), EPS)[None, :] * np.ones((g.shape[1], 1)) / g.shape[1]
        for _ in range(iters):
            r = v / (g @ h + EPS)
            h = np.maximum(h * ((g.T @ r) / (g.sum(0)[:, None] + EPS)), EPS)
            g = np.maximum(g * ((r @ h.T) / (h.sum(1)[None, :] + EPS)), EPS)
        return h


class OnnxTargetExtractor(ISeparator):
    """真·声纹条件提取插槽。约定图：输入 (1, F, T) 幅度谱 + (dim,) 目标向量，输出 (K=1, F, T) 掩码。

    RKNN 导出时把 STFT/iSTFT 放在图外（本类正是这么调用的），图内不许出现 Softmax /
    通用 MatMul / SDPA，否则 RK3566 编不过。
    """

    name = "tse-onnx"

    def __init__(self, stft: Stft, model_path: str, spec_input: str, emb_input: str,
                 mask_output: str, active_threshold: float = 0.35):
        import onnxruntime as ort

        self.stft = stft
        self.sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.io = (spec_input, emb_input, mask_output)
        self.active_threshold = active_threshold

    def separate(self, mix: Pcm, cues: Sequence[SpeakerRecord]) -> list[SeparatedSource]:
        if not cues:
            raise ValueError("目标提取需要至少一个 cue")
        y = mix.resample(16000).mono().samples[0]
        spec = self.stft.forward(y)
        v = np.abs(spec).astype(np.float32)[None]
        out = []
        for c in cues:
            m = np.asarray(self.sess.run(
                [self.io[2]], {self.io[0]: v, self.io[1]: c.embedding[None].astype(np.float32)})[0])[0]
            s = self.stft.inverse(spec * m.clip(0, 1), len(y))
            out.append(SeparatedSource(s, energy_activity(m, self.active_threshold),
                                       float(m.mean()), self.name, c.speaker_id))
        return out


class PassthroughSeparator(ISeparator):
    """降级态：不分离，整条混合当一路。用于许可/算力闸门未放行时的 M2 路径。"""

    name = "none"

    def __init__(self, stft: Stft, active_threshold: float = 0.35):
        self.stft, self.active_threshold = stft, active_threshold

    def separate(self, mix: Pcm, cues: Sequence[SpeakerRecord]) -> list[SeparatedSource]:
        y = mix.resample(16000).mono().samples[0]
        t = self.stft.forward(y).shape[1]
        return [SeparatedSource(y, np.ones(t, np.uint8), 1.0, self.name,
                                cues[0].speaker_id if cues else None)]
