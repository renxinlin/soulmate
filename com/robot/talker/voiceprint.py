# -*- coding: utf-8 -*-
"""声纹层：嵌入后端（可插拔）+ 分离用的谱模板 + 录入库。

  CamPlusBackend  板上真实路径：``iic/speech_campplus_sv_zh-cn_16k-common``（funasr）
  StatsVoiceprint 兜底：log 频带能量的均值/方差，无权重、无依赖，只够跑通链路

本沙箱没有 funasr ⇒ ``CamPlusBackend`` 按仓库 ``com/robot/models/asr`` 的调用写法实现，未运行验证。
"""
from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .audio import EPS, TARGET_SR, Pcm, Stft

CAMPLUS = "iic/speech_campplus_sv_zh-cn_16k-common"


class IVoiceprintBackend(ABC):
    """声纹后端：输入一段语音，输出 L2 归一化的说话人向量。"""

    name = "abstract"
    model_id = "abstract"

    @property
    def trustworthy(self) -> bool:
        """向量能否用于对外身份结论。兜底实现必须是 False。"""
        return True

    @abstractmethod
    def embed(self, pcm: Pcm) -> np.ndarray:
        """16 kHz 单声道 → (D,) float32，已 L2 归一。"""

    def warmup(self) -> None:
        """首帧含权重加载与建图，会话前必须预热。"""


class CamPlusBackend(IVoiceprintBackend):
    """CAM++ 说话人向量。funasr 未装进本沙箱 ⇒ 未经运行验证。"""

    def __init__(self, model: str = CAMPLUS, device: str = "cpu", **kw):
        from funasr import AutoModel

        kw.setdefault("disable_update", True)
        self._m = AutoModel(model=model, device=device, **kw)
        self.name = "campplus"
        self.model_id = model

    def embed(self, pcm: Pcm) -> np.ndarray:
        y = pcm.resample(TARGET_SR).mono().samples[0].astype(np.float32)
        res = self._m.generate(input=y) or []
        if not res:
            raise RuntimeError("CAM++ 没有返回结果")
        e = res[0].get("spk_embedding", res[0].get("embedding"))
        if e is None:
            raise KeyError("CAM++ 返回里没有 spk_embedding：%s" % list(res[0]))
        v = e.detach().cpu().numpy() if hasattr(e, "detach") else np.asarray(e)
        v = np.asarray(v, np.float32).reshape(-1)
        return v / (np.linalg.norm(v) + EPS)

    def warmup(self) -> None:
        self.embed(Pcm(np.zeros(TARGET_SR // 2, np.float32)))


class StatsVoiceprint(IVoiceprintBackend):
    """兜底：48 个 log 频带能量的均值 + 标准差（96 维）。**身份结论不可对外。**"""

    name = "stats"
    model_id = "stats-bandlog-48"
    N_BANDS = 48

    def __init__(self):
        edges = np.geomspace(80.0, 7600.0, self.N_BANDS + 1)
        self.edges = edges

    @property
    def trustworthy(self) -> bool:
        return False

    def bands(self, mag: np.ndarray, freqs: np.ndarray) -> np.ndarray:
        """(F, T) 幅度谱 → (n_bands, T) 对数能量。"""
        idx = np.searchsorted(freqs, self.edges)
        out = np.zeros((self.N_BANDS, mag.shape[1]), np.float32)
        for b in range(self.N_BANDS):
            a, z = idx[b], max(idx[b + 1], idx[b] + 1)
            out[b] = np.log(mag[a:z].mean(axis=0) + 1e-4)
        return out

    def embed(self, pcm: Pcm) -> np.ndarray:
        stft = Stft()
        y = pcm.resample(TARGET_SR).mono().samples[0]
        mag = np.abs(stft.forward(y))
        freqs = np.fft.rfftfreq(stft.n_fft, 1.0 / TARGET_SR)
        b = self.bands(mag, freqs)[:, active_frames(mag)]
        v = np.concatenate([b.mean(axis=1), b.std(axis=1)]).astype(np.float32)
        return v / (np.linalg.norm(v) + EPS)


def active_frames(mag: np.ndarray, rel: float = 0.10) -> np.ndarray:
    """有声帧布尔线：帧能量高于峰值的一定比例。分离与模板都只用这些帧。"""
    e = mag.sum(axis=0)
    return e > max(rel * float(e.max()), EPS)


@dataclass
class SpectralTemplate:
    """分离用的平均幅度谱（L1 归一），只覆盖真正说话的帧。"""

    values: np.ndarray

    @classmethod
    def from_pcm(cls, pcm: Pcm, stft: Stft) -> "SpectralTemplate":
        y = pcm.resample(TARGET_SR).mono().samples[0]
        mag = np.abs(stft.forward(y))
        on = active_frames(mag)
        g = mag[:, on].mean(axis=1) if on.any() else mag.mean(axis=1)
        return cls((g / (g.sum() + EPS)).astype(np.float32))


@dataclass
class SpeakerRecord:
    speaker_id: str
    embedding: np.ndarray
    template: np.ndarray
    source_ms: float


class VoiceprintStore:
    """录入库：内存字典 + 可选 npz 落盘；``model_id`` 不同直接拒载，不静默混用。"""

    def __init__(self, backend: IVoiceprintBackend, stft: Stft, path: str | None = None):
        self.backend, self.stft, self.path = backend, stft, path
        self.records: dict[str, SpeakerRecord] = {}

    def enroll(self, speaker_id: str, pcm: Pcm) -> SpeakerRecord:
        pcm = pcm.resample(TARGET_SR).mono()
        rec = SpeakerRecord(speaker_id, self.backend.embed(pcm),
                            SpectralTemplate.from_pcm(pcm, self.stft).values, pcm.duration_ms)
        self.records[speaker_id] = rec
        return rec

    def cues(self) -> list[SpeakerRecord]:
        return list(self.records.values())

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(self.path, exist_ok=True)
        names = list(self.records)
        np.savez(os.path.join(self.path, "voices.npz"),
                 names=np.array(names),
                 embeddings=np.stack([self.records[n].embedding for n in names]) if names
                 else np.zeros((0, 1), np.float32),
                 templates=np.stack([self.records[n].template for n in names]) if names
                 else np.zeros((0, 1), np.float32),
                 source_ms=np.array([self.records[n].source_ms for n in names], np.float32))
        meta = {"model_id": self.backend.model_id, "n_fft": self.stft.n_fft,
                "items": [{"speaker_id": n, "source_ms": self.records[n].source_ms}
                          for n in names]}
        with open(os.path.join(self.path, "index.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)

    def load(self) -> None:
        if not self.path:
            return
        zpath = os.path.join(self.path, "voices.npz")
        mpath = os.path.join(self.path, "index.json")
        if not (os.path.exists(zpath) and os.path.exists(mpath)):
            return
        with open(mpath, encoding="utf-8") as fh:
            meta = json.load(fh)
        if meta.get("model_id") != self.backend.model_id:
            raise ValueError("声纹库由 %r 生成，当前后端 %r，拒绝加载"
                             % (meta.get("model_id"), self.backend.model_id))
        z = np.load(zpath, allow_pickle=False)
        src = {it["speaker_id"]: it.get("source_ms", 0.0) for it in meta.get("items", [])}
        self.records = {str(n): SpeakerRecord(str(n), z["embeddings"][i], z["templates"][i],
                                             float(src.get(str(n), 0.0)))
                        for i, n in enumerate(z["names"])}
