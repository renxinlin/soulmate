# -*- coding: utf-8 -*-
"""声纹层：嵌入后端（可插拔）+ 录入库 + 分离用的谱模板。

三个后端是同一接口的三种现实：
  CamPlusBackend        板上真实路径（modelscope / funasr 环境），本沙箱未安装 ⇒ 未实测
  OnnxVoiceprintBackend 已导出 ONNX 的嵌入模型，onnxruntime 可直接跑
  StatsVoiceprint       零依赖兜底，够跑通链路与做单测，**不可用于任何精度承诺**
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from .audio import Pcm, Stft, TARGET_SR, mel_bank

EPS = 1e-8


_mel_bank = mel_bank          # mel 三角滤波器组住在 audio 底座，声纹与分离共用


def log_mel(y: np.ndarray, n_mels: int = 80, n_fft: int = 512, hop: int = 160) -> np.ndarray:
    """(T, n_mels) log-mel，逐句均值方差归一。与常见声纹前端口径一致。"""
    y = np.asarray(y, dtype=np.float64)
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    pos = np.arange(n_fft)[None, :] + hop * np.arange(1 + (len(y) - n_fft) // hop)[:, None]
    spec = np.abs(np.fft.rfft(y[pos] * np.hanning(n_fft), n=n_fft, axis=1)) ** 2
    fe = np.log(np.maximum(spec @ _mel_bank(n_mels, n_fft).T, EPS))
    return (fe - fe.mean()) / (fe.std() + EPS)


class IVoiceprintBackend(ABC):
    @property
    @abstractmethod
    def model_id(self) -> str: ...

    @property
    @abstractmethod
    def dim(self) -> int: ...

    @property
    def trustworthy(self) -> bool:
        """False ⇒ 该后端只能跑通链路，报告里的身份字段必须降级标注。"""
        return True

    @abstractmethod
    def embed(self, pcm: Pcm) -> np.ndarray:
        """输入任意长度语音，输出 L2 归一化的 (dim,) 向量。"""

    def warmup(self) -> None:
        """板上必须预热（首帧含图编译/内存分配，实测差一个数量级）。"""
        self.embed(Pcm(np.zeros((1, TARGET_SR), np.float32), TARGET_SR))


class StatsVoiceprint(IVoiceprintBackend):
    """兜底：log-mel 的均值+标准差。音色敏感但易受信道/内容影响，只做骨架验证。"""

    def __init__(self, n_mels: int = 80):
        self._n = n_mels

    model_id = "stats-logmel-80"

    @property
    def dim(self) -> int:
        return 2 * self._n

    @property
    def trustworthy(self) -> bool:
        return False

    def embed(self, pcm: Pcm) -> np.ndarray:
        fe = log_mel(pcm.mono().samples[0])
        if len(fe) == 0:
            return np.zeros(self.dim, np.float32)
        v = np.concatenate([fe.mean(0), fe.std(0) + 1e-3])
        return (v / (np.linalg.norm(v) + EPS)).astype(np.float32)


class OnnxVoiceprintBackend(IVoiceprintBackend):
    """ONNX 嵌入模型：input_kind 决定喂波形还是喂 fbank，输出取第一个张量。"""

    def __init__(self, path: str, input_kind: str = "fbank", n_mels: int = 80):
        import onnxruntime as ort  # 延迟导入：不在 CI 硬依赖里

        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name
        self.input_kind, self.n_mels = input_kind, n_mels
        self.path = path
        try:  # 静态形状时省一次探测
            self._dim = int(np.prod(self.sess.get_outputs()[0].shape[1:]))
        except TypeError:
            self._dim = None

    @property
    def model_id(self) -> str:
        return f"onnx:{os.path.splitext(os.path.basename(self.path))[0]}"

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = self.embed(Pcm(np.random.randn(1, 32000).astype(np.float32),
                                       TARGET_SR)).size
        return self._dim

    def embed(self, pcm: Pcm) -> np.ndarray:
        y = pcm.resample(TARGET_SR).mono().samples[0]
        x = y[None, :] if self.input_kind == "waveform" else log_mel(y, self.n_mels)[None]
        v = np.asarray(self.sess.run([self.output_name], {self.input_name: x.astype(np.float32)})[0])
        v = v.reshape(v.shape[0] if v.ndim > 1 else 1, -1).mean(0)
        return (v / (np.linalg.norm(v) + EPS)).astype(np.float32)


class CamPlusBackend(IVoiceprintBackend):
    """板上真实路径。modelscope 未在本沙箱安装 ⇒ 该适配器只按公开 API 写就，未经运行验证。"""

    def __init__(self, model: str = "iic/speech_campplus_sv_zh-cn_16k-common"):
        from modelscope.pipelines import pipeline  # 延迟导入
        from modelscope.utils.constant import Tasks

        self._p = pipeline(task=Tasks.speaker_verification, model=model)
        self._id, self._dim = model, None

    @property
    def model_id(self) -> str:
        return self._id

    @property
    def dim(self) -> int:
        if self._dim is None:  # 探一次，别把维度写死成 192 或 512
            self._dim = self.embed(Pcm(np.random.randn(1, 32000).astype(np.float32),
                                       TARGET_SR)).size
        return self._dim

    def embed(self, pcm: Pcm) -> np.ndarray:
        out = self._p([pcm.resample(TARGET_SR).mono().samples[0].tolist()], output_emb=True)
        v = np.asarray(out["spk_embedding"], dtype=np.float32).ravel()
        return (v / (np.linalg.norm(v) + EPS)).astype(np.float32)


@dataclass
class SpectralTemplate:
    """录入语音的平滑平均功率谱，作为 exemplar 分离的固定字典列（F,)。"""

    values: np.ndarray
    frames: int

    @classmethod
    def from_pcm(cls, pcm: Pcm, stft: Stft, smooth_hz: float = 240.0) -> "SpectralTemplate":
        power = np.abs(stft.forward(pcm.resample(TARGET_SR).mono().samples[0])) ** 2
        mean = power.mean(axis=1) if power.shape[1] else np.zeros(stft.n_fft // 2 + 1)
        k = max(1, int(smooth_hz / (TARGET_SR / stft.n_fft)))
        pad = np.pad(mean, (k, k), mode="edge")
        sm = np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), mode="same")[k:-k]
        return cls((sm / (sm.mean() + EPS)).astype(np.float32), power.shape[1])


@dataclass
class SpeakerRecord:
    speaker_id: str
    embedding: np.ndarray
    template: np.ndarray
    source_ms: float
    provisional: bool = False
    verified: bool = True
    meta: dict = field(default_factory=dict)


class VoiceprintStore:
    """录入 = 嵌入 + 谱模板同时落库；临时声纹只在内存，会话结束 reclaim。"""

    def __init__(self, backend: IVoiceprintBackend, stft: Stft, path: str | None = None):
        self.backend, self.stft, self.path = backend, stft, path
        self.records: dict[str, SpeakerRecord] = {}

    def enroll(self, speaker_id: str, pcm: Pcm, provisional: bool = False,
               verified: bool = True) -> SpeakerRecord:
        pcm = pcm.resample(TARGET_SR)
        rec = SpeakerRecord(speaker_id, self.backend.embed(pcm),
                            SpectralTemplate.from_pcm(pcm, self.stft).values,
                            pcm.duration_ms, provisional, verified,
                            {"model_id": self.backend.model_id})
        self.records[speaker_id] = rec
        return rec

    def matrix(self, include_provisional: bool = True) -> tuple[np.ndarray, list[str]]:
        rs = [r for r in self.records.values() if include_provisional or not r.provisional]
        if not rs:
            return np.zeros((0, self.backend.dim), np.float32), []
        return np.stack([r.embedding for r in rs]), [r.speaker_id for r in rs]

    def templates(self, ids: list[str]) -> np.ndarray:
        """(F, K) 非负字典列；缺失模板的 id 用全 1 占位（等于不施加谱约束）。"""
        f = self.stft.n_fft // 2 + 1
        cols = [self.records[i].template if i in self.records and len(self.records[i].template) == f
                else np.ones(f, np.float32) for i in ids]
        return np.stack(cols, axis=1)

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(self.path, exist_ok=True)
        np.savez_compressed(os.path.join(self.path, "voices.npz"),
                            **{r.speaker_id: np.concatenate([r.embedding, r.template])
                               for r in self.records.values() if not r.provisional},
                            )
        with open(os.path.join(self.path, "index.json"), "w", encoding="utf-8") as fh:
            json.dump({"backend_model_id": self.backend.model_id,
                       "template_len": int(self.stft.n_fft // 2 + 1),
                       "embedding_dim": int(self.backend.dim),
                       "speakers": [r.speaker_id for r in self.records.values() if not r.provisional]},
                      fh, ensure_ascii=False, indent=1)

    def load(self) -> None:
        if not self.path or not os.path.exists(os.path.join(self.path, "index.json")):
            return
        with open(os.path.join(self.path, "index.json"), encoding="utf-8") as fh:
            idx = json.load(fh)
        if idx["backend_model_id"] != self.backend.model_id:
            raise ValueError(f"声纹后端换版：库={idx['backend_model_id']} 现用={self.backend.model_id}")
        d = np.load(os.path.join(self.path, "voices.npz"))
        dim, tpl = int(idx["embedding_dim"]), int(idx["template_len"])
        for sid in idx["speakers"]:
            v = d[sid]
            self.records[sid] = SpeakerRecord(sid, v[:dim].astype(np.float32),
                                              v[dim:dim + tpl].astype(np.float32), 0.0)

    def drop(self, speaker_id: str) -> None:
        self.records.pop(speaker_id, None)
