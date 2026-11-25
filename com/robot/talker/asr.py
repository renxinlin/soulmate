# -*- coding: utf-8 -*-
"""ASR 层：可插拔转写后端 + 送帧裁剪 + 时延核算。

实时性的口径在这里量化：每个 AsrResult 自带 audio_ms / wall_ms / rtf，
rtf < 1 是硬条件，报告中直接对 cfg.asr_rtf_budget 判定，不做口头承诺。

  NullAsrBackend  链路骨架：不转写，只回占位。trustworthy=False
  OnnxAsrBackend  整段 encoder + CTC greedy 解码（k2/icefall 导出的 tokens.txt 口径）
  FunAsrBackend   板上真实路径（funasr/AutoModel），本沙箱未安装 ⇒ 未经运行验证

带状态的流式 zipformer 导出（cache/state 输入输出）不在本文件范围，接进来时
应实现 IAsrBackend 并把 chunk 缓冲放在自己内部，对上层保持同一接口。
"""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from .audio import Pcm, TARGET_SR
from .voiceprint import log_mel

EPS = 1e-8
FBANK_N_FFT, FBANK_HOP = 400, 160      # 10 ms 帧移：ASR 前端口径，与声纹侧 512/160 分开


@dataclass
class AsrResult:
    text: str
    backend: str
    audio_ms: float
    wall_ms: float
    meta: dict = field(default_factory=dict)

    @property
    def rtf(self) -> float:
        return self.wall_ms / max(self.audio_ms, EPS)

    @property
    def ok(self) -> bool:
        return bool(self.text.strip())


class IAsrBackend(ABC):
    name: str = "abstract"

    @property
    def trustworthy(self) -> bool:
        return True

    @abstractmethod
    def transcribe(self, pcm: Pcm) -> AsrResult:
        """单声道 16 kHz，返回带时延核算的文本。"""

    def warmup(self) -> None:
        """板上首次推理含权重加载/内存分配，必须在会话开始前预热。"""


class NullAsrBackend(IAsrBackend):
    """不转写，只报告「这段有多少可解码语音」。用于骨架验证与许可未放行态。"""

    name = "null"

    @property
    def trustworthy(self) -> bool:
        return False

    def transcribe(self, pcm: Pcm) -> AsrResult:
        return AsrResult("", self.name, pcm.duration_ms, 0.0, {"skipped": True})


class OnnxAsrBackend(IAsrBackend):
    """ONNX 声学模型 + CTC greedy。约定：输入 (1, T, n_feat) log-mel，输出 (1, T', V) logits。

    RKNN 侧同样要求定长帧：模型路径给的是静态 shape 导出，长音频按 chunk_ms 切段分别解码。
    """

    def __init__(self, model_path: str, tokens_path: str, n_mels: int = 80,
                 chunk_ms: float = 8000.0, blank_index: int = 0):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name
        self.tokens = [ln.split()[0] for ln in open(tokens_path, encoding="utf-8").read().splitlines()
                       if ln.strip()]
        self.n_mels, self.chunk_ms, self.blank = n_mels, chunk_ms, blank_index
        self.name = f"onnx-asr:{model_path.rsplit('/', 1)[-1]}"

    def transcribe(self, pcm: Pcm) -> AsrResult:
        y = pcm.resample(TARGET_SR).mono().samples[0]
        t0, parts, step = time.perf_counter(), [], int(self.chunk_ms * TARGET_SR / 1000)
        for i in range(0, max(len(y), 1), step):
            seg = y[i:i + step]
            if len(seg) < FBANK_N_FFT:      # 不足一帧，无法解码
                continue
            feats = log_mel(seg, self.n_mels, FBANK_N_FFT, FBANK_HOP)
            logits = np.asarray(self.sess.run(
                [self.output_name], {self.input_name: feats[None].astype(np.float32)})[0])[0]
            parts.append(_ctc_greedy(logits, self.tokens, self.blank))
        return AsrResult("".join(parts).strip(), self.name, pcm.duration_ms,
                         (time.perf_counter() - t0) * 1000.0, {"chunk_ms": self.chunk_ms})


class FunAsrBackend(IAsrBackend):
    """板上真实路径：与 ``com/robot/models/asr/asr.py`` 用同一套 funasr 调用写法。

    仓库里现成的识别是 ``iic/SenseVoiceSmall``：``generate(input=float32, language="auto",
    use_itn=True)``，返回文本夹带 ``<|zh|><|NEUTRAL|><|Speech|>`` 一类标记，要抹掉才算结果。
    输入给 float32 数组（不是 bytes），采样率 16 kHz —— 本模块所有轨都是这个口径。

    funasr 没有装进本沙箱 ⇒ 该适配器按仓库内已跑通的写法实现，**未经运行验证**。
    """

    TAG_RE = re.compile(r"<\|[^|>]*\|>")      # 同 models/asr/asr.py

    def __init__(self, model: str = "iic/SenseVoiceSmall", device: str = "cpu", **kw):
        from funasr import AutoModel

        kw.setdefault("disable_update", True)
        self._m = AutoModel(model=model, device=device, **kw)
        self._id = model
        self.name = f"funasr:{model.rsplit('/', 1)[-1]}"

    def transcribe(self, pcm: Pcm) -> AsrResult:
        y = pcm.resample(TARGET_SR).mono().samples[0].astype(np.float32)
        t0 = time.perf_counter()
        res = self._m.generate(input=y, language="auto", use_itn=True) or []
        text = "".join(self.TAG_RE.sub("", str(r.get("text", "")))
                       for r in res if isinstance(r, dict))
        return AsrResult(text.strip(), self.name, pcm.duration_ms,
                         (time.perf_counter() - t0) * 1000.0)


# ---- 送帧裁剪 -----------------------------------------------------------
def clip_by_activity(pcm: Pcm, activity: np.ndarray, pad_ms: float = 200.0,
                     min_ms: float = 300.0, hop_ms: float = 16.0) -> Pcm:
    """按逐帧活动线裁掉静音，只留语音段；全零则原样返回。"""
    idx = np.flatnonzero(activity)
    if not len(idx):
        return pcm
    sr = pcm.sample_rate
    a = max(int((idx[0] * hop_ms - pad_ms) * sr / 1000), 0)
    b = min(int(((idx[-1] + 1) * hop_ms + pad_ms) * sr / 1000), pcm.samples.shape[1])
    out = pcm.samples[:, a:b]
    if 1000.0 * out.shape[1] / sr < min_ms:
        return pcm
    return Pcm(out, sr)


# ---- 内部 ---------------------------------------------------------------
def _ctc_greedy(logits: np.ndarray, tokens: list[str], blank: int) -> str:
    p = logits.argmax(axis=-1)
    out, prev = [], -1
    for i in p:
        if i != prev and i != blank:
            out.append(tokens[i] if i < len(tokens) else "")
        prev = int(i)
    return "".join(out)
