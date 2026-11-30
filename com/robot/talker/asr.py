# -*- coding: utf-8 -*-
"""ASR 层：可插拔转写后端 + 时延核算。

  SenseVoiceBackend  板上真实路径（``iic/SenseVoiceSmall``，与 com/robot/models/asr 同写法）
  NullAsrBackend     骨架：不转写，只报时长，``trustworthy=False``

本沙箱没有 funasr ⇒ ``SenseVoiceBackend`` 未运行验证。
"""
from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from .audio import EPS, TARGET_SR, Pcm

TAG_RE = re.compile(r"<\|[^|>]*\|>")          # 抹掉 <|zh|><|NEUTRAL|><|Speech|> 一类标记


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


class IAsrBackend(ABC):
    name = "abstract"

    @property
    def trustworthy(self) -> bool:
        return True

    @abstractmethod
    def transcribe(self, pcm: Pcm) -> AsrResult:
        """16 kHz 单声道，返回带计时的文本。"""

    def warmup(self) -> None:
        """首帧含权重加载，会话前必须预热。"""


class NullAsrBackend(IAsrBackend):
    name = "null"

    @property
    def trustworthy(self) -> bool:
        return False

    def transcribe(self, pcm: Pcm) -> AsrResult:
        return AsrResult("", self.name, pcm.duration_ms, 0.0, {"skipped": True})


class SenseVoiceBackend(IAsrBackend):
    """``iic/SenseVoiceSmall``：float32 输入、``language="auto"``、``use_itn=True``。

    funasr 未装进本沙箱 ⇒ 按仓库内已跑通的写法实现，**未经运行验证**。
    """

    def __init__(self, model: str = "iic/SenseVoiceSmall", device: str = "cpu", **kw):
        from funasr import AutoModel

        kw.setdefault("disable_update", True)
        self._m = AutoModel(model=model, device=device, **kw)
        self._id = model
        self.name = "sensevoice"

    def transcribe(self, pcm: Pcm) -> AsrResult:
        y = pcm.resample(TARGET_SR).mono().samples[0].astype(np.float32)
        t0 = time.perf_counter()
        res = self._m.generate(input=y, language="auto", use_itn=True) or []
        text = "".join(TAG_RE.sub("", str(r.get("text", "")))
                       for r in res if isinstance(r, dict))
        return AsrResult(text.strip(), self.name, pcm.duration_ms,
                         (time.perf_counter() - t0) * 1000.0, {"model": self._id})

    def warmup(self) -> None:
        self.transcribe(Pcm(np.zeros(TARGET_SR // 2, np.float32)))
