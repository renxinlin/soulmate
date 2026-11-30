# -*- coding: utf-8 -*-
"""已知声纹驱动的多人重叠语音分离 + 残差告警 + ASR（软件层，简版）。

设计文档：``docs/multi_speaker_pipeline_v2.md``

对外主要接口::

    from com.robot.talker import TalkerConfig, TalkerPipeline, Demo3Source

    pipe = TalkerPipeline(TalkerConfig(store_path="/data/voices"))
    pipe.enroll("zhangsan", WavFileSource("/data/zs.wav"))
    pipe.warmup()
    rep = pipe.run(Demo3Source("/data/utt-out", trim=True))
    print(rep.explain())        # 人数区间 [已确认, 已确认+1]、每路身份、未解释残差、RTF
    print(rep.tracks[0].text)   # 分轨转写

流程：录入 CAM++ 声纹 + 谱模板 → 模板当固定字典分离 → 余弦匹配 → 未解释残差告警 → 逐轨
SenseVoice 转写。认不出的人只报警、不建临时身份；没装 funasr 时用 ``vp=stats, asr=null``
跑链路自检。
"""
from __future__ import annotations

from .asr import AsrResult, IAsrBackend, NullAsrBackend, SenseVoiceBackend
from .audio import TARGET_SR, Pcm, Stft, energy_spans, load_wav, save_wav
from .pipeline import TalkerConfig, TalkerPipeline, TalkerReport, TrackResult
from .separate import TemplateSeparator, Track
from .source import Demo3Source, ISource, PcmSource, Utterance, WavFileSource
from .voiceprint import (
    CAMPLUS,
    CamPlusBackend,
    IVoiceprintBackend,
    SpeakerRecord,
    SpectralTemplate,
    StatsVoiceprint,
    VoiceprintStore,
)

__all__ = [
    "AsrResult",
    "CAMPLUS",
    "CamPlusBackend",
    "Demo3Source",
    "IAsrBackend",
    "ISource",
    "IVoiceprintBackend",
    "NullAsrBackend",
    "Pcm",
    "PcmSource",
    "SenseVoiceBackend",
    "SpeakerRecord",
    "SpectralTemplate",
    "StatsVoiceprint",
    "Stft",
    "TARGET_SR",
    "TalkerConfig",
    "TalkerPipeline",
    "TalkerReport",
    "TemplateSeparator",
    "Track",
    "TrackResult",
    "Utterance",
    "VoiceprintStore",
    "WavFileSource",
    "energy_spans",
    "load_wav",
    "save_wav",
]
