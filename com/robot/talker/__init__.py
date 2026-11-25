# -*- coding: utf-8 -*-
"""已知声纹驱动的多人重叠语音分离 + 开放集识别 + ASR（软件层）。

设计文档：``docs/multi_speaker_pipeline_v2.md``（实测修正见 §13）

对外主要接口::

    from com.robot.talker import TalkerConfig, TalkerPipeline, Demo3Source

    cfg = TalkerConfig(vp_backend="campplus", vp_model="iic/speech_campplus_sv_zh-cn_16k-common",
                       asr_backend="funasr", store_path="/data/voices", dump_dir="/tmp/talker")
    pipe = TalkerPipeline(cfg)
    for sid, wav in enrolled:                       # ① 录入：每人一段干净语音
        pipe.enroll(sid, WavFileSource(wav))
    pipe.warmup()                                   # ② 预热：首帧含建图，板上差一个数量级
    rep = pipe.run(Demo3Source("/data/utt-out"))    # ③ 一段已知多人交叉重叠的音频
    print(rep.explain())                            # 人数区间 + 每路身份 + 红旗 + RTF
    print(rep.tracks[0].text)                       # 分轨转写（可转写 ≠ 可指代，见 INV-07）
    pipe.reclaim()                                  # ④ 会话收尾：临时声纹全部删除

分层：``source`` 输入 → ``voiceprint`` 录入 → ``separate`` 提取/盲源 → ``matcher`` 贴身份
→ ``pipeline`` 编排 → ``asr`` 转写。每层只依赖接口（``ISource`` / ``ISeparator`` /
``IVoiceprintBackend`` / ``IAsrBackend``），换真模型不动上层。
"""
from __future__ import annotations

from .asr import (
    AsrResult,
    FunAsrBackend,
    IAsrBackend,
    NullAsrBackend,
    OnnxAsrBackend,
    clip_by_activity,
)
from .audio import Pcm, Stft, TARGET_SR, load_wav, mel_bank, save_wav, si_sdr
from .matcher import Match, MatcherConfig, SpeakerMatcher, TemporaryRegistry
from .pipeline import TalkerConfig, TalkerPipeline, TalkerReport, Track, split_segments
from .separate import (
    ISeparator,
    NmfSeparator,
    OnnxTargetExtractor,
    PassthroughSeparator,
    SeparatedSource,
)
from .source import (
    Demo3Source,
    Demo3Utterance,
    ISource,
    PcmSource,
    WavDirSource,
    WavFileSource,
)
from .voiceprint import (
    CamPlusBackend,
    IVoiceprintBackend,
    OnnxVoiceprintBackend,
    SpeakerRecord,
    SpectralTemplate,
    StatsVoiceprint,
    VoiceprintStore,
)

__all__ = [
    "AsrResult",
    "CamPlusBackend",
    "Demo3Source",
    "Demo3Utterance",
    "FunAsrBackend",
    "IAsrBackend",
    "ISeparator",
    "ISource",
    "IVoiceprintBackend",
    "Match",
    "MatcherConfig",
    "NmfSeparator",
    "NullAsrBackend",
    "OnnxAsrBackend",
    "OnnxTargetExtractor",
    "OnnxVoiceprintBackend",
    "PassthroughSeparator",
    "Pcm",
    "PcmSource",
    "SeparatedSource",
    "SpeakerMatcher",
    "SpeakerRecord",
    "SpectralTemplate",
    "StatsVoiceprint",
    "Stft",
    "TARGET_SR",
    "TalkerConfig",
    "TalkerPipeline",
    "TalkerReport",
    "TemporaryRegistry",
    "Track",
    "VoiceprintStore",
    "WavDirSource",
    "WavFileSource",
    "clip_by_activity",
    "load_wav",
    "mel_bank",
    "save_wav",
    "si_sdr",
    "split_segments",
]
