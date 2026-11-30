# -*- coding: utf-8 -*-
"""编排层：录入 → 模板分离 → 余弦匹配 → 残差告警 → 逐轨 ASR。

四步，没有第五步：
  1. ``TemplateSeparator`` 用录入谱模板把混合拆成 K 路 + 一个未解释残差；
  2. 每路算声纹向量，与库里逐个余弦，取最大且过阈值，一人每段只认一次；
  3. 未解释残差超阈值 ⇒ 只报「还有未录入的人」，**不建临时身份、不猜是谁**；
  4. 每路（含认不出的）各自转写，没活动的轨不送。

人数只出区间：[已确认, 已确认 + 1]。别处没有第二套计数逻辑。
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

from .asr import IAsrBackend, NullAsrBackend, SenseVoiceBackend
from .audio import EPS, TARGET_SR, Pcm, Stft, energy_spans, save_wav
from .separate import TemplateSeparator, Track
from .source import ISource
from .voiceprint import (CAMPLUS, CamPlusBackend, IVoiceprintBackend, StatsVoiceprint,
                         VoiceprintStore)


@dataclass
class TalkerConfig:
    vp_backend: str = "campplus"          # campplus | stats（stats 只够跑通链路）
    vp_model: str | None = None           # 覆盖默认模型 id
    store_path: str | None = None         # 录入库落盘目录
    asr_backend: str = "sensevoice"       # sensevoice | null
    asr_model: str | None = None
    nmf_iters: int = 30                   # 只更新 H 的乘性迭代次数
    mask_power: float = 2.0               # Wiener 幂次
    match_threshold: float = 0.45         # CAM++ 余弦阈值（stats 兜底要 0.90）
    residual_min: float = 0.20            # 未解释（TV 距离）超此值 ⇒ 「还有别人」
    max_segment_ms: float = 8000.0        # 单段上限，控制批处理时延
    min_activity_ms: float = 200.0        # 短于此的轨不建身份、不送 ASR
    asr_rtf_budget: float = 0.6
    rtf_budget: float = 1.0
    dump_dir: str | None = None


@dataclass
class TrackResult:
    speaker_id: str | None
    score: float
    share: float
    activity_ms: float
    segment: int
    text: str = ""
    audio_ms: float = 0.0
    asr_ms: float = 0.0

    @property
    def known(self) -> bool:
        return self.speaker_id is not None

    @property
    def speakable(self) -> bool:
        """有语音就转写：认不出身份不影响出文本，只是不能指代。"""
        return self.activity_ms > 0


@dataclass
class TalkerReport:
    source: str
    duration_ms: float
    segments: int
    n_low: int
    n_high: int
    residual: float                  # 跨段取最大
    tracks: list[TrackResult]
    wall_ms: float
    timings: dict = field(default_factory=dict)
    flags: dict = field(default_factory=dict)

    @property
    def rtf(self) -> float:
        return self.wall_ms / max(self.duration_ms, EPS)

    @property
    def people(self) -> tuple[int, int]:
        return self.n_low, self.n_high

    def explain(self) -> str:
        lines = [f"来源 {self.source}｜{self.duration_ms / 1000:.1f}s｜{self.segments} 段"
                 f"｜人数区间 [{self.n_low}, {self.n_high}]｜未解释 {self.residual:.2f}"
                 f"｜整体 RTF {self.rtf:.3f}"]
        for t in self.tracks:
            who = t.speaker_id or "未验证"
            lines.append(f"  段{t.segment} [{who}] cos={t.score:.2f} 份额={t.share:.2f} "
                         f"活动{t.activity_ms:.0f}ms ASR={t.text[:32] or '—'}")
        lines += [f"  ! {k}: {v}" for k, v in self.flags.items()]
        return "\n".join(lines)


class TalkerPipeline:
    def __init__(self, cfg: TalkerConfig):
        self.cfg = cfg
        self.stft = Stft()
        self.backend: IVoiceprintBackend = self._make_backend()
        self.store = VoiceprintStore(self.backend, self.stft, cfg.store_path)
        self.store.load()
        self.separator = TemplateSeparator(self.stft, cfg.nmf_iters, cfg.mask_power)
        self.asr: IAsrBackend = self._make_asr()
        self.timings: dict[str, float] = {}

    # ---- 装配 -----------------------------------------------------------
    def _make_backend(self) -> IVoiceprintBackend:
        if self.cfg.vp_backend == "stats":
            return StatsVoiceprint()
        if self.cfg.vp_backend == "campplus":
            return CamPlusBackend(self.cfg.vp_model or CAMPLUS)
        raise ValueError("未知声纹后端：%r" % self.cfg.vp_backend)

    def _make_asr(self) -> IAsrBackend:
        if self.cfg.asr_backend == "null":
            return NullAsrBackend()
        if self.cfg.asr_backend == "sensevoice":
            return SenseVoiceBackend(self.cfg.asr_model or "iic/SenseVoiceSmall")
        raise ValueError("未知 ASR 后端：%r" % self.cfg.asr_backend)

    # ---- 录入 / 预热 -----------------------------------------------------
    def enroll(self, speaker_id: str, pcm: Pcm | ISource) -> None:
        self.store.enroll(speaker_id, pcm.read() if isinstance(pcm, ISource) else pcm)
        self.store.save()

    def warmup(self) -> None:
        t0 = time.perf_counter()
        self.backend.warmup()
        self.asr.warmup()
        self.timings["warmup_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    # ---- 主流程 ---------------------------------------------------------
    def run(self, src: ISource) -> TalkerReport:
        t0 = time.perf_counter()
        self.timings = {}
        segs, skipped = self._segments(src)
        if not segs:
            raise ValueError("%s：没有可处理的语音段（不可用整句 %d 条）" % (src.name, skipped))
        empty = not self.store.records
        cues = self.store.cues()
        tracks: list[TrackResult] = []
        n_low, residual = 0, 0.0
        for i, seg in enumerate(segs):
            got, res, t_ms = self._run_segment(seg, cues, i)
            tracks += got
            residual = max(residual, res)
            n_low = max(n_low, len({t.speaker_id for t in got if t.known}))
            self.timings[f"segment_ms{i}"] = round(t_ms, 1)
        n_high = n_low + (1 if residual >= self.cfg.residual_min else 0)
        audio_ms = sum(s.duration_ms for s in segs)
        wall = (time.perf_counter() - t0) * 1000.0
        return TalkerReport(src.name, audio_ms, len(segs), n_low, n_high, residual, tracks,
                            wall, dict(self.timings),
                            self._flags(tracks, wall / max(audio_ms, EPS), empty,
                                        skipped, residual))

    def _segments(self, src: ISource) -> tuple[list[Pcm], int]:
        """上游整句优先；没有清单信息才自己能量断句。整句仍按 max_segment_ms 封顶。"""
        utts = list(src.utterances())
        keep = [u for u in utts if u.usable]
        skipped = len(utts) - len(keep) + getattr(src, "skipped_unusable", 0)
        if not keep:
            pcm = src.read().resample(TARGET_SR).mono()
            y = pcm.samples[0]
            step = max(int(self.cfg.max_segment_ms * TARGET_SR / 1000), 1)
            segs = []
            for a, b in energy_spans(pcm):
                pa, pb = int(a * TARGET_SR / 1000), int(b * TARGET_SR / 1000)
                for s in range(pa, max(pb, pa + 1), step):
                    segs.append(Pcm(y[s:min(s + step, pb)], TARGET_SR))
            return segs or [pcm], skipped
        step = max(int(self.cfg.max_segment_ms * TARGET_SR / 1000), 1)
        segs = []
        for u in keep:
            y = u.pcm.samples[0]
            for s in range(0, y.shape[0], step):
                segs.append(Pcm(y[s:s + step], TARGET_SR))
        return segs, skipped

    def _run_segment(self, seg: Pcm, cues, idx: int) -> tuple[list[TrackResult], float, float]:
        t0 = time.perf_counter()
        parts, residual = self.separator.separate(seg, cues)
        if not parts:                     # 空库 / 太短：整段当一路未验证轨，不丢语音
            parts = [Track(None, seg.samples[0], 1.0, self._activity(seg))]
        scored = [(p, self._best(p, cues)) for p in parts]
        used: set[str] = set()
        out = []
        for p, (sid, score) in scored:
            if sid and sid in used:       # 一人每段只认一次，重复的轨降级为未验证
                sid, score = None, 0.0
            if sid:
                used.add(sid)
            out.append(self._finish(p, sid, score, idx))
        return out, residual, (time.perf_counter() - t0) * 1000.0

    def _best(self, track: Track, cues) -> tuple[str | None, float]:
        """余弦取最大且过阈值。没有 cue 或不过阈值 ⇒ (None, 最高分)。"""
        if not cues or track.activity_ms < self.cfg.min_activity_ms:
            return None, 0.0
        v = self.backend.embed(Pcm(track.samples[None], TARGET_SR))
        sims = [(float(np.dot(v, c.embedding)), c.speaker_id) for c in cues]
        score, sid = max(sims)
        return (sid, score) if score >= self.cfg.match_threshold else (None, score)

    def _finish(self, track: Track, sid: str | None, score: float, idx: int) -> TrackResult:
        t = TrackResult(sid, score, track.share, track.activity_ms, idx)
        if self.cfg.dump_dir:
            self._dump(track, t)
        if not t.speakable:
            return t
        pcm = self._speech_only(Pcm(track.samples[None], TARGET_SR))
        t.audio_ms = pcm.duration_ms
        r = self.asr.transcribe(pcm)
        t.text, t.asr_ms = r.text, r.wall_ms
        key = f"asr_ms{idx}"
        self.timings[key] = round(self.timings.get(key, 0.0) + r.wall_ms, 1)
        return t

    # ---- 小工具 ---------------------------------------------------------
    @staticmethod
    def _activity(pcm: Pcm) -> float:
        return sum(b - a for a, b in energy_spans(pcm))

    def _speech_only(self, pcm: Pcm) -> Pcm:
        spans = energy_spans(pcm)
        return pcm.trim_ms(spans[0][0], spans[-1][1]) if spans else pcm

    def _dump(self, track: Track, t: TrackResult) -> None:
        os.makedirs(self.cfg.dump_dir, exist_ok=True)
        sid = str(t.speaker_id or "anon").replace(os.sep, "_")
        save_wav(os.path.join(self.cfg.dump_dir,
                              f"seg{t.segment}_{sid}_{'k' if t.known else 'u'}.wav"),
                 Pcm(track.samples[None], TARGET_SR))

    def _flags(self, tracks, rtf: float, empty: bool, skipped: int,
               residual: float) -> dict:
        cfg = self.cfg
        slow = [t.speaker_id or f"段{t.segment}" for t in tracks
                if t.audio_ms and t.asr_ms / max(t.audio_ms, EPS) > cfg.asr_rtf_budget]
        f = {
            "rtf_over_budget": f"{rtf:.2f} > {cfg.rtf_budget}" if rtf > cfg.rtf_budget else None,
            "asr_rtf_over_budget": ",".join(slow) or None,
            "identity_backend_untrusted": None if self.backend.trustworthy else
            f"{self.backend.model_id} 只够跑通链路，身份结论不可对外",
            "asr_not_transcribing": None if self.asr.trustworthy else "ASR 后端未真正转写",
            "empty_voiceprint_store": "库为空：全部按未验证处理" if empty else None,
            "unexplained_present": "有未录入的人：只报警，不建临时身份"
            if residual >= cfg.residual_min else None,
            "upstream_utterance_skipped": f"{skipped} 条整句被上游标为不可用"
            if skipped else None,
        }
        return {k: v for k, v in f.items() if v}
