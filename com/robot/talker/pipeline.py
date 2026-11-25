# -*- coding: utf-8 -*-
"""编排层：录入 → 声纹驱动提取 → 匹配 → 残差验证/临时声纹 → 盲源补充 → ASR → 报告。

对应 docs/multi_speaker_pipeline_v2.md 的 L0/L2/L3：
  · 计数只输出区间 [n_low, n_high]（跨段取最大并发），绝不作为是否分离的开关（INV-02）
  · 残差不是一段「剩下那个人」的干净语音：掩码按成分归一，各路之和在有能量处就等于混合，
    所以「未解释能源」只能在谱域量；没录入的人会被最近的模板抢走，这是实测出来的失效模式
  · 开放集候选必须过反身验证（候选谱模板对混合的解释份额，上下限都要满足）才进临时库；验不了就不建
  · 临时声纹只在会话内存活，reclaim() 后全部失效；未验证身份可转写但不可指代
  · 每个数字都带计时：wall_ms / rtf / asr_rtf，超预算就在报告里亮红旗，不当成功

实时性口径：分离是**段级批处理**（上游 demo3 的整句优先，没有整句信息时才自己能量断句，
逐段跑），段长由 max_segment_ms 封顶，单段耗时因此有界可测。真正逐帧流式要靠 tse_model
（ONNX/RKNN 导出）接进 OnnxTargetExtractor，两种分离器走同一调用路径，切换不改上层。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

from .asr import FunAsrBackend, IAsrBackend, NullAsrBackend, OnnxAsrBackend, clip_by_activity
from .audio import Pcm, Stft, TARGET_SR, save_wav
from .matcher import Match, MatcherConfig, SpeakerMatcher, TemporaryRegistry
from .separate import ISeparator, NmfSeparator, OnnxTargetExtractor, PassthroughSeparator, \
    SeparatedSource
from .source import ISource
from .voiceprint import (CamPlusBackend, IVoiceprintBackend, OnnxVoiceprintBackend,
                         SpeakerRecord, SpectralTemplate, StatsVoiceprint, VoiceprintStore)

EPS = 1e-8


@dataclass
class TalkerConfig:
    # 声纹
    vp_backend: str = "auto"              # auto | stats | onnx | campplus
    vp_model: str | None = None           # onnx 路径 或 modelscope 模型名
    store_path: str | None = None         # 录入库落盘目录
    # 分离
    tse_model: str | None = None          # 有真 TSE 权重就优先用它
    tse_io: tuple = ("spec", "emb", "mask")
    max_speakers: int = 4                 # 盲分支成分上限，也是并发上限
    nmf_iters: int = 60
    nmf_bands: int = 32                 # 分离拟合用的 mel 带数（带域才有可用的残差量）
    mask_beta: float = 1.0
    active_threshold: float = 0.35
    degrade_no_separation: bool = False   # M2 闸门未放行：只做匹配 + ASR
    always_blind: bool = True             # 题面要求两条腿都跑；关掉可省时间，见 unexplained_min
    unexplained_min: float = 0.28         # always_blind=False 时：带域残差超此值才启动开放集
    # 匹配
    matcher: MatcherConfig = field(default_factory=MatcherConfig)
    # ASR
    asr_backend: str = "null"             # null | onnx | funasr
    asr_model: str | None = None
    asr_tokens: str | None = None
    asr_rtf_budget: float = 0.6
    # 实时性
    max_segment_ms: float = 8000.0
    min_segment_ms: float = 600.0
    rtf_budget: float = 1.0
    dump_dir: str | None = None           # 非空则每轨落盘，供人耳复核


@dataclass
class Track:
    speaker_id: str | None
    decision: str                  # known | unknown | empty | low_quality
    score: float
    activity_ms: float
    method: str
    verified: bool
    segment: int = 0
    text: str = ""
    asr_rtf: float = 0.0
    audio_ms: float = 0.0
    evidence: dict = field(default_factory=dict)

    @property
    def known(self) -> bool:
        return self.decision == "known" and self.speaker_id is not None

    @property
    def speakable(self) -> bool:
        """可送 ASR 的轨：有语音就转写。verified 只决定能不能**指代**（INV-07）。"""
        return self.decision in ("known", "unknown")


@dataclass
class TalkerReport:
    source: str
    duration_ms: float             # 实际送进分离的音频时长（整句拼接后），不是原始 blob
    n_low: int                     # 结构性下界（盲分支活跃成分数）
    n_high: int                    # 并发上界（有声轨数）
    candidates: list[str]
    tracks: list[Track]
    segments: int
    wall_ms: float
    timings: dict
    session: dict = field(default_factory=dict)
    flags: dict = field(default_factory=dict)
    unexplained: float = 0.0             # 已知声纹解释不了的能源占比（跨段取最大）

    @property
    def rtf(self) -> float:
        return self.wall_ms / max(self.duration_ms, EPS)

    @property
    def people(self) -> tuple[int, int]:
        return self.n_low, self.n_high

    def explain(self) -> str:
        """给人看的结论：先说数，再说每路，最后说红旗。"""
        lines = [f"来源 {self.source}｜{self.duration_ms / 1000:.1f}s｜{self.segments} 段"
                 f"｜人数区间 [{self.n_low}, {self.n_high}]｜未解释能源 {self.unexplained:.2f}"
                 f"｜整体 RTF {self.rtf:.3f}",
                 f"候选身份：{', '.join(self.candidates) or '（空库：全部走未知人流程）'}"]
        for t in self.tracks:
            tag = "已知" if t.known else ("临时" if t.speaker_id else "未验证")
            lines.append(f"  段{t.segment} [{tag}] {t.speaker_id or '?'} cos={t.score:.2f} "
                         f"活动{t.activity_ms:.0f}ms 法={t.method} "
                         f"ASR={t.text[:32] or '—'}" + (f" rtf={t.asr_rtf:.2f}" if t.asr_rtf else ""))
        for k, v in self.flags.items():
            lines.append(f"  ! {k}: {v}")
        s = self.session
        if s.get("created"):
            lines.append(f"  临时声纹：建 {s['created']}（验证过 {s['verified']}），"
                         f"拒绝 {len(s.get('rejected', []))} —— 会话结束即删除")
        return "\n".join(lines)


class TalkerPipeline:
    """一条会话一个实例：enroll 在会话前，run 处理一段已知重叠的音频，reclaim 收尾。"""

    def __init__(self, cfg: TalkerConfig):
        self.cfg = cfg
        self.stft = Stft()
        self.backend: IVoiceprintBackend = self._make_backend()
        self.store = VoiceprintStore(self.backend, self.stft, cfg.store_path)
        self.store.load()
        self.registry = TemporaryRegistry(cfg.matcher)
        self.matcher = SpeakerMatcher(self.store, cfg.matcher, self.registry)
        self.extractor = self._make_extractor()
        self.blind = NmfSeparator(self.stft, "blind", cfg.nmf_iters, cfg.max_speakers,
                                  cfg.mask_beta, cfg.active_threshold, cfg.nmf_bands)
        self.asr: IAsrBackend = self._make_asr()
        self.timings: dict[str, float] = {}

    # ---- 装配 -----------------------------------------------------------
    def _make_backend(self) -> IVoiceprintBackend:
        cfg, m = self.cfg, self.cfg.vp_model
        kind = cfg.vp_backend
        if kind == "auto":
            kind = "onnx" if (m and str(m).endswith(".onnx")) else \
                "campplus" if (m and "/" in str(m)) else "stats"
        if kind == "stats":
            return StatsVoiceprint()
        if kind == "onnx":
            if not m:
                raise ValueError("vp_backend=onnx 需要 vp_model=<.onnx 路径>")
            return OnnxVoiceprintBackend(m)
        if kind == "campplus":
            return CamPlusBackend(m or "iic/speech_campplus_sv_zh-cn_16k-common")
        raise ValueError(f"未知声纹后端：{kind}")

    def _make_extractor(self) -> ISeparator:
        cfg = self.cfg
        if cfg.degrade_no_separation:
            return PassthroughSeparator(self.stft, cfg.active_threshold)
        if cfg.tse_model:
            return OnnxTargetExtractor(self.stft, cfg.tse_model, *cfg.tse_io,
                                       active_threshold=cfg.active_threshold)
        return NmfSeparator(self.stft, "exemplar", cfg.nmf_iters, cfg.max_speakers,
                            cfg.mask_beta, cfg.active_threshold, cfg.nmf_bands)

    def _make_asr(self) -> IAsrBackend:
        cfg = self.cfg
        if cfg.asr_backend == "onnx":
            if not (cfg.asr_model and cfg.asr_tokens):
                raise ValueError("asr_backend=onnx 需要 asr_model + asr_tokens")
            return OnnxAsrBackend(cfg.asr_model, cfg.asr_tokens)
        if cfg.asr_backend == "funasr":       # 默认与 models/asr 同款 SenseVoice
            return FunAsrBackend(cfg.asr_model or "iic/SenseVoiceSmall")
        return NullAsrBackend()

    # ---- 录入 / 预热 -----------------------------------------------------
    def enroll(self, speaker_id: str, pcm: Pcm | ISource) -> SpeakerRecord:
        rec = self.store.enroll(speaker_id, pcm.read() if isinstance(pcm, ISource) else pcm)
        self.store.save()
        return rec

    def warmup(self) -> None:
        """会话开始前：首帧含内存分配与图编译，板上实测差一个数量级，必须预热。"""
        t0 = time.perf_counter()
        self.backend.warmup()
        self.timings["warmup_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    # ---- 主流程 ---------------------------------------------------------
    def run(self, src: ISource) -> TalkerReport:
        t0 = time.perf_counter()
        prev = self.reclaim()                     # 一次 run = 一个会话，旧临时身份先清干净
        self.timings = {}
        segs, skipped = self._segments(src)       # 上游整句优先，其次自己做能量断句
        if not segs:
            raise ValueError(f"{src.name}：没有可处理的语音段（不可用整句 {skipped} 条）")
        empty = not self._cues()                  # 会话开始时的库状态，后面建了临时声纹也不改判
        tracks, n_low, n_high, cand, unp = [], 0, 0, set(), 0.0
        for i, seg in enumerate(segs):
            tr, lo, u = self._run_segment(seg, i)
            tracks += tr
            n_low = max(n_low, lo)
            n_high = max(n_high, self._high(tr))
            cand |= {t.speaker_id for t in tr if t.speaker_id}
            unp = max(unp, u if u is not None else 0.0)
        n_high = max(n_high, n_low)               # 下界不可能超过上界，超了就是统计口径错
        audio_ms = sum(s.duration_ms for s in segs)   # 口径＝真正送进分离的音频，不是原始 blob
        wall = (time.perf_counter() - t0) * 1000.0
        return TalkerReport(src.name, audio_ms, n_low,
                            min(n_high, max(self.cfg.max_speakers, n_low)), sorted(cand), tracks,
                            len(segs), wall, dict(self.timings),
                            session={"created": len(self.registry.records),
                                     "verified": len(self.registry.verified_cues()),
                                     "rejected": list(self.registry.rejected),
                                     "ids": list(self.registry.records),
                                     "prev_reclaimed": prev.get("created", 0)},
                            flags=self._flags(tracks, wall / max(audio_ms, EPS), empty, skipped),
                            unexplained=unp)

    def _segments(self, src: ISource) -> tuple[list[Pcm], int]:
        """分段来源优先级：上游（demo3）的整句 > 本模块的能量断句。

        demo3 已经把 VAD 边界、逐帧 in_speech/zeroed、close_reason 落盘了，重切一遍只会
        把它的判据丢掉；但整句仍要按 max_segment_ms 封顶，否则段级批处理的耗时不可控。
        """
        all_of = list(src.utterances())
        utts = [u for u in all_of if u.usable]
        skipped = len(all_of) - len(utts) + getattr(src, "skipped_unusable", 0)
        if not utts:
            pcm = src.read().resample(TARGET_SR).mono()
            return split_segments(pcm, self.cfg.max_segment_ms, self.cfg.min_segment_ms), skipped
        step = max(int(self.cfg.max_segment_ms * TARGET_SR / 1000), 1)
        segs: list[Pcm] = []
        for u in utts:
            y = u.pcm.resample(TARGET_SR).mono().samples
            for i in range(0, y.shape[1], step):
                p = Pcm(y[:, i:i + step], TARGET_SR)
                if p.duration_ms >= self.cfg.min_segment_ms or y.shape[1] <= step:
                    segs.append(p)
        return segs, skipped

    def reclaim(self) -> dict:
        """会话结束：临时身份全部失效，返回可审计摘要。"""
        return self.registry.reclaim()

    # ---- 单段 -----------------------------------------------------------
    def _run_segment(self, seg: Pcm, idx: int) -> tuple[list[Track], int, float]:
        """声纹驱动提取 → 贴身份 → 解释不掉就补盲源 → 开放集候选先验证再入临时库。"""
        cfg, cues, t0 = self.cfg, self._cues(), time.perf_counter()
        srcs = self.extractor.separate(seg, cues) if cues else []
        unp = self.extractor.unexplained(seg, cues) if cues else 1.0
        tracks = [self._to_track(s, m, idx) for s, m in
                  zip(srcs, self.matcher.assign(srcs, self.backend.embed))]
        taken = {t.speaker_id for t in tracks if t.speaker_id}
        anon: list[Track] = []
        if cfg.always_blind or unp is None or unp >= cfg.unexplained_min:   # 测不了⇒保守起见也补盲源
            n0 = len(self.registry.records)
            tracks, anon = self._split_named(tracks)
            anon += self._open_set(seg, cues, taken, idx)
            if len(self.registry.records) > n0:      # 新建了临时声纹 ⇒ 用完整 cue 集重分一次
                cues2 = self._cues()
                again = self.extractor.separate(seg, cues2)
                tracks, _ = self._split_named(
                    [self._to_track(s, m, idx) for s, m in
                     zip(again, self.matcher.assign(again, self.backend.embed))])
                anon = [t for t in anon if not t.speaker_id]   # 有名盲轨已被重分覆盖，不重复上报
        self._t(f"segment_ms{idx}", t0)
        return tracks + anon, self._floor(tracks + anon), unp

    @staticmethod
    def _split_named(tracks: list[Track]) -> tuple[list[Track], list[Track]]:
        """有名轨（重分时会被覆盖）与匿名轨（谁的也不像，原样留着）。"""
        return ([t for t in tracks if t.speaker_id], [t for t in tracks if not t.speaker_id])

    def _open_set(self, seg: Pcm, cues, taken: set, idx: int) -> list[Track]:
        """盲源成分 + 声纹：认得出的照旧上报，认不出的走反身验证决定能不能建临时声纹。"""
        srcs = self.blind.separate(seg, [])
        out = []
        for s, m in zip(srcs, self.matcher.assign(srcs, self.backend.embed)):
            if not m.speaker_id and m.decision not in ("empty", "low_quality"):
                m = self.matcher.consider_unknown(s, seg, cues, self.extractor,
                                                  self.backend.embed, self._template_of)
            if m.speaker_id in taken:               # 同一人已有轨，盲成分只当证据不再计一次
                continue
            out.append(self._to_track(s, m, idx))
            if m.speaker_id:
                taken.add(m.speaker_id)
        return out

    @staticmethod
    def _floor(tracks: list[Track]) -> int:
        """下界＝已被身份确认的人数（未知轨只抬高上界，不抬高下界）。"""
        return len({t.speaker_id for t in tracks if t.known})

    def _high(self, tracks: list[Track]) -> int:
        """上界＝确认身份的人数 + 活动够长的无名片段数（盲分支切多了一路只抬上界，不谎报确定人数）。"""
        ids = {t.speaker_id for t in tracks if t.known}
        anon = sum(1 for t in tracks if not t.speaker_id
                   and t.activity_ms >= self.cfg.matcher.min_activity_ms)
        return len(ids) + anon

    def _to_track(self, s: SeparatedSource, m: Match, idx: int) -> Track:
        t = Track(m.speaker_id, m.decision, m.score, m.activity_ms, s.method, m.verified, idx,
                  evidence=m.evidence)
        if self.cfg.dump_dir and m.decision not in ("empty", "low_quality"):
            self._dump(s, t)
        if not t.speakable:
            return t
        pcm = clip_by_activity(self._pcm(s), s.activity, hop_ms=self._hop_ms())
        t.audio_ms = pcm.duration_ms
        r = self.asr.transcribe(pcm)
        t.text, t.asr_rtf = r.text, r.rtf
        self.timings[f"asr_ms{idx}"] = round(self.timings.get(f"asr_ms{idx}", 0.0) + r.wall_ms, 1)
        return t

    # ---- 小工具 ---------------------------------------------------------
    def _cues(self) -> list[SpeakerRecord]:
        return [r for r in self.store.records.values() if not r.provisional] + \
            self.registry.verified_cues()

    def _pcm(self, s: SeparatedSource) -> Pcm:
        return Pcm(s.samples[None], TARGET_SR)

    def _dump(self, s: SeparatedSource, t: Track) -> None:
        """segN_身份_验证态.wav：板上线上出问题时唯一能直接听的东西。"""
        os.makedirs(self.cfg.dump_dir, exist_ok=True)
        sid = str(t.speaker_id or "anon").replace(os.sep, "_")
        save_wav(os.path.join(self.cfg.dump_dir,
                              f"seg{t.segment}_{sid}_{'v' if t.verified else 'u'}.wav"),
                 self._pcm(s))

    def _template_of(self, s: SeparatedSource) -> np.ndarray:
        """候选谱模板只取该轨真正说话的那些帧。

        整段平均会把静音帧算进去 ⇒ 模板被拉平成混合的平均谱，而这种列在 exemplar 分离里
        会吃掉全部能源（实测已验证），既骗过验证又毁掉已录入的人。
        """
        pcm = clip_by_activity(self._pcm(s), s.activity, hop_ms=self._hop_ms())
        return SpectralTemplate.from_pcm(pcm, self.stft).values

    def _hop_ms(self) -> float:
        return 1000.0 * self.stft.hop / TARGET_SR

    def _act(self, s: SeparatedSource) -> float:
        return float(s.activity.sum()) * self._hop_ms()

    def _t(self, key: str, t0: float) -> None:
        self.timings[key] = round((time.perf_counter() - t0) * 1000.0, 1)

    def _flags(self, tracks: list[Track], rtf: float, store_empty: bool,
               skipped: int = 0) -> dict:
        cfg = self.cfg
        slow = [t.speaker_id or f"段{t.segment}" for t in tracks if t.asr_rtf > cfg.asr_rtf_budget]
        f = {"rtf_over_budget": f"{rtf:.2f} > {cfg.rtf_budget}" if rtf > cfg.rtf_budget else None,
             "asr_rtf_over_budget": ",".join(slow) or None,
             "identity_backend_untrusted": None if self.backend.trustworthy else
             f"{self.backend.model_id} 只够跑通链路，身份结论不可对外",
             "asr_not_transcribing": None if self.asr.trustworthy else "ASR 后端未真正转写",
             "empty_voiceprint_store": "库为空：本次全部走未知人流程" if store_empty else None,
             "open_set_unverified": ";".join(self.registry.rejected) or None,
             "upstream_utterance_skipped": f"{skipped} 条整句被上游标为不可用，未处理"
             if skipped else None}
        return {k: v for k, v in f.items() if v}


# ---- 能量断句 -----------------------------------------------------------
def split_segments(pcm: Pcm, max_ms: float = 8000.0, min_ms: float = 600.0,
                   rel: float = 0.25, pad_ms: float = 200.0, hop_ms: float = 10.0) -> list[Pcm]:
    """按短时能量取语音区间，短段丢弃、长段均分切；全静音时返回整段（宁可多算不可漏算）。"""
    y = pcm.samples[0]
    hop = max(int(hop_ms * pcm.sample_rate / 1000), 1)
    n = len(y) // hop
    if n < 4:
        return [pcm]
    e = np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(1) + EPS)
    runs = _runs(e > rel * float(np.percentile(e, 95)), int(min_ms / hop_ms))
    out: list[Pcm] = []
    for a, b in runs:
        a = max(int((a * hop_ms - pad_ms) * pcm.sample_rate / 1000), 0)
        b = min(int((b * hop_ms + pad_ms) * pcm.sample_rate / 1000), len(y))
        for x, z in _chop(a, b, int(max_ms * pcm.sample_rate / 1000)):
            out.append(pcm.trim_ms(x * 1000.0 / pcm.sample_rate, z * 1000.0 / pcm.sample_rate))
    return out or [pcm]


def _runs(mask: np.ndarray, min_len: int, gap_frames: int = 150) -> list[tuple[int, int]]:
    """1 的连续区间：间隔 ≤ gap_frames 的合并，长度不足 min_len 的丢弃。"""
    edge = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    merged: list[list[int]] = []
    for a, b in zip(edge[::2], edge[1::2]):
        if merged and a - merged[-1][1] <= gap_frames:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= max(min_len, 5)]


def _chop(a: int, b: int, max_samples: int) -> list[tuple[int, int]]:
    """超长段均分切块（切点不保证落在静音，段间身份由后续匹配兜住）。"""
    k = max(1, int(np.ceil((b - a) / max(max_samples, 1))))
    pts = [a + round(i * (b - a) / k) for i in range(k + 1)]
    return [(pts[i], pts[i + 1]) for i in range(k)]
