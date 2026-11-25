# -*- coding: utf-8 -*-
"""匹配层：把分离输出贴到声纹上，并决定「未知人能不能建临时声纹」。

两条硬规则来自设计文档：
  1) 残差不等于剩下那个人。判断依据不是「它稳不稳」（混合语音同样稳），而是**反身验证**：
     把候选谱模板和已知 cue 一起丢回混合里分，看它能不能占到一块**真实但有限**的能源。
  2) 未验证通过的身份不得参与后续匹配与指代，只能提示「这里可能还有个人」。

⚠ 实测边界：无权重后端（exemplar NMF）下这条判据只有方向性意义——随便一个「语音状」的谱
   列都能改善带域拟合（局外人的模板同样让误差降 0.00~0.05），所以**不能**拿「拟合变好」
   当验证，只能用份额区间。真判据要等 tse_model / 真声纹模型接进来后由模型自己给。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .audio import Pcm
from .separate import ISeparator, SeparatedSource
from .voiceprint import SpeakerRecord, VoiceprintStore

EPS = 1e-8
_BIG = 1e3          # 分配代价里的「不许配」惩罚，远大于任何 cos 相似度


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + EPS))


@dataclass
class Match:
    source_index: int
    speaker_id: str | None
    score: float
    decision: str                    # "known" | "unknown" | "empty" | "low_quality"
    activity_ms: float
    verified: bool = True
    evidence: dict = field(default_factory=dict)


@dataclass
class MatcherConfig:
    match_threshold: float = 0.45
    ambiguous_margin: float = 0.05
    min_activity_ms: float = 800.0
    min_source_energy_ratio: float = 0.05
    verify_gain_ratio: float = 0.20      # 反身验证下限：候选模板联合分离时至少拿到这点能量份额
    verify_max_share: float = 0.60       # 上限：吃掉几乎全部能源的不是「另一个人」，是混合的平均谱
    # ↑ 合成夹具实测：真·缺失说话人的份额落在 0.18~0.53，局外人的模板偶尔冲到 0.79 ⇒ 上下限都要留
    temp_max_per_session: int = 8
    temp_ttl_s: float = 900.0
    temp_dedup_cos: float = 0.85


class TemporaryRegistry:
    """会话级临时声纹：只在内存，reclaim 后检索/指代全部失效。"""

    def __init__(self, cfg: MatcherConfig):
        self.cfg, self.records, self._seq = cfg, {}, 0
        self.rejected: list[str] = []

    def find_similar(self, emb: np.ndarray) -> str | None:
        for sid, r in self.records.items():
            if cos(emb, r.embedding) >= self.cfg.temp_dedup_cos:
                return sid
        return None

    def create(self, emb: np.ndarray, template: np.ndarray, pcm: Pcm, verified: bool,
               evidence: dict) -> SpeakerRecord:
        if len(self.records) >= self.cfg.temp_max_per_session:
            raise RuntimeError("临时声纹数量超上限")
        self._seq += 1
        sid = f"tmp_{int(time.time())}_{self._seq}"
        rec = SpeakerRecord(sid, emb, template, pcm.duration_ms, True, verified, evidence)
        self.records[sid] = rec
        return rec

    def verified_cues(self) -> list[SpeakerRecord]:
        return [r for r in self.records.values() if r.verified]

    def reclaim(self) -> dict:
        """会话结束：返回一份可审计的处置摘要，随后内存清空。"""
        summary = {"created": len(self.records), "verified": len(self.verified_cues()),
                   "rejected": list(self.rejected),
                   "ids": [r.speaker_id for r in self.records.values()]}
        self.records.clear()
        return summary


class SpeakerMatcher:
    """一对一最优分配：按 cos 求最大权和占坑，避免两路贴到同一个人。"""

    def __init__(self, store: VoiceprintStore, cfg: MatcherConfig,
                 registry: TemporaryRegistry | None = None):
        self.store, self.cfg = store, cfg
        self.registry = registry or TemporaryRegistry(cfg)

    # ---- 主入口 ---------------------------------------------------------
    def assign(self, sources: Sequence[SeparatedSource], embed) -> list[Match]:
        """逐路出向量 → 与 cue 集合（已知 + 已验证临时）打分 → 一对一最优分配。

        用最优分配而不是贪心：贪心会因先到的高分把后面本来更好的配对挤掉（实测：
        2×2 时贪心只贴对 1 个，最优解贴对 2 个）。歧义否决保留，但只在**还有没人认领的
        cue 同样接近**时才生效——那时贴错的风险才是真的。
        """
        cfg, emb = self.cfg, [embed(Pcm(s.samples[None], 16000)) for s in sources]
        matrix, ids = self._cue_matrix()
        if not len(sources) or not len(ids):
            return [self._classify(s, i) for i, s in enumerate(sources)]
        scores = np.stack(emb) @ matrix.T
        ri, ci = linear_sum_assignment(np.where(scores >= cfg.match_threshold,
                                                _BIG - scores, _BIG))
        claimed, best = set(ci), {}
        spare = [j for j in range(len(ids)) if j not in claimed]
        for i, j in zip(ri, ci):
            sc = float(scores[i, j])
            if sc < cfg.match_threshold:
                continue
            rival = max((float(scores[i, k]) for k in spare), default=-1.0)
            if rival >= 0 and sc - rival < cfg.ambiguous_margin:
                continue            # 还有个没人认领的人选同样接近 ⇒ 宁可不贴，也不造错身份
            best[i] = Match(i, ids[j], sc, "known", self._activity_ms(sources[i]),
                            verified=ids[j] not in self._temp_ids())
        return [best.get(i) or self._classify(sources[i], i) for i in range(len(sources))]

    # ---- 未知人：先验证，验证过才入库 ----------------------------------
    def consider_unknown(self, source: SeparatedSource, mix: Pcm,
                         cues: Sequence[SpeakerRecord], separator: ISeparator,
                         embed, template_of) -> Match:
        """开放集成分 → 反身验证 → 通过才建 verified 临时声纹。"""
        act = self._activity_ms(source)
        if act < self.cfg.min_activity_ms:
            return Match(-1, None, 0.0, "low_quality", act, verified=False)
        emb = embed(Pcm(source.samples[None], 16000))
        dup = self.registry.find_similar(emb)
        if dup:
            return Match(-1, dup, cos(emb, self.registry.records[dup].embedding), "known", act)
        cand = SpeakerRecord("__candidate__", emb, template_of(source), act, True, False)
        ok, evidence = self._verify(mix, cand, cues, separator)
        if not ok:
            self.registry.rejected.append("unverified:" + str(evidence.get("why")))
            return Match(-1, None, evidence.get("share") or 0.0, "unknown", act,
                         verified=False, evidence=evidence)
        created = self.registry.create(emb, cand.template, Pcm(source.samples[None], 16000),
                                       verified=True, evidence=evidence)
        return Match(-1, created.speaker_id, evidence["share"], "known", act,
                     verified=True, evidence=evidence)

    def _verify(self, mix: Pcm, cand: SpeakerRecord, cues: Sequence[SpeakerRecord],
                separator: ISeparator) -> tuple[bool, dict]:
        """反身验证：候选谱模板必须对**混合**解释掉一块**有限**的能源。

        判据取份额而非「残差不再像它」：维纳掩码在成分维上归一，有能量的地方各路之和恒等于
        混合，拿「减去已分出的轨」当验证会得出恒真的假安全。
        份额还要有上限：候选模板若吃掉几乎全部能源，说明它是混合的平均谱而不是某个人的音色，
        让它进库会在后续分离里把真正已录入的人抢没（实测：抢走后 SI-SDR 反低于混合基线）。
        """
        allc = list(cues) + [cand]
        share = separator.share_of(mix, allc, len(allc) - 1)
        if share is None:                       # 后端给不出这个量 ⇒ 不建临时身份
            return False, {"share": None, "why": "backend_cannot_verify"}
        lo, hi = self.cfg.verify_gain_ratio, self.cfg.verify_max_share
        why = None if lo <= share <= hi else (f"share<{lo}" if share < lo else f"share>{hi}")
        return why is None, {"share": round(share, 3), "why": why}

    # ---- 内部 -----------------------------------------------------------
    def _cue_matrix(self) -> tuple[np.ndarray, list[str]]:
        known, ids = self.store.matrix(include_provisional=False)
        temps = [r.embedding for r in self.registry.verified_cues()]
        if temps:
            known = np.concatenate([known, np.stack(temps)], axis=0) if len(ids) \
                else np.stack(temps)
            ids = ids + [r.speaker_id for r in self.registry.verified_cues()]
        return known, ids

    def _temp_ids(self) -> set[str]:
        return set(self.registry.records)

    def _classify(self, s: SeparatedSource, i: int) -> Match:
        act = self._activity_ms(s)
        if s.is_residual or act <= 0:
            return Match(i, None, 0.0, "empty", act)
        if s.mask_mean < self.cfg.min_source_energy_ratio or act < self.cfg.min_activity_ms:
            return Match(i, None, s.mask_mean, "low_quality", act)
        return Match(i, None, s.mask_mean, "unknown", act)

    @staticmethod
    def _activity_ms(s: SeparatedSource, hop_ms: float = 16.0) -> float:
        return float(s.activity.sum()) * hop_ms
