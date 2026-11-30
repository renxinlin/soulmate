# -*- coding: utf-8 -*-
"""输入层：把 ``com/robot/segment.demo3`` 的整句结果喂成统一的 Pcm。

确认过的落盘形态（``collector.UtteranceWriter``）::

    <utt-out>/<tag>/utt000042_1200-4350_SILENCE.wav        # 整句
    <utt-out>/<tag>/utt000042_1200-4350_SILENCE_trim.wav   # 裁到语音（+pad_ms）
    <utt-out>/<tag>/manifest.jsonl                         # 一句一行

可用性照抄 demo3 自己的判断（``suspect`` / ``usable_for["asr"]``），不另立标准；
丢掉的整句计数，不静默。没有清单时按文件名补元数据（``utt000042_1200-4350_SILENCE``）。
"""
from __future__ import annotations

import glob
import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from .audio import TARGET_SR, Pcm, load_wav


@dataclass
class Utterance:
    tag: str
    index: int
    pcm: Pcm
    start_ms: int = 0
    end_ms: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        """demo3 说能用才算能用：非 suspect 且 asr 可用（没写 usable_for 视为可用）。"""
        for_ = self.meta.get("usable_for") or {}
        return not self.meta.get("suspect") and (not for_ or for_.get("asr") == "ok")


class ISource(ABC):
    name = "source"

    @abstractmethod
    def read(self) -> Pcm:
        """整段音频；没有上游分段信息时编排层对它做能量断句。"""

    def utterances(self) -> list[Utterance]:
        """上游已切好的整句；空列表 = 让编排层自己断句。"""
        return []


@dataclass
class PcmSource(ISource):
    pcm: Pcm
    label: str = "memory"
    parts: list[Utterance] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.label

    def read(self) -> Pcm:
        return self.pcm

    def utterances(self) -> list[Utterance]:
        return list(self.parts)


class WavFileSource(ISource):
    def __init__(self, path: str):
        self.path = path
        self.name = os.path.basename(path)

    def read(self) -> Pcm:
        return load_wav(self.path)


class Demo3Source(ISource):
    MANIFEST = "manifest.jsonl"

    def __init__(self, path: str, tag: str = "", trim: bool = False,
                 skip_unusable: bool = True):
        self.path, self.tag, self.trim = path, tag, trim
        self.skip_unusable = skip_unusable
        self.bad_records = 0
        self.skipped_unusable = 0
        self.name = os.path.basename(path.rstrip("/")) or path
        self.records = self._records(path)

    def read(self) -> Pcm:
        parts = [u.pcm for u in self.utterances()]
        if not parts:
            raise ValueError("没有可处理的整句：%s（清单 %d 条）" % (self.path, len(self.records)))
        return Pcm(np.concatenate([p.samples for p in parts], axis=1), TARGET_SR)

    def utterances(self) -> list[Utterance]:
        out = []
        for rec in self.records:
            u = self._one(rec)
            if u is None:
                continue
            if self.skip_unusable and not u.usable:
                self.skipped_unusable += 1
                continue
            out.append(u)
        return out

    # ---- 解析 -----------------------------------------------------------
    def _records(self, path: str) -> list[dict]:
        if path.endswith(".jsonl"):
            return _jsonl(path)
        if os.path.isfile(path):
            return [{"files": {"full": path}, "sample_rate": TARGET_SR}]
        subs = sorted(d for d in glob.glob(os.path.join(path, "*")) if os.path.isdir(d))
        recs: list[dict] = []
        for sub in [path] + subs:
            mp = os.path.join(sub, self.MANIFEST)
            if not os.path.exists(mp):
                continue
            got = _jsonl(mp)
            if self.tag and got and (got[0].get("tag") or os.path.basename(sub)) != self.tag:
                continue
            recs += got
        if recs:
            return recs
        wavs = sorted(glob.glob(os.path.join(path, "*.wav")))
        if not wavs:
            raise FileNotFoundError("%s 既没有 %s 也没有 wav" % (path, self.MANIFEST))
        return [_from_name(w) for w in wavs]

    def _one(self, rec: dict) -> Utterance | None:
        files = rec.get("files") or {}
        wav = files.get("trim" if self.trim else "full") or files.get("full")
        wav = self._resolve(wav, str(rec.get("tag") or "")) if wav else None
        if wav is None:
            self.bad_records += 1
            return None
        pcm = load_wav(wav, int(rec.get("sample_rate") or TARGET_SR)).resample(TARGET_SR).mono()
        return Utterance(str(rec.get("tag") or ""), int(rec.get("utterance_id", -1)), pcm,
                         int(rec.get("start_ms") or 0), int(rec.get("end_ms") or 0), rec)

    def _resolve(self, wav: str, tag: str) -> str | None:
        """清单里的路径是 ``join(out_dir, tag, stem)``，out_dir 可能是当时的相对路径。"""
        if os.path.isabs(wav):
            return wav if os.path.exists(wav) else None
        base = os.path.basename(wav)
        tag = tag or os.path.basename(self.path.rstrip(os.sep))
        for c in (wav, os.path.join(self.path, base), os.path.join(self.path, tag, base),
                  os.path.join(os.path.dirname(self.path.rstrip(os.sep)), base)):
            if os.path.exists(c):
                return c
        return None


def _jsonl(path: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:               # 消费线程刚写半行：跳过，不整体失败
                continue
            if isinstance(rec, dict):
                out.append(rec)
    return out


def _from_name(wav: str) -> dict:
    """utt000042_1200-4350_SILENCE.wav → 清单记录。"""
    stem = os.path.basename(wav)[:-4].removesuffix("_trim")
    head, _, tail = stem.partition("_")
    span, _, reason = tail.partition("_")
    lo, _, hi = span.partition("-")
    idx = int(head[3:]) if head.startswith("utt") and head[3:].isdigit() else -1
    return {"files": {"full": wav}, "utterance_id": idx, "tag": "",
            "start_ms": int(lo) if lo.isdigit() else 0,
            "end_ms": int(hi) if hi.isdigit() else 0,
            "sample_rate": TARGET_SR, "close_reason": reason or None}
