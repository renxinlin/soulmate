# -*- coding: utf-8 -*-
"""输入层：把外部音频（含 ``com.robot.segment.demo3`` 的整句结果）喂成统一的 Pcm。

链路只认 :class:`ISource`。demo3 的落盘形态是**已确认的**（``collector.UtteranceWriter``）::

    <utt-out>/<tag>/utt000042_1200-4350_SILENCE.wav        # 整句，int16 单声道
    <utt-out>/<tag>/utt000042_1200-4350_SILENCE_trim.wav   # 裁到语音区间（+pad_ms）
    <utt-out>/<tag>/manifest.jsonl                         # 一句一行，字段见 Utterance.manifest()

于是本模块有两种读法：

* :meth:`Demo3Source.utterances` —— 一句一条，带 VAD 给的 ``speech_span_ms`` 与逐帧
  ``in_speech``/``zeroed``，编排层直接按句切段（**主用法**，不再自己做能量断句）；
* :meth:`Demo3Source.read` —— 把选中的整句拼成一整段，给「只想要一个 blob」的对比实验用。

``zeroed``（接缝补零）不是真声音，所以活动线一律 ``in_speech and not zeroed``；
``suspect``/``usable_for`` 不为 ok 的整句默认丢掉并计数，不静默兜底。
"""
from __future__ import annotations

import glob
import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .audio import TARGET_SR, Pcm, load_wav


class ISource(ABC):
    """音频来源。分离是段级批处理，所以接口只要求「拿到整段」和「可迭代分块」。"""

    name: str = "source"

    @abstractmethod
    def read(self) -> Pcm:
        """返回一整段待处理音频（实时性口径见 pipeline 的 max_segment_ms）。"""

    def chunks(self, chunk_ms: float = 1000.0) -> Iterator[Pcm]:
        """定长分块迭代器：流式上报进度用；已有自然分段的来源请覆写它。"""
        pcm = self.read()
        step = max(int(chunk_ms * pcm.sample_rate / 1000), 1)
        for i in range(0, pcm.samples.shape[1], step):
            yield Pcm(pcm.samples[:, i:i + step], pcm.sample_rate)

    def utterances(self) -> List["Demo3Utterance"]:
        """上游已经切好的整句；空列表 = 没有外部分段信息，编排层自己按能量断句。"""
        return []

    def hint_segments(self) -> List[Tuple[float, float, str]]:
        """外部给出的 (start_ms, end_ms, 归属) 参考段，供报告与人工复核对照。"""
        return []


@dataclass
class Demo3Utterance:
    """demo3 一句话：整句波形 + VAD 边界 + 逐帧活动 + 原样元数据。"""

    utterance_id: int
    tag: str
    start_ms: int
    end_ms: int
    sample_rate: int
    pcm: Pcm
    speech_span_ms: Tuple[int, int]
    activity: np.ndarray                       # (T,) uint8：in_speech 且不是补零
    frame_ms: float                            # activity 的栅格（demo3 的 block_ms）
    meta: dict = field(default_factory=dict)   # close_reason / suspect / usable_for / holes…

    @property
    def duration_ms(self) -> float:
        return self.pcm.duration_ms

    @property
    def usable(self) -> bool:
        """demo3 自己说这句能用的判断，我们照抄，不改判据。"""
        u = self.meta.get("usable_for") or {}
        return (not self.meta.get("suspect")) and (not u or u.get("asr") == "ok")


@dataclass
class PcmSource(ISource):
    """内存数据源：自检、单测、板端回调已经拿到 buffer。"""

    pcm: Pcm
    label: str = "memory"
    parts: Sequence[Demo3Utterance] = ()

    @property
    def name(self) -> str:
        return self.label

    def read(self) -> Pcm:
        return self.pcm

    def utterances(self) -> List[Demo3Utterance]:
        return list(self.parts)


class WavFileSource(ISource):
    def __init__(self, path: str):
        self.path = path
        self.name = os.path.basename(path)

    def read(self) -> Pcm:
        return load_wav(self.path)


class WavDirSource(ISource):
    """目录里若干 wav（每人一段／每次会话一段），按文件名顺序拼接为一路输入。"""

    def __init__(self, root: str, pattern: str = "*.wav"):
        self.files = sorted(glob.glob(os.path.join(root, pattern)))
        if not self.files:
            raise FileNotFoundError("%s 下没有 %s" % (root, pattern))
        self.name = os.path.basename(root.rstrip("/")) or root

    def read(self) -> Pcm:
        return Pcm(np.concatenate([load_wav(f).samples for f in self.files], axis=1), TARGET_SR)

    def __iter__(self) -> Iterator[WavFileSource]:
        return (WavFileSource(f) for f in self.files)


class Demo3Source(ISource):
    """``com.robot.segment.demo3 --utt-out`` 结果的适配器。

    构造时只解析清单，读波形留在 :meth:`read` / :meth:`utterances`，所以指向一个
    还在被消费线程写入的目录也不会崩（清单按行读，坏行跳过并计数）。
    """

    MANIFEST = "manifest.jsonl"

    def __init__(self, path: str, tag: str = "", trim: bool = False, skip_unusable: bool = True):
        """
        :param path: demo3 的 ``--utt-out`` 目录、某个 tag 子目录、单个 wav，或裸目录（找 *.wav）
        :param tag: 只取某个来源路（``--mix multi`` 时每路一个子目录），空=唯一/全部
        :param trim: 用 ``*_trim.wav``（已裁到语音）而不是整句 wav
        :param skip_unusable: 丢掉 demo3 标了 suspect / asr 不可用的整句
        """
        self.path, self.tag, self.trim, self.skip_unusable = path, tag, trim, skip_unusable
        self.bad_records = 0
        self.skipped_unusable = 0
        self.name = os.path.basename(path.rstrip("/")) or path
        self.records = self._records(path)

    # ---- ISource --------------------------------------------------------
    def read(self) -> Pcm:
        parts = [u.pcm for u in self.utterances()]
        if not parts:
            raise ValueError("没有可处理的整句：%s（清单 %d 条）" % (self.path, len(self.records)))
        return Pcm(np.concatenate([p.samples for p in parts], axis=1), parts[0].sample_rate)

    def chunks(self, chunk_ms: float = 1000.0) -> Iterator[Pcm]:
        for u in self.utterances():
            yield u.pcm

    def utterances(self) -> List[Demo3Utterance]:
        out = []
        for rec in self.records:
            u = self._one(rec)
            if u is None:
                continue
            if self.skip_unusable and not u.usable:
                self.skipped_unusable += 1       # 丢掉的必须计数，不能静默少处理
                continue
            out.append(u)
        return out

    def hint_segments(self) -> List[Tuple[float, float, str]]:
        out, pos = [], 0.0
        for u in self.utterances():
            lo, hi = u.speech_span_ms
            out.append((pos + max(lo, 0) * 1.0, pos + min(hi, u.duration_ms) * 1.0,
                        "%s#%d" % (u.tag, u.utterance_id)))
            pos += u.duration_ms
        return out

    # ---- 解析 -----------------------------------------------------------
    def _records(self, path: str) -> List[dict]:
        """清单来源优先级：tag 子目录的 manifest.jsonl > 自身 manifest.jsonl > 单 wav。"""
        if path.endswith(".jsonl"):
            return _read_jsonl(path)
        if os.path.isfile(path):
            return [{"files": {"full": path}, "sample_rate": TARGET_SR, "utterance_id": 0,
                     "tag": "", "start_ms": 0, "end_ms": 0}]
        subs = sorted(d for d in glob.glob(os.path.join(path, "*")) if os.path.isdir(d))
        recs: List[dict] = []
        for sub in [path] + subs:
            mp = os.path.join(sub, self.MANIFEST)
            if os.path.exists(mp):
                got = _read_jsonl(mp)
                if got and self.tag and got[0].get("tag") != self.tag and \
                        os.path.basename(sub) != self.tag:
                    continue                    # 只要一路时，别的 tag 子目录整个跳过
                recs += got
        if recs:
            return recs
        wavs = sorted(glob.glob(os.path.join(path, "*.wav")))
        if not wavs:
            raise FileNotFoundError("%s 既没有 %s 也没有 wav" % (path, self.MANIFEST))
        for w in wavs:                          # 没清单就按文件名补 metadata，不猜采样率
            recs.append(_record_from_name(w))
        return recs

    def _one(self, rec: dict) -> Optional[Demo3Utterance]:
        files = rec.get("files") or {}
        wav = files.get("trim" if self.trim else "full") or files.get("full")
        if not wav:
            self.bad_records += 1
            return None
        sr = int(rec.get("sample_rate") or TARGET_SR)
        wav = self._resolve(wav, rec)
        if wav is None:
            self.bad_records += 1
            return None
        pcm = load_wav(wav, sr).resample(TARGET_SR)
        act, frame_ms = _activity(rec, pcm.duration_ms)
        meta = {k: rec.get(k) for k in ("close_reason", "aborted", "contiguous", "hole_ms",
                                        "holes", "suspect", "suspect_reasons", "usable_for",
                                        "vad_confidence", "n_parts", "trim_samples",
                                        "zeroed_spans_ms")}
        return Demo3Utterance(int(rec.get("utterance_id", -1)), str(rec.get("tag") or ""),
                              int(rec.get("start_ms", 0)), int(rec.get("end_ms", 0)),
                              sr, pcm, tuple(rec.get("speech_span_ms") or (0, 0)),
                              act, frame_ms, meta)


    def _resolve(self, wav: str, rec: dict) -> Optional[str]:
        """清单里的 ``files`` 是 ``join(out_dir, tag, stem.wav)``——out_dir 是**当时**的字符串，
        可能是相对 cwd 的，所以按几个可能的根依次找，找不到就计数跳过，不猜。"""
        if os.path.isabs(wav):
            return wav if os.path.exists(wav) else None
        tag = str(rec.get("tag") or "") or os.path.basename(self.path.rstrip(os.sep))
        base = os.path.basename(wav)
        cands = [wav, os.path.join(self.path, base), os.path.join(self.path, tag, base),
                 os.path.join(os.path.dirname(self.path.rstrip(os.sep)), base)]
        return next((c for c in cands if c and os.path.exists(c)), None)


def _read_jsonl(path: str) -> List[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:                  # 消费线程刚写半行：跳过，不整体失败
                continue
            if isinstance(rec, dict):
                out.append(rec)
    return out


def _record_from_name(wav: str) -> dict:
    """utt000042_1200-4350_SILENCE.wav → 清单记录（文件名就是 demo3 的 stem，信息全在里头）。"""
    stem = os.path.basename(wav)[:-4]
    stem = stem[:-5] if stem.endswith("_trim") else stem
    head, _, tail = stem.partition("_")
    utt_id = int(head[3:]) if head.startswith("utt") and head[3:].isdigit() else -1
    span, _, reason = tail.partition("_")
    lo, _, hi = span.partition("-")
    return {"files": {"full": wav}, "utterance_id": utt_id, "tag": "",
            "start_ms": int(lo) if lo.isdigit() else 0, "end_ms": int(hi) if hi.isdigit() else 0,
            "sample_rate": TARGET_SR, "close_reason": reason or None}


def _activity(rec: dict, duration_ms: float) -> Tuple[np.ndarray, float]:
    """逐帧 in_speech（排除补零）→ (uint8 活动线, 栅格 ms)；没有 frames 就返回空活动线。

    demo3 的帧细节是 ``{"i","start_ms","end_ms","rms_db","peak_db","in_speech","zeroed"}``，
    栅格 = ``--utt-frame-ms``（默认 32），所以这里既信 ``i`` 也从 start_ms 兜底。
    """
    frames = rec.get("frames") or []
    if not frames:
        return np.zeros(0, np.uint8), 0.0
    f0 = frames[0]
    hop = float(f0.get("end_ms", 0) - f0.get("start_ms", 0)) or 32.0
    t = max(int(duration_ms / hop) + 1, len(frames))
    act = np.zeros(t, np.uint8)
    for f in frames:
        if not f.get("in_speech") or f.get("zeroed"):
            continue
        i = f.get("i")
        i = int(i) if isinstance(i, int) else int(float(f.get("start_ms", 0)) / hop)
        if 0 <= i < t:
            act[i] = 1
    return act, hop
