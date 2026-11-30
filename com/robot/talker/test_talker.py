# -*- coding: utf-8 -*-
"""``com.robot.talker`` 自检。

运行方式（仓库根目录）::

    python -m unittest com.robot.talker.test_talker -v
    python com/robot/talker/test_talker.py

合成类语音（谐波 + 音节包络）+ ``StatsVoiceprint`` 兜底 ⇒ 验证的是**判据方向与链路正确性**，
不是真实语音精度。真实精度必须上板用真人录音 + CAM++ / SenseVoice 复测。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

import numpy as np

if __package__:
    from .audio import TARGET_SR, Pcm, Stft, load_wav, save_wav
    from .pipeline import TalkerConfig, TalkerPipeline
    from .separate import TemplateSeparator
    from .source import Demo3Source, PcmSource, Utterance
    from .voiceprint import (SpectralTemplate, SpeakerRecord, StatsVoiceprint,
                             VoiceprintStore)
else:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    from com.robot.talker.audio import TARGET_SR, Pcm, Stft, load_wav, save_wav
    from com.robot.talker.pipeline import TalkerConfig, TalkerPipeline
    from com.robot.talker.separate import TemplateSeparator
    from com.robot.talker.source import Demo3Source, PcmSource, Utterance
    from com.robot.talker.voiceprint import (SpectralTemplate, SpeakerRecord, StatsVoiceprint,
                                             VoiceprintStore)

STFT = Stft()
VP = StatsVoiceprint()
STATS_THRESHOLD = 0.90          # 兜底声纹的余弦分布与 CAM++ 不同，阈值必须分开


def voice(f0: float, secs: float = 2.0, seed: int = 0, f1: float = 700,
          f2: float = 1200) -> np.ndarray:
    """谐波堆 + 共振峰包络 + 3.1 Hz 音节门控：两个人的谱形状差异明显。"""
    rng = np.random.default_rng(seed)
    t = np.arange(int(secs * TARGET_SR)) / TARGET_SR
    y = np.zeros_like(t)
    for k in range(1, int(4000 / f0) + 1):
        f = k * f0
        a = 1.0 / (1 + ((f - f1) / 300) ** 2) + 0.6 / (1 + ((f - f2) / 500) ** 2) + 0.15
        y += a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))
    y *= 0.5 + 0.5 * np.sin(2 * np.pi * 3.1 * t) ** 2
    return (0.3 * y / np.max(np.abs(y))).astype(np.float32)


def fixture(seed: int = 1):
    a = voice(110, seed=seed, f1=650, f2=1100)
    b = voice(200, seed=seed + 1, f1=900, f2=1800)
    c = voice(150, seed=seed + 4, f1=500, f2=2400)
    mix = a + 0.9 * b
    mix = (0.7 * mix / np.max(np.abs(mix))).astype(np.float32)
    return a, b, c, mix


def cue(name: str, y: np.ndarray) -> SpeakerRecord:
    p = Pcm(y[None], TARGET_SR)
    return SpeakerRecord(name, VP.embed(p), SpectralTemplate.from_pcm(p, STFT).values,
                         p.duration_ms)


def source(mix: np.ndarray, parts: int = 1) -> PcmSource:
    pcm = Pcm(mix[None], TARGET_SR)
    step = len(mix) // parts
    utts = [Utterance("spkA", i + 1, Pcm(mix[i * step:(i + 1) * step][None], TARGET_SR),
                      i * step * 1000 // TARGET_SR, (i + 1) * step * 1000 // TARGET_SR)
            for i in range(parts)]
    return PcmSource(pcm, "mix", utts)


def pipe(enroll=(), threshold: float = STATS_THRESHOLD, **kw) -> TalkerPipeline:
    p = TalkerPipeline(TalkerConfig(vp_backend="stats", asr_backend="null",
                                    match_threshold=threshold, **kw))
    for name, y in enroll:
        p.enroll(name, Pcm(y[None], TARGET_SR))
    return p


class TestAudio(unittest.TestCase):
    def test_wav_roundtrip_and_resample(self):
        d = tempfile.mkdtemp()
        y = voice(110, 0.5)
        save_wav(os.path.join(d, "a.wav"), Pcm(y[None], TARGET_SR))
        back = load_wav(os.path.join(d, "a.wav"))
        self.assertEqual(back.sample_rate, TARGET_SR)
        self.assertGreater(np.corrcoef(y, back.samples[0])[0, 1], 0.999)
        up = Pcm(y[None], 8000).resample(TARGET_SR)
        self.assertEqual(up.samples.shape[1], 2 * len(y))       # 时长守恒，点数翻倍

    def test_stft_roundtrip(self):
        y = voice(110, 1.0)
        self.assertGreater(np.corrcoef(y, STFT.inverse(STFT.forward(y), len(y)))[0, 1], 0.999)


class TestSeparation(unittest.TestCase):
    def test_masks_partition_and_tracks_sum_to_mix(self):
        a, b, _, mix = fixture()
        sep = TemplateSeparator(STFT)
        g = np.stack([cue("A", a).template, cue("B", b).template], 1).astype(np.float64)
        h = sep._fit(np.abs(STFT.forward(mix)), g)
        masks = sep._masks(g[:, :, None] * h[None])
        self.assertLess(np.abs(masks.sum(axis=0) - 1.0).max(), 1e-6)
        tracks, _ = sep.separate(Pcm(mix[None], TARGET_SR), [cue("A", a), cue("B", b)])
        tot = sum(t.samples[:len(mix)] for t in tracks)
        err = np.sqrt(((tot - mix) ** 2).mean()) / np.sqrt((mix ** 2).mean())
        self.assertLess(err, 0.06, err)          # 只剩 iSTFT 重构误差

    def test_each_track_follows_its_source(self):
        a, b, _, mix = fixture()
        tracks, _ = TemplateSeparator(STFT).separate(
            Pcm(mix[None], TARGET_SR), [cue("A", a), cue("B", b)])
        self.assertEqual([t.speaker_id for t in tracks], ["A", "B"])
        corr = [np.corrcoef(t.samples[:len(mix)], ref)[0, 1]
                for t, ref in zip(tracks, (a, b))]
        self.assertGreater(corr[0], 0.8, corr)
        self.assertGreater(corr[1], 0.8, corr)

    def test_residual_flags_missing_speaker(self):
        """覆盖齐全时未解释低；缺一个人时明显升高 —— 这就是「还有别人」的唯一依据。"""
        a, b, _, mix = fixture()
        sep = TemplateSeparator(STFT)
        pcm = Pcm(mix[None], TARGET_SR)
        _, full = sep.separate(pcm, [cue("A", a), cue("B", b)])
        _, part = sep.separate(pcm, [cue("A", a)])
        self.assertLess(full, 0.15, full)
        self.assertGreater(part, 0.20, part)
        self.assertGreater(part - full, 0.08)


class TestStore(unittest.TestCase):
    def test_roundtrip_and_version_guard(self):
        d = tempfile.mkdtemp()
        store = VoiceprintStore(VP, STFT, d)
        store.enroll("a", Pcm(voice(110, 0.5)[None], TARGET_SR))
        store.save()
        again = VoiceprintStore(VP, STFT, d)
        again.load()
        self.assertTrue(np.allclose(again.records["a"].embedding,
                                    store.records["a"].embedding))

        class Other(StatsVoiceprint):
            model_id = "other-model"

        with self.assertRaises(ValueError):
            VoiceprintStore(Other(), STFT, d).load()


class TestPipeline(unittest.TestCase):
    def test_matches_both_speakers_when_library_covers(self):
        a, b, _, mix = fixture()
        rep = pipe([("A", a), ("B", b)]).run(source(mix))
        self.assertEqual({t.speaker_id for t in rep.tracks}, {"A", "B"})
        self.assertEqual(rep.people, (2, 2), rep.explain())
        self.assertNotIn("unexplained_present", rep.flags)

    def test_missing_speaker_only_raises_upper_bound(self):
        a, b, _, mix = fixture()
        rep = pipe([("A", a)]).run(source(mix))
        self.assertEqual(rep.n_low, 1)
        self.assertEqual(rep.n_high, 2, rep.explain())
        self.assertIn("unexplained_present", rep.flags)
        self.assertEqual({t.speaker_id for t in rep.tracks}, {"A"})

    def test_low_score_is_not_forced_to_an_identity(self):
        a, b, c, mix = fixture()
        rep = pipe([("A", a), ("C", c)]).run(source(mix))
        self.assertEqual(rep.n_low, 1)
        unknown = [t for t in rep.tracks if not t.known]
        self.assertTrue(unknown, rep.explain())
        self.assertLess(max(t.score for t in unknown), STATS_THRESHOLD)

    def test_interval_never_contradicts_itself(self):
        a, b, _, mix = fixture()
        for enroll in ([], [("A", a)], [("A", a), ("B", b)]):
            rep = pipe(enroll).run(source(mix, parts=2))
            self.assertLessEqual(rep.n_low, rep.n_high, (enroll, rep.people))
            self.assertTrue(rep.tracks and rep.wall_ms > 0)

    def test_same_speaker_scores_stable_across_segments(self):
        a, b, _, mix = fixture()
        rep = pipe([("A", a), ("B", b)]).run(source(mix, parts=2))
        for sid in ("A", "B"):
            scores = [t.score for t in rep.tracks if t.speaker_id == sid]
            self.assertTrue(scores, (sid, rep.explain()))
            self.assertLess(max(scores) - min(scores), 0.10, (sid, scores))

    def test_empty_store_reports_all_unknown(self):
        _, _, _, mix = fixture()
        rep = pipe().run(source(mix))
        self.assertTrue(all(t.speaker_id is None for t in rep.tracks))
        self.assertIn("empty_voiceprint_store", rep.flags)
        self.assertIn("unexplained_present", rep.flags)

    def test_rtf_and_timings_are_measured(self):
        a, _, _, mix = fixture()
        p = pipe([("A", a)])
        p.warmup()
        rep = p.run(source(mix))
        self.assertTrue(rep.timings)
        self.assertGreater(rep.wall_ms, 0)
        self.assertLess(rep.rtf, 1.0, rep.timings)


class TestSource(unittest.TestCase):
    def _demo3(self, unusable: bool = False) -> tuple[str, np.ndarray]:
        d = tempfile.mkdtemp()
        sub = os.path.join(d, "spkA")
        os.makedirs(sub)
        mix = fixture()[3]
        step = len(mix) // 2
        lines = []
        for i, (a, b) in enumerate([(0, step), (step, len(mix))]):
            stem = "utt%06d_%d-%d_SILENCE" % (i + 1, a * 1000 // TARGET_SR,
                                             b * 1000 // TARGET_SR)
            save_wav(os.path.join(sub, stem + ".wav"),
                     Pcm(mix[a:b][None], TARGET_SR))
            rec = {"tag": "spkA", "utterance_id": i + 1, "sample_rate": TARGET_SR,
                   "start_ms": a, "end_ms": b, "speech_span_ms": [64, 500],
                   "files": {"full": os.path.join("spkA", stem + ".wav")}}
            if unusable:
                rec["suspect"] = True
                rec["usable_for"] = {"asr": "empty"}
            lines.append(json.dumps(rec, ensure_ascii=False))
        with open(os.path.join(sub, "manifest.jsonl"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
            fh.write('{"utterance_id": 99, "files": {"full": "half\n')      # 半行要跳过
        return d, mix

    def test_manifest_parse_and_paths(self):
        d, mix = self._demo3()
        src = Demo3Source(d, tag="spkA")
        utts = src.utterances()
        self.assertEqual([u.index for u in utts], [1, 2])
        self.assertAlmostEqual(src.read().duration_ms, 1000.0 * len(mix) / TARGET_SR, delta=2)
        self.assertTrue(all(u.usable for u in utts))

    def test_unusable_utterances_are_skipped_and_counted(self):
        d, _ = self._demo3(unusable=True)
        src = Demo3Source(d)
        self.assertEqual(src.utterances(), [])
        self.assertEqual(src.skipped_unusable, 2)
        self.assertRaises(ValueError, src.read)

    def test_pipeline_uses_upstream_utterances(self):
        d, mix = self._demo3()
        rep = pipe().run(Demo3Source(d))
        self.assertEqual(rep.segments, 2, rep.segments)

    def test_filename_fallback(self):
        d = tempfile.mkdtemp()
        save_wav(os.path.join(d, "utt000042_1200-4350_SILENCE.wav"),
                 Pcm(fixture()[3][None], TARGET_SR))
        u = Demo3Source(d).utterances()[0]
        self.assertEqual((u.index, u.start_ms, u.end_ms), (42, 1200, 4350))


if __name__ == "__main__":
    unittest.main(verbosity=2)
