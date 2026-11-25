# -*- coding: utf-8 -*-
"""``com.robot.talker`` 的自检（对应 docs/multi_speaker_pipeline_v2.md 的验收口径）。

运行方式（仓库根目录）::

    python -m unittest com.robot.talker.test_talker -v
    python com/robot/talker/test_talker.py            # 亦可独立运行

覆盖的是**链路正确性**（接口契约、不变量、降级行为），不是真实语音精度：
合成类语音 + ``StatsVoiceprint`` ⇒ 身份层的绝对数值没有对外意义，只验证判据方向正确。
真实精度必须上板用真人录音 + 真声纹/ASR 模型复测（见 readme 的「未验证清单」）。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

import numpy as np

if __package__:                                # 作为包运行
    from . import synth
    from .asr import clip_by_activity
    from .audio import TARGET_SR, Pcm, Stft, save_wav, si_sdr
    from .matcher import MatcherConfig, SpeakerMatcher
    from .pipeline import TalkerConfig, TalkerPipeline, split_segments
    from .separate import NmfSeparator, _masks
    from .source import Demo3Source, PcmSource
    from .voiceprint import (SpectralTemplate, SpeakerRecord, StatsVoiceprint,
                             VoiceprintStore)
else:                                          # 当脚本直接跑：补仓库根目录
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    from com.robot.talker import synth
    from com.robot.talker.asr import clip_by_activity
    from com.robot.talker.audio import TARGET_SR, Pcm, Stft, save_wav, si_sdr
    from com.robot.talker.matcher import MatcherConfig, SpeakerMatcher
    from com.robot.talker.pipeline import TalkerConfig, TalkerPipeline, split_segments
    from com.robot.talker.separate import NmfSeparator, _masks
    from com.robot.talker.source import Demo3Source, PcmSource
    from com.robot.talker.voiceprint import (SpectralTemplate, SpeakerRecord, StatsVoiceprint,
                                             VoiceprintStore)

STFT = Stft()
VP = StatsVoiceprint()
OFFS = (0.0, 0.4, 0.8, 1.2)


def fixture(n=3, seconds=2.5, seed=3):
    claims, _ = synth.make_talkers(n, seconds, seed=seed)
    return claims, OFFS[:n], synth.mix(claims, [0.9] * n, OFFS[:n])


def records(claims, idx):
    recs = []
    for i in idx:
        p = Pcm(claims[i][None], TARGET_SR)
        recs.append(SpeakerRecord(f"spk{i}", VP.embed(p),
                                  SpectralTemplate.from_pcm(p, STFT).values, p.duration_ms))
    return recs


def _sep(mode, iters=80, k=4):
    return NmfSeparator(STFT, mode, iters, k)


def _gains(n, seed):
    claims, offs, mix = fixture(n, seed=seed)
    y = mix.samples[0]
    out = _sep("exemplar").separate(mix, records(claims, range(n)))
    return [si_sdr(synth.padded(claims[i], offs[i], len(y)), s.samples)
            - si_sdr(synth.padded(claims[i], offs[i], len(y)), y) for i, s in enumerate(out)]


def _pipe(**kw):
    cfg = TalkerConfig(vp_backend="stats", asr_backend="null", nmf_iters=60,
                       max_segment_ms=6000, **kw)
    return TalkerPipeline(cfg)


def _src(pcm):
    return PcmSource(pcm, "test")


class _OtherBackend(StatsVoiceprint):
    @property
    def model_id(self):
        return "other-model"


# ---- 音频底座 -----------------------------------------------------------
class TestAudio(unittest.TestCase):
    def test_stft_roundtrip(self):
        y = fixture()[2].samples[0]
        self.assertGreater(np.corrcoef(y, STFT.inverse(STFT.forward(y), len(y)))[0, 1], 0.98)

    def test_wiener_partition_is_normalized_in_spectral_domain(self):
        """INV：掩码在成分维上归一 ⇒ 时域相减只剩 iSTFT 的重构误差，残差只能在谱域量。"""
        claims, _, mix = fixture(2)
        y = mix.samples[0]
        spec = STFT.forward(y)
        v = (np.abs(spec) ** 2).astype(np.float64)
        sep = _sep("exemplar")
        g = sep._templates(records(claims, (0, 1)))
        mb = _masks(g[:, :, None] * sep._solve_h(sep.bank @ v, g, sep.n_iters)[None, :, :],
                    sep.bank @ v, 1.0)
        m = sep._to_bins(mb, v.shape[0], g.shape[1])        # 带域 → 细 bin，仍按成分维归一
        self.assertLess(np.abs(m.sum(axis=1) - 1.0).max(), 1e-6)
        tot_spec = (m * spec[:, None, :]).sum(1)            # ⇒ 各轨谱之和就是混合谱
        self.assertLess(np.linalg.norm(tot_spec - spec) / np.linalg.norm(spec), 1e-6)
        tot = np.sum([s.samples[:len(y)]
                      for s in sep.separate(mix, records(claims, (0, 1)))], axis=0)
        err = np.sqrt(((tot - y) ** 2).mean()) / np.sqrt((y ** 2).mean())
        self.assertLess(err, 0.06, err)     # 剩下的是 iSTFT 重构误差，与「缺人」无关

    def test_clip_by_activity_trims_silence(self):
        y = fixture(1)[2].samples[0]
        act = np.zeros(STFT.forward(y).shape[1], np.uint8)
        act[10:40] = 1
        clipped = clip_by_activity(Pcm(y[None], TARGET_SR), act, hop_ms=16.0)
        self.assertLess(clipped.duration_ms, 1000.0 * len(y) / TARGET_SR)


# ---- 分离质量（合成信号）-------------------------------------------------
class TestSeparation(unittest.TestCase):
    def test_exemplar_gain_positive_when_library_covers(self):
        """库覆盖全部说话人 ⇒ 平均 SI-SDRi 为正（合成夹具，量级不对外）。

        两人重叠时每一路都必须有增益；三人时只要求平均为正——音色撞车的模板会把某一路
        抢没，这正是设计上「人数只能是区间、必须有开放集」的原因。
        """
        for n, every_route in ((2, True), (3, False)):
            gains = [g for seed in (1, 2, 3, 7, 13) for g in _gains(n, seed)]
            self.assertGreater(float(np.mean(gains)), 2.0, (n, round(float(np.mean(gains)), 2)))
            if every_route:
                self.assertGreater(min(gains), 0, (n, min(gains)))

    def test_missing_speaker_shows_up_as_unexplained(self):
        claims, _, mix = fixture(3)
        sep = _sep("exemplar")
        full = sep.unexplained(mix, records(claims, (0, 1, 2)))
        part = sep.unexplained(mix, records(claims, (0, 1)))
        self.assertGreater(part, full)
        self.assertGreater(part, 0.2, (full, part))

    def test_blind_components_are_all_active(self):
        _, _, mix = fixture(3)
        out = _sep("blind", k=3).separate(mix, [])
        self.assertEqual(len(out), 3)
        self.assertTrue(all(s.activity.sum() > 0 for s in out))


# ---- 匹配层 -------------------------------------------------------------
class TestMatcher(unittest.TestCase):
    def test_optimal_assignment_pairs_both_when_greedy_would_veto(self):
        """2×2 接近分数下，最优分配应贴对两个；贪心+否决只会贴一个。"""
        claims, _, mix = fixture(2)
        recs = records(claims, (0, 1))
        store = VoiceprintStore(VP, STFT)
        for r in recs:
            store.records[r.speaker_id] = r
        srcs = _sep("exemplar").separate(mix, recs)
        m = SpeakerMatcher(store, MatcherConfig(match_threshold=0.4, ambiguous_margin=0.05))
        self.assertEqual([x.speaker_id for x in m.assign(srcs, VP.embed)], ["spk0", "spk1"])

    def test_unmatched_source_is_not_forced_to_an_identity(self):
        claims, _, mix = fixture(2)
        store = VoiceprintStore(VP, STFT)
        store.records["x"] = records(claims, (0,))[0]
        src = _sep("blind", k=2).separate(mix, [])[1]
        m = SpeakerMatcher(store, MatcherConfig(match_threshold=0.99)).assign([src], VP.embed)[0]
        self.assertIsNone(m.speaker_id)
        self.assertIn(m.decision, ("unknown", "low_quality"))


# ---- 编排层 -------------------------------------------------------------
class TestPipeline(unittest.TestCase):
    def test_reports_known_and_temporary_identities(self):
        """三人重叠只录了两人：已知的照贴，第三个必须留下痕迹（临时身份或未验证开放集）。"""
        claims, _, mix = fixture(3)
        pipe = _pipe()
        for i in (0, 1):
            pipe.enroll(f"spk{i}", Pcm(claims[i][None], TARGET_SR))
        rep = pipe.run(_src(mix))
        ids = {t.speaker_id for t in rep.tracks if t.speaker_id}
        self.assertTrue({"spk0", "spk1"} <= ids, rep.explain())
        self.assertLessEqual(2, rep.n_low)                     # 区间不许自相矛盾
        self.assertLessEqual(rep.n_low, rep.n_high, rep.people)
        self.assertTrue(rep.n_high >= 3 or rep.unexplained >= 0.28, rep.explain())
        temp = [t for t in rep.tracks if str(t.speaker_id or "").startswith("tmp_")]
        self.assertTrue(temp or rep.flags.get("open_set_unverified"), rep.explain())
        self.assertTrue(all(t.speakable for t in rep.tracks if t.known))  # INV-07 只管指代

    def test_count_interval_never_contradicts_itself(self):
        """空库 / 半覆盖 / 全覆盖都不许报出 n_low > n_high 这种自相矛盾的区间。"""
        for n, enroll in ((2, 0), (2, 1), (3, 2), (3, 3), (4, 2)):
            claims, _, mix = fixture(n)
            pipe = _pipe()
            for i in range(enroll):
                pipe.enroll(f"spk{i}", Pcm(claims[i][None], TARGET_SR))
            rep = pipe.run(_src(mix))
            self.assertTrue(rep.tracks and rep.wall_ms > 0, (n, enroll))
            self.assertLessEqual(rep.n_low, rep.n_high, (n, enroll, rep.people))

    def test_reclaim_kills_temporary_identities(self):
        claims, _, mix = fixture(3)
        pipe = _pipe()
        for i in (0, 1):
            pipe.enroll(f"spk{i}", Pcm(claims[i][None], TARGET_SR))
        rep = pipe.run(_src(mix))
        n = len(pipe.registry.records)
        # 建了临时身份，或者明确报「验不过所以不建」——不许既不建也不说
        self.assertTrue(n or rep.flags.get("open_set_unverified"), rep.explain())
        summary = pipe.reclaim()
        self.assertEqual(summary["created"], n)
        self.assertFalse(pipe.registry.records)
        self.assertFalse([r for r in pipe.store.records if r.startswith("tmp_")])
        self.assertEqual(pipe.run(_src(mix)).session["prev_reclaimed"], n)  # 会话之间不串味

    def test_flags_mark_untrusted_backends(self):
        claims, _, mix = fixture(2)
        pipe = _pipe()
        pipe.enroll("spk0", Pcm(claims[0][None], TARGET_SR))
        rep = pipe.run(_src(mix))
        self.assertIn("identity_backend_untrusted", rep.flags)
        self.assertIn("asr_not_transcribing", rep.flags)

    def test_empty_store_still_produces_tracks(self):
        _, _, mix = fixture(2)
        rep = _pipe().run(_src(mix))
        self.assertTrue(rep.tracks)
        self.assertEqual(rep.unexplained, 1.0)
        self.assertIn("empty_voiceprint_store", rep.flags)

    def test_rtf_is_measured_and_reported(self):
        _, _, mix = fixture(3)
        pipe = _pipe()
        pipe.warmup()
        rep = pipe.run(_src(mix))
        self.assertTrue(rep.timings)
        self.assertGreater(rep.wall_ms, 0)
        self.assertLess(rep.rtf, 1.0, rep.timings)

    def test_no_separation_degrade_path(self):
        claims, _, mix = fixture(2)
        pipe = _pipe(degrade_no_separation=True)
        pipe.enroll("spk0", Pcm(claims[0][None], TARGET_SR))
        rep = pipe.run(_src(mix))
        self.assertEqual([t.method for t in rep.tracks if t.speaker_id], ["none"])


# ---- 输入层：demo3 的真实落盘形态 ---------------------------------------
def _demo3_dir(with_tag=True, usable=None, frames=True, relative=True):
    """造一份和 ``collector.UtteranceWriter`` 同构的输出目录，返回 (路径, 混合)。"""
    d = tempfile.mkdtemp()
    claims, _, mix = fixture(2)
    sub = os.path.join(d, "spkA") if with_tag else d
    os.makedirs(sub, exist_ok=True)
    per = len(mix.samples[0]) // 2
    recs = []
    for i, (a, b) in enumerate([(0, per), (per, len(mix.samples[0]))]):
        y = mix.samples[0][a:b]
        stem = "utt%06d_%d-%d_%s" % (i + 1, a * 1000 // TARGET_SR, b * 1000 // TARGET_SR, "SILENCE")
        full = os.path.join(sub, stem + ".wav")
        save_wav(full, Pcm(y[None], TARGET_SR))
        trim = os.path.join(sub, stem + "_trim.wav")
        save_wav(trim, Pcm(y[None][:, per // 4:], TARGET_SR))
        n_frames = int(1000.0 * len(y) / TARGET_SR / 32)
        rec = {"tag": "spkA" if with_tag else "", "utterance_id": i + 1,
               "start_ms": a * 1000 // TARGET_SR, "end_ms": b * 1000 // TARGET_SR,
               "duration_ms": round(1000.0 * len(y) / TARGET_SR), "n_samples": len(y),
               "sample_rate": TARGET_SR, "complete": True, "aborted": False,
               "close_reason": "SILENCE", "contiguous": True, "hole_ms": 0, "holes": [],
               "speech_span_ms": [64, round(1000.0 * len(y) / TARGET_SR) - 64],
               "speech_spans_ms": [[64, round(1000.0 * len(y) / TARGET_SR) - 64]],
               "has_preview": False, "parts": [], "trim_samples": per // 4,
               "files": {"full": _rel(full, d, relative), "trim": _rel(trim, d, relative)}}
        if frames:
            rec["frames"] = [{"i": k, "start_ms": k * 32, "end_ms": (k + 1) * 32,
                              "rms_db": -20.0, "peak_db": -6.0, "in_speech": 2 <= k < n_frames - 1,
                              "zeroed": k == n_frames - 3} for k in range(n_frames)]
        if usable is not None:
            rec["suspect"] = not usable
            rec["usable_for"] = {"asr": "ok" if usable else "empty"}
        recs.append(rec)
    with open(os.path.join(sub, "manifest.jsonl"), "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.write('{"utterance_id": 99, "files": {"full": "half-written\n')  # 半行要能跳过
        if with_tag:
            ghost = {"tag": "spkA", "utterance_id": 3, "sample_rate": TARGET_SR,
                     "speech_span_ms": [0, 500],
                     "files": {"full": os.path.join(sub, "utt000003_0-500_OPEN.wav")}}
            ghost["files"]["full"] = _rel(ghost["files"]["full"], d, relative)
            fh.write(json.dumps(ghost, ensure_ascii=False) + "\n")
    return d, mix, recs


def _rel(p, root, relative):
    return os.path.relpath(p, root) if relative else p


class TestSource(unittest.TestCase):
    def test_demo3_manifest_utterances(self):
        """真实清单形态：tag 子目录 + utt%06d_*.wav + _trim.wav + manifest.jsonl。"""
        d, mix, _ = _demo3_dir()
        src = Demo3Source(d, tag="spkA")
        utts = src.utterances()
        self.assertEqual(len(utts), 2, src.bad_records)
        self.assertEqual([u.utterance_id for u in utts], [1, 2])
        self.assertEqual([u.tag for u in utts], ["spkA", "spkA"])
        self.assertEqual(src.bad_records, 1)                     # 半行不算崩
        self.assertAlmostEqual(src.read().duration_ms, mix.duration_ms, delta=60)
        self.assertTrue(all(u.speech_span_ms[0] == 64 for u in utts))

    def test_demo3_activity_excludes_zeroed(self):
        d, _, _ = _demo3_dir()
        u = Demo3Source(d).utterances()[0]
        self.assertEqual(u.frame_ms, 32.0)
        self.assertTrue(u.activity.any())
        self.assertEqual(u.activity[-1], 0)                      # 尾部帧不在语音里

    def test_demo3_trim_and_unusable(self):
        d, _, _ = _demo3_dir(usable=False)
        src = Demo3Source(d)
        self.assertEqual(src.utterances(), [])                   # 上游说不能用就不处理
        self.assertEqual(src.skipped_unusable, 2)
        self.assertRaises(ValueError, src.read)
        self.assertEqual(len(Demo3Source(d, skip_unusable=False).utterances()), 2)

    def test_demo3_without_manifest_falls_back_to_filenames(self):
        """没清单时按 ``utt000042_1200-4350_SILENCE.wav`` 的命名补元数据，不猜采样率。"""
        d = tempfile.mkdtemp()
        mix = fixture(2)[2]
        save_wav(os.path.join(d, "utt000042_1200-4350_SILENCE.wav"), mix)
        u = Demo3Source(d).utterances()[0]
        self.assertEqual((u.utterance_id, u.start_ms, u.end_ms), (42, 1200, 4350))
        self.assertEqual(u.meta["close_reason"], "SILENCE")
        self.assertEqual(u.activity.size, 0)                     # 没逐帧细节就别编活动线

    def test_demo3_absolute_paths_in_manifest(self):
        d, _, _ = _demo3_dir(usable=None, frames=False, relative=False)
        self.assertEqual(len(Demo3Source(d).utterances()), 2)

    def test_pipeline_segments_from_upstream_utterances(self):
        """有整句就用整句，不再自己能量断句；不可用的整句要亮红旗而不是静默少处理。"""
        d, _, _ = _demo3_dir(frames=False)
        pipe = _pipe()
        claims = fixture(2)[0]
        for i in (0, 1):
            pipe.enroll(f"spk{i}", Pcm(claims[i][None], TARGET_SR))
        rep = pipe.run(Demo3Source(d))
        self.assertEqual(rep.segments, 2, rep.segments)
        self.assertNotIn("upstream_utterance_skipped", rep.flags)

    def test_pipeline_counts_skipped_utterances(self):
        d = tempfile.mkdtemp()
        sub = os.path.join(d, "spkA")
        os.makedirs(sub)
        mix = fixture(2)[2]
        per = len(mix.samples[0]) // 2
        for i, (a, b) in enumerate([(0, per), (per, 2 * per)]):
            y = mix.samples[0][a:b]
            stem = "utt%06d_0-0_SILENCE" % (i + 1)
            save_wav(os.path.join(sub, stem + ".wav"), Pcm(y[None], TARGET_SR))
            with open(os.path.join(sub, "manifest.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"tag": "spkA", "utterance_id": i + 1, "sample_rate": 16000,
                                     "speech_span_ms": [0, 500], "suspect": i == 0,
                                     "usable_for": {"asr": "empty"} if i == 0 else {"asr": "ok"},
                                     "files": {"full": stem + ".wav"}}) + "\n")
        pipe = _pipe()
        pipe.enroll("spk0", Pcm(fixture(2)[0][0][None], TARGET_SR))
        rep = pipe.run(Demo3Source(d))
        self.assertEqual(rep.segments, 1)
        self.assertIn("upstream_utterance_skipped", rep.flags, rep.flags)


# ---- 断句 / 库 ----------------------------------------------------------
class TestSegmentsAndStore(unittest.TestCase):
    def test_split_segments_cuts_long_and_drops_silence(self):
        claims, _, mix = fixture(2)
        sil = Pcm(np.zeros((1, int(1.5 * TARGET_SR)), np.float32), TARGET_SR)
        long_mix = Pcm(np.concatenate([mix.samples, sil.samples], axis=1), TARGET_SR)
        segs = split_segments(long_mix, max_ms=2000, min_ms=400)
        self.assertGreater(len(segs), 1)
        self.assertLessEqual(len(segs), 3)
        self.assertTrue(all(s.duration_ms <= 2400 for s in segs))

    def test_voiceprint_store_roundtrip_and_version_guard(self):
        d = tempfile.mkdtemp()
        claims = fixture(2)[0]
        store = VoiceprintStore(VP, STFT, d)
        store.enroll("a", Pcm(claims[0][None], TARGET_SR))
        store.save()
        again = VoiceprintStore(VP, STFT, d)
        again.load()
        self.assertTrue(np.allclose(again.records["a"].embedding,
                                    store.records["a"].embedding))
        with self.assertRaises(ValueError):        # 后端换版必须拒绝加载
            VoiceprintStore(_OtherBackend(), STFT, d).load()


if __name__ == "__main__":
    unittest.main(verbosity=2)
