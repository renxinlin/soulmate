# -*- coding: utf-8 -*-
"""命令行入口（板上与开发机同一用法）。

    python -m com.robot.talker.demo selftest --speakers 3 --seconds 4 --out /tmp/talker
    python -m com.robot.talker.demo enroll --id zhangsan --wav /path/zs.wav --db /data/voices
    python -m com.robot.talker.demo run --audio /path/utt-out --db /data/voices --out /tmp/talker
    # 板上真模型：
    python -m com.robot.talker.demo run --audio /path/utt-out --db /data/voices \
        --vp campplus --asr funasr --trim

selftest 用合成类语音，只回答两个问题：**链路是否正确**、**耗时是多少**。
它不回答「真实语音能分多干净」——那必须上板用真人录音 + 真声纹模型复测。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

try:                                     # 作为包运行
    from . import synth
    from .audio import TARGET_SR, Pcm, Stft, save_wav, si_sdr
    from .matcher import MatcherConfig
    from .pipeline import TalkerConfig, TalkerPipeline
    from .separate import NmfSeparator
    from .source import Demo3Source, PcmSource
    from .voiceprint import SpeakerRecord, SpectralTemplate, StatsVoiceprint
except ImportError:                      # 当脚本直接跑：补仓库根目录
    sys.path.insert(0, os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    from com.robot.talker import synth
    from com.robot.talker.audio import TARGET_SR, Pcm, Stft, save_wav, si_sdr
    from com.robot.talker.matcher import MatcherConfig
    from com.robot.talker.pipeline import TalkerConfig, TalkerPipeline
    from com.robot.talker.separate import NmfSeparator
    from com.robot.talker.source import Demo3Source, PcmSource
    from com.robot.talker.voiceprint import SpeakerRecord, SpectralTemplate, StatsVoiceprint


def _cfg(args, db: str | None = None) -> TalkerConfig:
    return TalkerConfig(vp_backend=args.vp, vp_model=args.vp_model, store_path=db,
                        nmf_iters=args.iters,
                        nmf_bands=args.bands, max_speakers=args.max_speakers,
                        always_blind=not args.no_blind, unexplained_min=args.unexplained_min,
                        max_segment_ms=args.max_seg, asr_backend=args.asr,
                        asr_model=args.asr_model, asr_tokens=args.asr_tokens,
                        dump_dir=getattr(args, "out", None),
                        matcher=MatcherConfig(match_threshold=args.match))


def _src(args):
    """--audio 指向 demo3 的 --utt-out 目录（也可给单个 wav / tag 子目录）。"""
    return Demo3Source(args.audio, tag=args.tag, trim=args.trim)


def _fake_mix(args):
    """合成：args.speakers 路类语音，前 args.enroll 路算「已录入」。"""
    claims, _ = synth.make_talkers(args.speakers, args.seconds, seed=args.seed)
    offsets = tuple(round(i * args.seconds / (2 * args.speakers), 2) for i in range(args.speakers))
    return claims, offsets, synth.mix(claims, [0.9] * args.speakers, offsets)


def _alg_layer(args, claims, offsets, mix) -> None:
    """只测分离本身：exemplar NMF 的 SI-SDR 与单次耗时，绕开断句带来的时间轴偏移。"""
    stft, vp = Stft(), StatsVoiceprint()
    cues = []
    for i in range(args.enroll):
        p = Pcm(claims[i][None], TARGET_SR)
        cues.append(SpeakerRecord(f"spk{i}", vp.embed(p),
                                  SpectralTemplate.from_pcm(p, stft).values, p.duration_ms))
    y = mix.samples[0]
    sep = NmfSeparator(stft, "exemplar", args.iters, args.max_speakers, n_bands=args.bands)
    t0 = time.perf_counter()
    out, unp = sep.separate(mix, cues), sep.unexplained(mix, cues)
    ms = (time.perf_counter() - t0) * 1000.0
    print("— 算法层：声纹驱动 exemplar NMF（不含 ASR/断句）—")
    for i, s in enumerate(out):
        ref = synth.padded(claims[i], offsets[i], len(y))
        print(f"  {s.speaker_id} ← 录入第{i}路  SI-SDR {si_sdr(ref, s.samples):6.2f} dB"
              f"（混合 {si_sdr(ref, y):6.2f} dB ⇒ 增益 {si_sdr(ref, s.samples) - si_sdr(ref, y):+.2f}）"
              f"能源份额 {s.mask_mean:.2f}")
        save_wav(os.path.join(args.out, f"sep_{s.speaker_id}.wav"), Pcm(s.samples[None], TARGET_SR))
    print(f"  未解释能源 {unp:.2f}（阈值 {args.unexplained_min} ⇒ "
          f"{'需要开放集/盲源补' if unp >= args.unexplained_min else '已知声纹已覆盖'}）")
    print(f"  单次分离：{ms:.0f} ms / {mix.duration_ms:.0f} ms 音频 ⇒ RTF {ms / mix.duration_ms:.3f}\n")


def cmd_selftest(args) -> int:
    os.makedirs(args.out, exist_ok=True)
    claims, offsets, mix = _fake_mix(args)
    save_wav(os.path.join(args.out, "mix.wav"), mix)
    print(f"合成 {args.speakers} 路类语音，起点 {offsets}s，混合 {mix.duration_ms:.0f} ms；"
          f"录入前 {args.enroll} 路为已知声纹，其余为未知人\n")
    _alg_layer(args, claims, offsets, mix)

    pipe = TalkerPipeline(_cfg(args, db=os.path.join(args.out, "voices")))
    for i in range(args.enroll):
        pipe.enroll(f"spk{i}", Pcm(claims[i][None], TARGET_SR))
    pipe.warmup()
    rep = pipe.run(PcmSource(mix, "selftest"))
    print("— 链路层：录入→匹配→提取→残差验证→盲源→ASR —")
    print(rep.explain())
    print(f"  timings(ms) {rep.timings}")
    print(f"  会话收尾 reclaim()：{pipe.reclaim()}")
    print(f"\n产物：{args.out}（mix.wav / sep_*.wav / voices/）")
    print("注：StatsVoiceprint + 合成信号 ⇒ 只证明链路通、耗时可测，不代表真实语音精度。")
    return 0


def cmd_enroll(args) -> int:
    pipe = TalkerPipeline(_cfg(args, db=args.db))
    pcm = Demo3Source(args.wav, trim=args.trim).read()
    rec = pipe.enroll(args.id, pcm)
    print(f"已录入 {args.id}：emb={rec.embedding.size} 维 模板={rec.template.size} bin "
          f"时长={rec.source_ms:.0f}ms 后端={pipe.backend.model_id} 库={args.db}")
    if not pipe.backend.trustworthy:
        print("! 该声纹后端只够跑通链路（vp=stats），身份结论不可对外")
    return 0


def cmd_run(args) -> int:
    pipe = TalkerPipeline(_cfg(args, db=args.db))
    pipe.warmup()
    src = _src(args)
    rep = pipe.run(src)
    print(rep.explain())
    hints = src.hint_segments()
    if hints:
        print(f"  demo3 参考分段 {len(hints)} 条，例：{hints[:3]}")
    print(f"  timings(ms) {rep.timings}")
    print(f"  产物 {args.out}/sep_*.wav")
    print(f"  会话结束，临时声纹已删：{pipe.reclaim()}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="talker", description="声纹匹配 + 语音分离 + ASR 链路")
    g = argparse.ArgumentParser(add_help=False)
    g.add_argument("--db", default=None, help="声纹库目录")
    g.add_argument("--vp", default="auto", choices=["auto", "stats", "onnx", "campplus"])
    g.add_argument("--vp-model", default=None, help="onnx 权重路径，或 modelscope 模型 id")
    g.add_argument("--asr", default="null", choices=["null", "onnx", "funasr"])
    g.add_argument("--asr-model", default=None, help="默认 iic/SenseVoiceSmall（同 models/asr）")
    g.add_argument("--asr-tokens", default=None, help="asr=onnx 时的 tokens.txt")
    g.add_argument("--trim", action="store_true",
                   help="取 demo3 的 *_trim.wav（已裁到语音），而非整句 wav")
    g.add_argument("--iters", type=int, default=60)
    g.add_argument("--max-speakers", type=int, default=4)
    g.add_argument("--max-seg", type=float, default=8000.0)
    g.add_argument("--match", type=float, default=0.45)
    g.add_argument("--bands", type=int, default=32, help="分离拟合用的 mel 带数")
    g.add_argument("--unexplained-min", type=float, default=0.28)
    g.add_argument("--no-blind", action="store_true",
                   help="只在建临时声纹的必要时才跑盲源分支（省时间，代价是漏人的风险）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("selftest", parents=[g], help="合成信号自检 + 计时")
    p.add_argument("--speakers", type=int, default=3)
    p.add_argument("--enroll", type=int, default=2)
    p.add_argument("--seconds", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="/tmp/talker_selftest")
    p.set_defaults(fn=cmd_selftest)

    p = sub.add_parser("enroll", parents=[g], help="录入一路声纹")
    p.add_argument("--id", required=True)
    p.add_argument("--wav", required=True, help="wav 或 demo3 结果路径")
    p.set_defaults(fn=cmd_enroll)

    p = sub.add_parser("run", parents=[g], help="跑一段已知多人交叉重叠的音频")
    p.add_argument("--audio", required=True,
                   help="demo3.py 的 --utt-out 目录 / tag 子目录 / 单个 wav")
    p.add_argument("--tag", default="", help="只取 --mix multi 里的某一路（子目录名）")
    p.add_argument("--out", default="/tmp/talker_out")
    p.set_defaults(fn=cmd_run)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
