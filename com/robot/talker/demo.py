# -*- coding: utf-8 -*-
"""命令行入口。

    # 录入（板上）
    python -m com.robot.talker.demo enroll --id zhangsan --wav /data/zs.wav --db /data/voices
    # 跑 demo3 的整句输出
    python -m com.robot.talker.demo run --audio /data/utt-out --db /data/voices --trim \
        --dump /data/talker_out
    # 开发机没装 funasr 时：--vp stats --asr null，只验链路与耗时
"""
from __future__ import annotations

import argparse
import sys

from .pipeline import TalkerConfig, TalkerPipeline
from .source import Demo3Source


def _cfg(args) -> TalkerConfig:
    return TalkerConfig(vp_backend=args.vp, vp_model=args.vp_model, store_path=args.db,
                        asr_backend=args.asr, asr_model=args.asr_model,
                        nmf_iters=args.iters, mask_power=args.mask_power,
                        match_threshold=args.match, residual_min=args.residual_min,
                        max_segment_ms=args.max_seg, dump_dir=args.dump)


def cmd_enroll(args) -> int:
    pipe = TalkerPipeline(_cfg(args))
    pipe.enroll(args.id, Demo3Source(args.wav, trim=args.trim))
    rec = pipe.store.records[args.id]
    print(f"已录入 {args.id}：emb={rec.embedding.size} 维 模板={rec.template.size} bin "
          f"时长={rec.source_ms:.0f}ms 后端={pipe.backend.model_id} 库={args.db}")
    if not pipe.backend.trustworthy:
        print("! vp=stats 只够跑通链路，身份结论不可对外")
    return 0


def cmd_run(args) -> int:
    pipe = TalkerPipeline(_cfg(args))
    pipe.warmup()
    src = Demo3Source(args.audio, tag=args.tag, trim=args.trim)
    rep = pipe.run(src)
    print(rep.explain())
    print(f"  timings(ms) {rep.timings}")
    if rep.flags.get("asr_not_transcribing"):
        print("! ASR 是空实现：加 --asr sensevoice（需要 funasr）才会真正转写")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="talker", description="声纹模板分离 + 匹配 + ASR")
    g = argparse.ArgumentParser(add_help=False)
    g.add_argument("--db", default=None, help="声纹库目录")
    g.add_argument("--vp", default="campplus", choices=["campplus", "stats"])
    g.add_argument("--vp-model", default=None, help="覆盖声纹模型 id")
    g.add_argument("--asr", default="sensevoice", choices=["sensevoice", "null"])
    g.add_argument("--asr-model", default=None)
    g.add_argument("--iters", type=int, default=30)
    g.add_argument("--mask-power", type=float, default=2.0)
    g.add_argument("--match", type=float, default=0.45)
    g.add_argument("--residual-min", type=float, default=0.20)
    g.add_argument("--max-seg", type=float, default=8000.0)
    g.add_argument("--trim", action="store_true", help="用 demo3 的 *_trim.wav")
    g.add_argument("--dump", default=None, help="每路落盘目录")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("enroll", parents=[g], help="录入一路声纹")
    p.add_argument("--id", required=True)
    p.add_argument("--wav", required=True, help="一段干净语音（wav 或 demo3 单句）")
    p.set_defaults(fn=cmd_enroll)

    p = sub.add_parser("run", parents=[g], help="跑一段已知多人交叉重叠的音频")
    p.add_argument("--audio", required=True, help="demo3 的 --utt-out 目录 / tag 子目录 / wav")
    p.add_argument("--tag", default="")
    p.set_defaults(fn=cmd_run)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
