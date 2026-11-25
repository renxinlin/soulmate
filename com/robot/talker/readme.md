# talker —— 已知声纹驱动的多人重叠分离 + 开放集识别 + ASR（软件层）

目标平台 KICKPI K11C（RK3566，4×A55 + 1 TOPS NPU）。承接 `com.robot.segment.demo3`
的整句结果，对一段**已知是多人交叉重叠**的音频做：

录入声纹 → 声纹驱动提取（exemplar）→ 贴已知身份 → 未解释部分走盲源分离 →
未知人过反身验证后注入**会话级临时声纹**（`reclaim()` 即删）→ 逐轨 ASR →
输出带计时与红旗的报告。

设计文档：`docs/multi_speaker_pipeline_v2.md`；实现阶段的实测修正与失效模式见其 **§13**。

## 跑起来

```bash
# 自检（仓库根目录）
python -m unittest com.robot.talker.test_talker -v

# 合成信号自检：链路通不通、每步多少毫秒
python -m com.robot.talker.demo selftest --speakers 3 --enroll 2 --out /tmp/talker

# 录入一个人的干净语音
python -m com.robot.talker.demo enroll --id zhangsan --wav /path/zs.wav --db /data/voices

# 跑 demo3 的整句输出；板上真模型：--vp campplus --asr funasr
python -m com.robot.talker.demo run --audio /path/utt-out --db /data/voices \
    --vp campplus --asr funasr --trim --out /tmp/talker
```

`--audio` 给 `demo3 --utt-out` 的目录、某个 tag 子目录，或单个 wav 都行。

## 文件与职责（每层一个接口，换模型不动上层）

| 文件 | 抽象 | 实现 |
|---|---|---|
| `audio.py` | `Pcm` / `Stft` / `si_sdr` / `mel_bank` | 纯 numpy+scipy，16 kHz 口径 |
| `voiceprint.py` | `IVoiceprintBackend` | `StatsVoiceprint`（兜底，不可用于精度结论）/ `OnnxVoiceprintBackend` / `CamPlusBackend` + `VoiceprintStore`（npz + index.json，`model_id` 版本闸门）+ `SpectralTemplate`（分离用的谱模板） |
| `separate.py` | `ISeparator.separate/unexplained/share_of` | `NmfSeparator("exemplar")` 声纹驱动（字典列钉在录入模板上，只解激活 H）；`NmfSeparator("blind")` 盲源分离；`OnnxTargetExtractor` 真 TSE 权重插槽；`PassthroughSeparator` 降级态 |
| `matcher.py` | `SpeakerMatcher.assign/consider_unknown` | 一对一最优分配（Hungarian）+ 歧义否决；`TemporaryRegistry` 临时声纹生命周期 |
| `pipeline.py` | `TalkerPipeline.run/enroll/warmup/reclaim` | 编排 + 分段 + 计时 + 红旗 + `TalkerReport.explain()` |
| `asr.py` | `IAsrBackend` | `NullAsrBackend` / `OnnxAsrBackend`(CTC 贪心) / `FunAsrBackend`（`iic/SenseVoiceSmall`，同 `com/robot/models/asr`）+ `clip_by_activity` |
| `source.py` | `ISource.read/chunks/utterances/hint_segments` | `WavFileSource` / `WavDirSource` / `PcmSource` / **`Demo3Source`** |

## 和 demo3 的接缝（已按真实落盘形态绑定）

`com/robot/segment/collector.py::UtteranceWriter` 写出的就是这里吃的东西：

```
<utt-out>/<tag>/utt000042_1200-4350_SILENCE.wav        整句（含 pre/post_roll 与补零空洞）
<utt-out>/<tag>/utt000042_1200-4350_SILENCE_trim.wav  裁到语音（+pad_ms）
<utt-out>/<tag>/manifest.jsonl                         一句一行，含逐帧 frames
```

* **分段直接用它**：`pipeline` 优先用 `src.utterances()` 的整句（VAD 边界、`close_reason`、
  `hole_ms` 都在清单里），自己那套能量断句只作为没有清单时的兜底。
* **不重定义可用性**：`Demo3Utterance.usable` 照抄 `suspect` / `usable_for["asr"]`，
  不为 ok 的整句丢掉并计入 `upstream_utterance_skipped` 红旗，不静默少处理。
* **活动线** = `in_speech and not zeroed`，栅格 = `--utt-frame-ms`（默认 32）。补零段不是真声音。
* 清单路径按 `join(out_dir, tag, stem)` 写，`out_dir` 可能是当时的相对路径，
  所以 `_resolve` 依次试 cwd / `--audio` / `--audio/<tag>` 三个根；半行 JSON 跳过并计数。

## 实测数字（合成类语音 + StatsVoiceprint，x86 沙箱）

只证明**机制方向正确、耗时可测**，不是真实语音精度，也不是板端性能。

* exemplar 分支平均 SI-SDRi（库覆盖齐全）：2 人 +9.8 dB、3 人 +4.8 dB、4 人 +4.0 dB；
  路级 86/90 为正（每档 10 组混合）。
* 库**缺**一个人时，缺失者的能源会被最近的模板抢走 ⇒ 该路 SI-SDR 反而低于混合基线。
  这就是「人数只能出区间、必须有开放集」的实测依据。
* 带域残差：覆盖齐全 0.17~0.25，缺一人 0.24~0.43 ⇒ `unexplained_min=0.28`。
* 单趟分离 18 ms / 5.3 s 音频（RTF 0.003）；整链路 107~146 ms / 段（RTF 0.02）。
* 时域相减不可用作残差：只剩 iSTFT 重构误差（相对 RMS 0.036），缺不缺人是同一个数。

## 未实测（接上即用，上层不动）

`CamPlusBackend`（无 modelscope）、`OnnxVoiceprintBackend` / `OnnxTargetExtractor` /
`OnnxAsrBackend`（无权重）、`FunAsrBackend`（无 funasr）。这几个适配器是按接口契约写的，
**没跑过就是没跑过**，上板第一件事是拿真录音把它们逐个验一遍。
