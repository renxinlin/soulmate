# talker —— 已知声纹的多人语音提取 + 转写（简版）

输入一段**已知是多人交叉重叠**的语音，先录入过谁的声纹，就只把这些人提取出来并转写；
没录入过的人**不猜是谁**，只用残差告警说「还有别人」。设计取舍见
[`docs/multi_speaker_pipeline_v2.md`](../../../docs/multi_speaker_pipeline_v2.md)。

```
demo3 整句 → ① 模板-NMF 分离 → ② 余弦声纹匹配 → ③ 残差告警 → ④ 逐轨 SenseVoice 转写
```

人数只报区间 `[已确认, 已确认 + 1]`：下界是确实认出来的身份数，上界在残差超阈值时 +1。

## 新增了哪些模型

| 环节 | 模型 / 算法 | 状态 | 说明 |
|---|---|---|---|
| **声纹（新增）** | `iic/speech_campplus_sv_zh-cn_16k-common`（CAM++ 说话人向量） | **新增**，未运行验证 | 新增 `CamPlusBackend`；funasr `AutoModel` 直接吃 float32 波形，取 `spk_embedding` |
| **ASR（新增适配器）** | `iic/SenseVoiceSmall`（`language="auto"`、`use_itn=True`） | **新增**，未运行验证 | 新增 `SenseVoiceBackend`，写法与 `com/robot/models/asr/asr.py` 一致 |
| 分段 VAD | `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch` | **复用，未新增** | 不重复加载：直接消费 demo3 已切好的整句（`manifest.jsonl`） |
| 分离 | **无神经模型**：录入平均幅度谱当固定字典 + KL-NMF 只解激活 + 幂 2 Wiener 掩码 | 已自检 | `TemplateSeparator`，纯 numpy/scipy，无权重 |
| 兜底声纹 | `StatsVoiceprint`（48 log 频带能量均值/方差，96 维） | 仅自检 | **身份结论不可对外**，只为没装 funasr 时跑通链路 |

> 诚实声明：`CamPlusBackend`、`SenseVoiceBackend` 在开发沙箱（无 funasr）里**一次都没跑过**；
> 下面所有精度/耗时数字都来自合成类语音 + 兜底声纹，不是真人录音，也不是 RK3566 板端数据。

## 用法

```bash
# 录入一段干净语音（wav 或 demo3 单句目录）
python -m com.robot.talker.demo enroll --id zhangsan --wav /data/zs.wav --db /data/voices

# 跑 demo3 的整句输出（--utt-out 目录；可加 --tag 只看某路）
python -m com.robot.talker.demo run --audio /data/utt-out --db /data/voices \
    --trim --dump /data/talker_out

# 开发机没装 funasr：只验链路、耗时，不产生身份/文本结论
python -m com.robot.talker.demo run --audio /data/utt-out --vp stats --asr null
```

常用参数：`--iters 30`（NMF 迭代）`--mask-power 2.0` `--match 0.45`（CAM++ 余弦阈值，
`--vp stats` 时要 `0.90`）`--residual-min 0.20` `--max-seg 8000`。

报告 `TalkerReport.explain()` 每轨一行：段号、身份（或「未验证」）、余弦分、能量份额、
活动时长、ASR 文本；末尾附红旗：

| flag | 含义 |
|---|---|
| `unexplained_present` | 残差超阈值：有未录入的人在场（**只告警，不建临时身份**） |
| `empty_voiceprint_store` | 库为空，全部按未验证处理 |
| `identity_backend_untrusted` | 用的兜底声纹，身份结论不可对外 |
| `asr_not_transcribing` | ASR 是空实现 |
| `rtf_over_budget` / `asr_rtf_over_budget` | 整体 / 单轨 ASR 超时延预算 |
| `upstream_utterance_skipped` | 上游把若干整句标为不可用 |

## 文件

| 文件 | 职责 |
|---|---|
| `audio.py` | `Pcm`、WAV 读写、`Stft`、`energy_spans` |
| `voiceprint.py` | `IVoiceprintBackend` → CAM++ / 兜底；谱模板；`VoiceprintStore`（npz + `model_id` 版本闸门） |
| `separate.py` | `TemplateSeparator.separate(mix, cues) -> (tracks, residual)` |
| `asr.py` | `IAsrBackend` → SenseVoice / Null |
| `source.py` | `ISource` → `Demo3Source` / `WavFileSource` / `PcmSource` |
| `pipeline.py` | `TalkerPipeline.enroll / warmup / run`；`TalkerReport` |
| `demo.py` | 命令行 `enroll` / `run` |
| `test_talker.py` | 17 项自检（`python -m unittest com.robot.talker.test_talker -v`） |

与 demo3 的接缝：`Demo3Source` 读 `manifest.jsonl`（`tag/utterance_id/files.full|trim`），按
`start_ms/end_ms` 取段；`suspect` 或 `usable_for.asr != "ok"` 的整句跳过并在报告里计数；
没有清单时退化为文件名 `utt000042_1200-4350_SILENCE.wav` 解析或整目录 `*.wav`。

## 沙箱实测（合成谐波语音，x86，**非板端、非真人**）

| 指标 | 数值 |
|---|---|
| 两路分离后与各自源信号相关 | 0.913 / 0.930；两轨之和≈混合（相对误差 <6%） |
| 残差（总变差 TV） | 覆盖齐全 **0.105**；缺一人 **0.253**（阈值 0.20） |
| 端到端 | 2 s 混合 2 段 → 全链路 RTF ≈0.006（无神经模型、ASR 为空实现） |
| 匹配 | 同人 cos 1.00 / 0.99；库里没有的人最高 0.81 < 0.90，保持未验证 |

TV 残差定义为 `Σ|V − GH| / (2ΣV)`（只用有声帧）；不用 `1 − ΣGH/ΣV`，后者在这个拟合下恒 ≈0、无判别力。
`residual_min=0.20` 与两个余弦阈值都必须在真人录音、板端重标定后再用。

## 已知边界

- 只处理**已录入**的人；没录入的人只体现在残差告警里，**没有自己的分离轨、也不会被单独转写**，其语音会残留在谱形最接近的已录入轨中。
- 完全重叠的两路人声，分离质量取决于两人谱模板差异；谱形接近时份额会互相渗透。
- 单段上限 8 s（`max_segment_ms`），超长整句会被切段，跨段身份只靠「一段一人」约束，不做跨段跟踪。
- CAM++ / SenseVoice 未在沙箱运行；板端部署前先跑 `demo.py enroll` + `run` 各一次并核对 RTF。
