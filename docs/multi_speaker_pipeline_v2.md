# 多人对话链路 v2（简版）—— 声纹模板提取 + 残差告警 + ASR

> 版本 2026-11-30。本文是**对上一版 v2 的简化重写**：链路从「数人区间 + 盲源分离 + 临时声纹 + 双分支验证」
> 收敛到「已知声纹提取 + 残余告警」，代码从 ~2500 行降到 ~1000 行，接口从 7 个抽象降到 3 个。
> 一句话：**能确认的就说，确认不了的只说「还有别人」，不猜、不建临时身份。**

---

## 0. 链路

```
demo3 整句（已有 VAD）
      │
      ▼
① 分离：录入谱模板当固定字典 → 只解每帧激活 H → Wiener 掩码 → 每路波形
      │
      ▼
② 匹配：每路算声纹向量 → 与录入库算余弦 → 取最大且过阈值 → 一人只认一次
      │
      ▼
③ 残差：拟合谱与观测谱的总变差距离 TV = Σ|V − GH| / (2ΣV) → 超阈值 ⇒ 报「还有未录入的人」
      │
      ▼
④ ASR：每路有活动的轨送 SenseVoiceSmall（认不出也转写，只是不指代）→ 文本 + 计时
```

人数只报 `[已确认, 已确认 + 1]`：下界是「确实认出来的」，上界在残差超阈值时加一。
**不报「3 个人」这种话**——除非 3 个人都认出来了。

## 1. 砍掉了什么，为什么

| 砍掉 | 原因（实测） |
|---|---|
| 盲源分离分支（盲 NMF K 路） | 盲成分是「谁的也不是」的谱块，贴不上声纹；为了让它有意义又得加开放集验证，反而引入最多误判。v1 实测中盲成分抢走已录入人 30%~60% 的能量 |
| 临时声纹（`tmp_*`，会话级） | 开放集候选的「反身验证」在无权重后端上不可靠：任何类语音列都能让拟合变好 0.00~0.05，靠拟合改善验不出真伪；靠份额区间也只是窄带经验值。建错身份的代价 >> 只报「有别人」 |
| mel 带域投影 + 带域残差 | 简版用**同一个线性域拟合**的总变差距离做残差，单一阈值，少一层投影与一套带域参数（该统计量在合成信号上实测有判别力，见 §3） |
| Hungarian 最优分配 + 歧义否决 | 每段最多 K 路、模板已定、一人只认一次，按分数降序贪心即可；实测两种分配只在分数几乎相等时才不同，而那种情况本来就该判「认不出」 |
| 成分数/激活数计数 | 与「几个人」不是一回事：同一人跨帧激活数会变。人数只用「确认身份数 + 残差标志」 |
| 双 ASR 后端（ONNX CTC） | 板上只有 funasr 一条真路径；ONNX 适配器无权重、从未运行过，留着只是死代码 |
| TSE 模型插槽 | 无可用权重；模板+NMF 已能跑通链路。真要上 TSE 时按 `ISeparator` 加一个类即可，不影响上层 |

## 2. 用到的模型（新增了什么）

| 环节 | 模型 / 算法 | 来源 | 状态 |
|---|---|---|---|
| 分段 | `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch` | `com/robot/segment` 已有，本模块**直接用它的整句结果** | 复用，未新增 |
| **声纹（新增）** | `iic/speech_campplus_sv_zh-cn_16k-common`（CAM++ 说话人向量） | funasr `AutoModel`，本模块新增 `CamPlusBackend` | **新增**；沙箱无 funasr，未运行验证 |
| 分离 | **无神经模型**：录入谱模板 + 固定字典 NMF（Lee–Seung 只更新 H）+ Wiener 掩码 | 本模块 `TemplateSeparator`，纯 numpy | 已用合成信号自检；非神经、无需权重 |
| ASR | `iic/SenseVoiceSmall`（`language="auto"`, `use_itn=True`，抹 `<|...|>` 标记） | 与 `com/robot/models/asr/asr.py` 同写法，本模块新增 `SenseVoiceBackend` | 适配器新增；沙箱无 funasr，未运行验证 |
| 兜底声纹 | `StatsVoiceprint`（48 个几何均分 log 频带的能量均值/方差，无权重） | 本模块 | **只用于跑通链路与单测，身份结论不可对外** |

## 3. 算法（每个都只有十几行）

**分离**（`separate.py`）。录入时每人存一条 L1 归一化的平均幅度谱 `g_k`（只在有声帧上平均）。
对混合幅度谱 `V`（F×T）解非负激活 `H`（K×T），字典 `G=[g_1..g_K]` 固定：

```
H ← H ⊙ (Gᵀ (V / (G H))) / (Gᵀ 1)          # KL 型乘性更新，30 次
mask_k = (g_k h_k)² / Σ_j (g_j h_j)²         # 幂 2 的 Wiener，按成分归一
x_k = iSTFT(mask_k ⊙ X)                      # 各轨之和 = 混合（除 iSTFT 重构误差）
```

**匹配**（`pipeline.py`）。每路算声纹向量（CAM++，L2 归一），与库里逐个点积，取最大：
`score ≥ match_threshold` 且该身份本段未被占用 ⇒ 认；否则 `unknown`（仍转写，不指代）。

**残差**（`separate.py`）。只在有声帧上算总变差距离：

```
comp = g_k ⊙ h_k（逐成分）;  TV = Σ|V − Σ_k comp_k| / (2 ΣV)
```

即「拟合谱与观测谱的 L1 差异 / 总幅度」，取值 0（完全解释）~1（完全解释不了）。
不用 `1 − ΣGH/ΣV`：H 的乘性迭代会把 `ΣGH` 拉到与 `ΣV` 同量级，该比例恒 ≈0、无判别力；
TV 距离在合成信号上实测：覆盖齐全 0.105，缺一人 0.253。`TV ≥ residual_min` ⇒ 本段报「还有未录入的人」，人数上界 +1。

**人数**（`pipeline.py`）。`n_low = 各段已确认身份数取最大`，`n_high = n_low + (1 if 任一段 residual 超阈值)`。

## 4. 文件与接口（3 个抽象）

| 文件 | 内容 |
|---|---|
| `audio.py` | `Pcm`（16 kHz 单声道，重采样/裁剪）、`load_wav/save_wav`、`Stft`（幅度谱/iSTFT）、`energy_spans`（能量断句兜底） |
| `voiceprint.py` | `IVoiceprintBackend` → `CamPlusBackend`（真）/`StatsVoiceprint`（兜底）；`SpectralTemplate`（分离字典）；`VoiceprintStore`（npz + `model_id` 版本闸门） |
| `separate.py` | `TemplateSeparator.separate(mix, cues) -> (tracks, residual)` |
| `asr.py` | `IAsrBackend` → `SenseVoiceBackend` / `NullAsrBackend` |
| `source.py` | `ISource` → `Demo3Source`（manifest.jsonl + utt*.wav）/ `WavFileSource` / `PcmSource` |
| `pipeline.py` | `TalkerPipeline`：`enroll / warmup / run`；`TalkerReport.explain()` |
| `demo.py` | 命令行：`enroll`、`run` |
| `test_talker.py` | 自检（合成信号 + 兜底声纹，验判据方向不验精度） |

## 5. 参数默认值

| 参数 | 默认 | 说明 |
|---|---|---|
| `nmf_iters` | 30 | 只更新 H 的乘性迭代次数；在合成信号上 20→30 残差统计才稳定 |
| `mask_power` | 2.0 | Wiener 幂次；1.0 更软、2.0 分离更硬 |
| `match_threshold` | 0.45 | CAM++ 余弦阈值（stats 兜底用 0.90，见 readme） |
| `residual_min` | 0.20 | TV 距离 ≥0.20 视为「还有别人」（合成信号：齐全 0.105 / 缺一人 0.253；真人需重标定） |
| `max_segment_ms` | 8000 | 单段上限，控制批处理时延 |
| `min_activity_ms` | 200 | 短于此的活动轨不建身份、不送 ASR |

## 6. 验收（`python -m unittest com.robot.talker.test_talker -v`）

1. WAV 读写 / 重采样 / STFT 往返；
2. 分离掩码按成分归一 ⇒ 各轨之和等于混合（只剩 iSTFT 误差）；
3. 分离：各轨之和≈混合、每路与其源信号相关 >0.8；覆盖齐全时 TV<0.15、缺一人时 TV>0.20 且差 >0.08；
4. 匹配：同一人跨段分数接近，不同人低于阈值；
5. 残差超阈值 ⇒ `n_high = n_low + 1` 且 `unexplained_present` 红旗；
6. demo3 清单解析（tag 子目录、相对/绝对路径、半行 JSON、不可用整句）；
7. 空库 ⇒ 全部 `unknown` + 红旗，不崩；
8. 每步计时进报告，`rtf` 可读。

## 7. 未验证（不得当作已验证）

`CamPlusBackend`、`SenseVoiceBackend` 在沙箱内没有 funasr，**一次都没跑过**，只按仓库内已验证的调用写法实现；
分离精度与阈值来自合成类语音（谐波+共振峰）在 x86 上的自检，不是真人录音、也不是 RK3566 板端数据。
