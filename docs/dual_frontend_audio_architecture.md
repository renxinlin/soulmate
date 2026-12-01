# 双前端音频架构：多麦克风阵列分离 + 单通道 AI 分离

> 状态：**设计稿 v1，未落库，未实现**。本文是对 `docs/embedded_model_selection.md` §3.3 的**推翻与重写**，不是补充。
> 触发原因：上一版结论「板上不做波形分离，多人靠麦克风阵列 + R7 退化」被否——产品必须**同时**支持两类前端：①多麦克风阵列空间分离；②单通道 AI（模型）分离。
> 本文只动「前端」这一层。设计文档 §1 的四条不变式 I1–I4、§5 路由 R1–R10 的**语义不变**，只是它们现在要跑在可切换的前端之上。接口命名严格沿用 `docs/multi_speaker_pipeline_design.md`（下称**设计文档**）§3/§4 的既有词汇。
> **口径标记**（全文强制，与选型文档一致）：**一手** = 官方页面/论文/驱动源码原文；**推算** = 本文按公式或结构导出；**外推** = 跨芯片/跨指令集引用，**上板必须重测**。本文**不含任何 K11C 实测值**，所有阈值都是待验假设 + 判据。

---

## 0. 结论速览

| 命题 | 结论 |
|---|---|
| 两类前端怎么共存 | **不同层**，不是两个可互换的实现。`IFrontend` 在 **VAD/分段之前**，产出 M 条**连续轨流**（会话期定死）；`ISeparator` 在 **bundle 之后**，按 K 个 target vector 产出 K 条**话语级轨**。级联 = 两者同时开。 |
| 是分工还是等价 | **分工**。阵列负责 SNR / 去混响 / 方位扇区 / 计数佐证；TSE + 声纹负责**同一方位重叠的两个人**。理由：M 麦只能造 **M−1 个空间零陷**（一手依据见 §5.6：AliMeeting 上波束成形对重叠 diarization **无改善**，far DER 15.24 → 15.46%）。 |
| 上一版「算不到」是否成立 | **不成立，撤回**。甲档 TSE ≈0.5–2 G MAC/音频秒（一手：E3Net student 4.50 M 参数、单线程 x86 RTF **0.036**；TF-MLPNet TSE **509 K** 参数、**10 ms 算法延迟**、GAP9 上 3.6–5.6 ms 跑完 6 ms chunk，均为我逐字核过的一手数字）。且分离**跑 4×A55 CPU、完全不占 NPU**，NPU 整块留给 ASR。⚠ 但**别把「小」读成「白拿」**：同一模型朴素 int8 直接掉 **3.9 dB**，要靠混合精度 QAT + 蒸馏才回得到 −0.6 dB（§6.4）。 |
| 上一版「抢不到」是否成立 | **不再是否决项**。C-1（NPU 单引擎串行）依然为真，但结论从「所以不能做分离」变成「**所以分离不进 NPU**」。 |
| 上一版「许不到」是否成立 | **成立，而且是唯一剩下的理由**。甲档里「公开可下载 + 三层许可干净 + 有中文证据」三条同时满足的权重**一个都没有**（§10）。⇒ 正确结论是「**必须自训**」，不是「不做」。 |
| 单通道分离的模型档位 | **甲档**：≤8 M 参数、≤2 G MAC/音频秒、纯 Conv + FC + LSTM/GRU + Sigmoid、**无 Softmax / 无通用 MatMul / 无（或仅 FP16）LayerNorm / 无注意力 / 无 SSM**、因果、算法延迟 10–20 ms。母本三个：**TF-MLPNet**（结构首选）、**E3Net**（有真 CPU RTF）、**VoiceFilter-Lite**（算子最贴 RKNN）。Transformer / Mamba / 全句 gLN 路线**全部出局**。 |
| 有没有更便宜的替代 | **有，优先评估**：target-speaker ASR（TSA-TS，一手 arXiv 2506.20288：overlap 检测头只训练 **769 个参数**，FiLM 注入冻结的流式 ASR），增量算力近乎 0，但要求**能重训/重导出板上的 ASR**。 |
| 计数的硬上界怎么定 | 按前端切换。阵列：`n_upper ≤ min(M, 空间自由度 + 1)`，且 DOA 多峰是**主判据之一**；单通道：只剩 embedding 聚类 + 双 F0，门槛必须更严（`evidence_votes_for_multi ≥ 2` 且 `cluster_gap` 上调），**不允许**因为一次窗内双峰就报 MULTI。 |
| 泄漏/串扰的度量 | 按前端切换语义，同一个 `ILeakageGate` 接口两个实现：`BeamCrosstalkGate`（波束间串扰 + 零陷深度）vs `CosLeakageGate`（残差窗 vs target cos，`leakage_cos = 0.60`）。I3 在两种前端下都必须成立。 |
| 降级阶梯 | **A1 阵列+TSE → A2 仅阵列 → M1 单通道 TSE → M2 混合音 ASR + `overlap=True`**。每级退出条件都是可观测门（§7），`explain()` 必须能报出停在哪一级、为什么。 |
| 现在真正挡路的东西 | **不是模型，是 `com/robot/segment` 的通道假设**：`config.py:21 channels: int = 1` + `config.py:66-67` 对 `channels != 1` 直接 `ConfigError` + `collector.py:581` 硬编码 `channels=1` + bundle 里没有几何/同步元数据。这三处不改，阵列根本进不来（§8，P0）。 |
| 落地顺序建议 | **先阵列后 TSE**。阵列全链路无第三方权重 ⇒ 零许可风险、算力一手数据已够（Capon 0.65 ms / GSC 1.83 ms 每 8 ms 帧，外推口径）；TSE 卡在一手数据/自训预算（Q11），且没有它也只是一条腿（M2）而不是不能工作。 |

---

## 1. 分层：为什么必须两个接口，而不是一个 `ISeparator` 的两个实现

把阵列塞进 `ISeparator` 是最省事的画法，也是错的。三条硬差别：

| 维度 | `IFrontend`（流级） | `ISeparator`（话语级） |
|---|---|---|
| 位置 | VAD / 分段 / 声纹窗提取**之前**，直接吃 ADC 帧 | `UtteranceBundle` 到手**之后**（设计文档 R6 里 `Extractor` 那一格） |
| 条数 | M，**会话开始定死**；运行期改 M 要重建 VAD/ASR 实例与所有状态机 | K，**每句不同**，由 `CountEstimate` + 锚点矩阵现场决定 |
| 输入 | 原始多通道 / 混合波形 + 几何 | 已经切好、已经带完整段与位置段（`full`/`speech`）的 bundle |
| 触发 | 常开（每帧都算，占空比 100%） | VAD/计数触发（占空比 ≈ 重叠占比，工程假设 8–15%，需板端日志回归） |
| 违反什么 | — | 若在分段之前做波形分离，`Counter` 读到的 bundle 已被信号处理改动 ⇒ 破 **I2**（计数被伪影污染），且 `Provisional` 声纹会学到分离伪影 ⇒ 破 **I4** |
| 许可面 | **零**（无第三方权重） | 模型 + 训练数据 + 训练语料三层都要举证 |

所以两层的接缝是：**`IFrontend` 出 M 条轨 → 每条轨各自跑 VAD/分段 → 得到 M 份 bundle → 每份 bundle 可以再过 `ISeparator` 出 K 条子轨**。级联（A1）就是这条链，不是「两个模型并联」。

```
   4×PDM ─► [ArrayFrontend: 校准→GCC-PHAT→Capon/GSC→M 波束] ─┬─ beam0 ─► VAD ─► segment ─► bundle0 ─┐
                                                             ├─ beam1 ─► VAD ─► segment ─► bundle1 ─┼─► Counter/Router（设计文档 §1）
   1×mono ─► [MonoFrontend: 直通 + 可选增强] ────────────────┴─ raw0 ──► VAD ─► segment ─► bundleR ─┘        │
                                                                                                              ▼
                                                                              ISeparator.extract_multi(bundle, targets) ─► LeakageGate ─► per-track ASR
```

### 1.1 接口（ABC 设计稿）

```python
# com/robot/audio/interfaces/frontend.py
class IFrontend(ABC):
    @property
    @abstractmethod
    def descriptor(self) -> "FrontendDescriptor"      # 能力自述，§2；构造期一次读取，运行期不变
    @abstractmethod
    def open(self, session: SessionConfig) -> List["TrackStream"]:
        """返回长度 == descriptor.tracks。不得抛业务异常；失败返回 [] 且 status().reason 非空。"""
    @abstractmethod
    def push(self, frame: "MultiChannelFrame") -> None:
        """采集侧回调，实时上下文；只允许环形缓冲 + 时间戳，不许做重计算。"""
    @abstractmethod
    def poll(self, track: str) -> Optional["TrackFrame"]:
        """track 命名见 §1.2。无数据返回 None，不阻塞。"""
    @abstractmethod
    def status(self) -> "FrontendStatus":              # {ok, degraded, dead} + reason + 自测结论
        ...
    @abstractmethod
    def close(self) -> None: ...

@dataclass(frozen=True)
class TrackStream:
    track: str                 # "raw:ch0" / "beam:120" / "echo:ref"
    sample_rate: int           # 必须 == 下游 ASR 模型的采样率，否则构造期 raise
    latency_ms: int            # 该轨的固定算法延迟，进入端到端预算
    doa_deg: Optional[float]   # 波束中心；raw 轨为 None
    sector_deg: Optional[float]
    beam_width_deg: Optional[float]

@dataclass(frozen=True)
class MultiChannelFrame:
    samples: np.ndarray        # (C, n) float32 ±1.0，C == descriptor.mics，通道顺序由 geometry 决定
    ts_us: int                 # 单调时钟，采集起始
    seq: int                   # 丢帧检测：seq 跳变 ⇒ 记 gap 并降级，禁止静默补零
    ref: Optional[np.ndarray]  # AEC 回采参考（单通道），无则 None
```

`MonoRawFrontend`（tracks=1，直通或挂一个可选增强）与 `ArrayBeamFrontend`（tracks=M，§5）是**对等实现**。`CascadeFrontend` 不是一种新前端——它就是 §1 那条链，阵列在前、`ISeparator` 在后。

### 1.2 轨道 id 命名空间（防串号）

| 前缀 | 含义 | `speaker_id` 何时绑定 | 泄漏度量 |
|---|---|---|---|
| `raw:` | 物理麦克风 | bundle 之后，靠声纹认 | 不适用 |
| `beam:` | 阵列空间波束 | **提取之后**（先有轨、后有人）：波束只保证「这个方向」，是谁要靠 `VoiceprintAnchors` 事后匹配 | 波束间串扰 / 零陷深度 |
| `tse:` | 模型提取轨 | **先定**（cue 决定）：target_vector 进来时就已知是谁 | 残差 vs target cos（`leakage_cos`） |

这一行的差别不是学术洁癖：`beam:` 的轨在声纹置信度不足时**不能**立刻生成 `Provisional`（方位证据不等于身份证据），必须走设计文档 §8 的 `may_create_provisional()`；而 `tse:` 的轨天然是「已认领」的，它的风险在**残差里藏着第二个人**，所以必须过 `ILeakageGate`。两条风险路径不同，用同一个 if 分支写会漏。

`ActivityTracker` 的 `score_matrix` 形状从 `(W, A)` 变成 `(W, A + ΣM + K)`，时间轴同基仍以 bundle 起始为 0；跨轨时间对齐用 `ts_us` 而不是帧计数（阵列轨与 raw 轨延迟不同）。

---

## 2. 能力描述符与运行期协商

```python
@dataclass(frozen=True)
class FrontendDescriptor:
    kind: str                      # "mono_raw" | "array"
    mics: int
    tracks: int                    # M
    spatial_dof: int               # M-1：可独立置零的方向数（阵列）/ 0（单通道）
    geometry: Optional["ArrayGeometry"]     # §5.3；None ⇒ 计数不得用 Evidence.SPATIAL
    sync_ok: bool                  # S1–S3 自测门是否全过（§9）
    aliasing_fmax_hz: float        # 由最小麦距推出的无混叠上限；超过则 DOA 不可信
    per_track_cpu_ms_per_audio_s: float    # 一手/推算都要标口径
    mem_mb: float
    latency_ms: int
    license_risk: str              # "none" | "weights" | "weights+data"
    self_test: Dict[str, str]      # {"S1": "pass", "S4": "fail:..."}
```

协商发生在**构造期 + utterance 边界**，不在帧内：

```
cand = [ArrayFrontend if desc.ok and geometry_verified and self_test all pass else None,
        MonoRawFrontend]                       # 永远存在，是兜底
if config.frontend == "auto": 选 cand 中档位最高者      # 档位序 A1 > A2 > M1 > M2
separator_on = config.separation_enabled and tse.available and tse.license_verified()
mode = (A1 if 阵列 and separator_on else A2 if 阵列 else M1 if separator_on else M2)
```

必须写成断言的三条：

- **(k)** `mode == A2` 时，同一方位（`|Δdoa| < beam_width/2`）的两人**必须**落到 `R7`（整句 ASR + `overlap=True`），不许报两条轨给两个 `speaker_id`——这是 M−1 零陷的直接推论，也是 AliMeeting 负面结果的直接推论。
- **(l)** 前端切换只在 utterance 边界发生；切换后 `IWindowExtractor.model_id` 与 VAD 实例必须重建，否则跨前端的窗向量混进同一簇 ⇒ 破 I2。
- **(m)** `descriptor.geometry is None` 或 `sync_ok == False` 时，`Evidence.SPATIAL` 必须置 `UNAVAILABLE_SPATIAL`（设计文档 §4 已有该位），计数退回单通道语义；**不允许**用「有个阵列但没校准」的 DOA 当证据。

---

## 3. 计数语义按前端切换

设计文档 §6 的主判据是「窗嵌入 + 锚点矩阵」，`Evidence.SPATIAL` 只是可选探针。双前端架构下这张表要按前端改权重（**上一版 §6 只说了「升级为主判据之一」，没说清单通道时怎么退回来，这里补齐**）：

| 证据 | A1/A2（阵列） | M1/M2（单通道） | 说明 |
|---|---|---|---|
| `SPATIAL`（DOA 多峰） | **主判据**，单峰/双峰直接进投票；峰宽 < 波束宽才算两源 | **`UNAVAILABLE_SPATIAL`**，永不参与 | 峰数上限 `spatial_dof + 1 = M` |
| `EMBEDDING`（窗嵌入簇分离度 `cluster_gap`） | 佐证 + **同人同向**的唯一线索 | **主判据** | 单通道时门槛上调（下表） |
| `SPECTRAL`（双 F0 / 谐波堆叠） | 佐证 | 佐证（第二票） | 朗读语料训练出的 embedding 在基频接近时最弱 |
| `ANCHOR`（已知/临时声纹命中数） | 直接给出 K 的下界 | 同左 | 命中 2 个不同锚点 ⇒ 强 `MULTI`，两种前端都成立 |

单通道门槛（`config`，全部待 M7/T5 标定）：`intra_max_cos_single = 0.55`、`evidence_votes_for_multi = 2`（阵列可为 1，**单通道必须 ≥2**）、`cluster_gap_min_single = 0.18`（**新增**，阵列档 0.12）。理由很直白：单通道没有任何物理自由度兜底，误报 MULTI 的代价是凭空造一个 `tmp_*` 身份并污染身份库（I4）。

多人到底多常发生——用一手统计定预期，别拍脑袋。AliMeeting（M2MeT，arXiv 2110.07393v3，**我逐字核过 Table 2**）的**说话人重叠占比 OR**，是按「该会话的说话人数」分档的，**不是会议规模**：训练集 **2 人 14.65% / 3 人 32.43% / 4 人 59.00%**（会话数 71 / 15 / 126），评测集 **15.80 / 27.21 / 49.75%**（3 / 1 / 4 场），**混合全体 2,3,4 人 = 42.27%（train）/ 34.20%（eval）**。

⇒ 三条直接后果：① 家庭**双人**场景取 8–15% 占空比是有据的（最接近的一手数字是 eval 2 人 15.80%）；② **一旦 ≥3 人，重叠就占到 1/3 以上，4 人接近 60%** ⇒ 档 ③「只在 VAD 触发段跑分离」的算力节省在多人会议形态下**只剩 2–3 倍，不是 10 倍**（§6.1 已按此改写）；③ 这也是需求侧「多人」的真实难度基线：4 人会议里**每 5 秒语音就有 3 秒是叠着的**。

**「几个人」这件事的输出形状已被一手文献定型**：多麦克风上的 **Concurrent Speaker Detection** 就是把片段分成「**无人 / 1 人 / >1 人**」三类的独立任务（arXiv 2403.06856，5 页 6 表，AMI/AliMeeting/CHiME5 上实验，**其实现是 Transformer**）。⇒ 两点采用：① 我们的 `SpatialEvidenceProbe` 输出**三态 + DOA 峰数**，不要输出连续分数（这个输出形状是被验证过的）；② **但别误读成「不用模型就能做」**——该文恰恰说明纯能量/纯 DOA 路线在真实会议里不够，才会去上网络。我们的低成本版本是「DOA 峰 + 每波束 VAD 能量」的**规则三态**，它能不能顶住，由 S7 与 T5 的实测判定，不靠引用。

---

## 4. 泄漏 / 串扰语义按前端切换

I3（残差进聚类前必须过 `LeakageGate`）在两种前端下是**不同的物理量**，但同一个接口：

| | A2（波束轨） | M1/A1（TSE 轨） |
|---|---|---|
| 有无「残差」 | 无（波束不产生残差） | 有（residual = 原 bundle − extracted） |
| `judge()` 输入 | `WindowEmbeddings` = **其它波束同时间窗**的向量 | `residual` 窗向量 + `extracted` 向量 |
| 判决量 | 目标波束 vs 干扰波束在同一窗的能量比 + **零陷深度**（阵列响应在干扰方向的增益） | `max_target_cos(residual_window, extracted)` vs `leakage_cos = 0.60` |
| 三种 verdict | `"clean"` / `"leakage"`=同一人打到两波束（**该合并轨**）/ `"new_voice"`=该波束外还有人 | `"clean"` / `"leakage"`=提取不干净（该丢轨）/ `"new_voice"`=残差里有第四人（该建 `tmp_*`） |
| 典型错误 | 漏判 ⇒ 同一个人被算两次，`n_upper` 虚高 | 漏判 ⇒ 残差里的干扰人被注册成临时声纹（需求 E13） |

注意 `"leakage"` 在两边的**处置相反**：波束档是「合并」，TSE 档是「丢弃」。实现时必须按 `descriptor.kind` 分派，绝不能共用一个 `if verdict == "leakage": drop()`。

`SeparatedTrack.quality` 的定义也随之切换：波束档 = 该波束的 SNR 代理（波束能量 / 全向能量 − 1）；TSE 档 = SINR 代理或能量保真度。两者不同量纲 ⇒ **`low_quality` 阈值必须分档配置**，不能共用一个数。

---

## 5. 阵列前端：能做到什么、做不到什么

### 5.1 处理链（每 8–10 ms 一帧）

```
PDM/ADC (C, n) ─► 直流/增益/相位失配校准（S4） ─► 分帧+FFT
  ├─► GCC-PHAT 互相关峰 ─► TDOA ─►（同一套麦坐标数组）─► SRP/Capon 空间谱 ─► DOA 峰列表
  └─► 对每个峰做 DAS 或 GSC/MVDR 波束成形 ─► M 条 16 kHz 单通道轨 ─► 各自 VAD
```

### 5.2 算力（**唯一一手口径是第三方嵌入式实测，必须重测**）

| 算法 | 一手数字（Espressif 嵌入式文档，外推到 A55） | 判定 |
|---|---|---|
| DOA（Capon/MVDR 谱搜索，31 个频点 1.5–4.5 kHz，10° 网格） | **0.65 ms / 8 ms 帧 ⇒ RTF 0.08，8.1% 单核** | ✅ 常开 |
| GSC 波束成形 | **1.83 ms / 8 ms 帧 ⇒ RTF 0.23，22.9% 单核**；SNR **+12 dB**；收敛 ≈1 s | ✅ 但要 1/4 个核 |
| SRP-PHAT + DNN 后处理 | **8.59 ms/帧**（Raspberry Pi 4 / Cortex-A72）⇒ 1.07× RTF | ❌ 别在板上做 2D 谱搜索 |
| 逐源算力（TD-SRP / LC-SRP / LC-SRP-Edge） | 45.49 / 33.13 / 21.97 **MFLOPS 每秒音频**（一手） | 说明「谱搜索 + 压缩」比朴素 SRP 便宜 2× |

对照 §6：阵列的 CPU 单价与甲档 TSE 是**同一量级**，不是「便宜两三个数量级」（上一版说法按 125 ms 帧口径算，帧太大，**在此更正**）。⇒ 「阵列一定免费、模型一定贵」这个直觉不成立，两者要在同一张预算表里竞争（§7）。

协方差矩阵求逆（4×4）本身可忽略，但**必须加对角加载**，否则远场/低 SNR 下 MVDR 权重爆炸——这是波束成形文献里的标准结论，实现时 `w = (Φ+λI)⁻¹d / ((Φ+λI)⁻¹d)ᴴd`，λ 进配置。

### 5.3 几何与分辨率：物理上限要先算清楚

- **λ/2 规则**：16 kHz 下最高有效频率 8 kHz，λ/2 = **1.07 cm**。典型 66 mm 环形阵列在 8 kHz 起空间混叠 ⇒ 无混叠上限 ≈ **2.6 kHz**。⇒ 结论：这类尺寸的阵列**只能做窄带 DOA（1.5–2.6 kHz）+ ±10° 级扇区**，别指望给出精确方位；把 DOA 当「几号方向」而不是「123.4°」。
- **M−1 零陷**：M 个麦克风可精确置零 M−1 个方向 ⇒ 4 麦 = 3 个零陷 = **最多同时区分 4 个方向源**，且这是理想条件（各向同性自由场、无混响、完美同步）。所以 `n_upper` 在阵列档被 M 硬封顶（§3 表）。
- **混响是阵列的天敌**：一手消融（3S-TSE，arXiv 2312.10979）把 T60 从 0.2 s 拉到 0.7 s，STOI 全线掉落；同一篇的阶梯是 无处理 0.620 → +波束成形 0.713 → +TSE 后置 0.793（**总 +17.3%**）。⇒ **空间域补不回混响损失，只能补 SNR**；家用客厅 T60 常在 0.3–0.5 s，这条要在真实房间测（S6）。
- **DOA 与 BF 必须用同一套麦坐标数组**（一手工程文档明文要求）：两套坐标或两套采样率 ⇒ 导向矢量与实测相位不自洽 ⇒ 零陷打偏，波束白做。
- 麦间距/位置误差对模型侧同样致命：阵列失配会降低分离性能（一手 arXiv 2605.18442），而**几何感知**的建模能把不同阵列的差距压到 <0.6 dB 并带来 +5.1 dB SI-SDRi（一手 arXiv 2611.00894）；导向矢量的条件数决定可分离性（一手 arXiv 2610.29778）。⇒ 结论：**几何必须是配置里的一等公民数据，不是注释**。

### 5.4 RK3566 侧的电气与驱动事实（一手，我逐字读过源码）

| 项 | 事实 | 影响 |
|---|---|---|
| PDM 控制器通道 | `sound/soc/rockchip/rockchip_pdm.c`：`channels_min = 2, channels_max = 8`；`PDM_PATH_MAX = 4`，`case 8/6/4/2` 落到 `PDM_PATH0..3_EN` | **4 路 PDM 是一等支持**，不是野路子；8ch 需 2 组 |
| 通道映射 | devicetree `rockchip,path-map` 必须 4 个 cell、取值 0..3 | 麦序与 SDI 线序的唯一真相来源 ⇒ 进 `ArrayGeometry` |
| 已知坑 | 驱动注释里有 `PDM_RX_CLR`（"channel disorder"）与 `"PDM Start Delay Ms"`(20 ms)、`"PDM Filter Delay Ms"`、`"PDM PCM Clk Compensation In PPM"` kcontrol | **通道错位/启动延迟/时钟漂移是官方已承认的问题** ⇒ S1/S2/S3 必测 |
| 官方样例 | `arch/arm64/boot/dts/rockchip/rk3566-evb2-lp4x-v10-pdm-mic-array.dts`：3 条 dai-link（1×i2s + 2×pdm，含 es7202）、`pinctrl-0 = <&pdmm0_clk &pdmm0_clk1 &pdmm0_sdi0..3>`、`rockchip,clk-trcm=<1>`、rk809 `assigned-clock-rates = <12288000>`、`pdmdata-out-enable` / `adc-for-loopback` / `mic-in-differential` | **上一版我说「RK3566 上 4 路 PDM 阵列没有官方样例」，此说作废**——样例存在，`adc-for-loopback` 甚至给了回环自测通路 |
| `compatible` | 驱动 `of_match_device_id` 只有 **`"rockchip,rk3568-pdm"`** | 板级 dts 必须写 rk3568-pdm；社区流传的 `rockchip,rk3566-pdm` / `rockchip,pdm-channel-num` **是编造的**，照抄不生效 |
| 采样率 | MCLK 12.288 MHz + `clk-trcm` 决定实际可达率；官方音频 demo 只覆盖 48 kHz/2ch | 16 kHz 阵列通路需自证（S1） |

### 5.5 一条足以否决整条阵列路线的现实：AEC

语音机器人一定要播 TTS，一定要回声消除，而 **WebRTC AEC3 在多通道 capture 时会先把麦克风下混成单通道再处理**，另：块长 10 ms、只支持 32k/48k。⇒ **4 麦的相位信息不能穿过 AEC3**。可选解只有三条，都各有代价：

1. **AEC 放在阵列之后**：对每条波束各跑一次 AEC（算力 ×M），波束本身已抑制部分回声，工程上最干净。
2. **单通道 AEC + 裸阵并行**：AEC 那条轨只给 ASR 用，DOA/波束用未消回声的原始通道 ⇒ 波束轨残留回声，必须靠 VAD 侧的 `AsrEchoGate`（设计文档 §2 已有）拦。
3. **换硬件 DSP**（XMOS XU316 XVF3800 一类，或 ReSpeaker USB 4-mic）：阵列侧出已处理通道，SoC 只收流。代价是加一颗芯片/加一个 USB 设备，且**这些模块没有一种输出「每人一轨」**（都出 N 个固定方向波束 + 去混响/降噪后的通道），所以 §1 的 `ISeparator` + 身份绑定工作**一点都省不掉**。

顺带记录两条同类约束，避免再次误判：ESP32-S3 的 AEC 最多 2 麦、实测 2.29 ms/32 ms = 7.2% 占用；AC108 8 通道里只有 4 路是麦（另 2 playback + 2 未用）。

### 5.6 波束成形**不解决**重叠说话（一手负面结果，必须写进预期管理）

AliMeeting（M2MeT，arXiv 2110.07393v3）官方基线原文结论（**我逐字核过该句与 Table 3**）：「Considering the high overlap rate of AliMeeting data, **beamformer will suppress the voice of the secondary speaker**, resulting in the speaker diarization performance of the overlap segments **is not improved**」，数字是 Eval-Ali-far → Eval-Ali-far-bf（CDDMA 波束成形）DER@0.25s **15.24 → 15.46%**（0-collar 24.52 → 24.67%）。⇒ 这就是 §0「分工」那一行的来源：**同方位重叠只能靠 TSE + 声纹**，阵列给不了。任何「上了阵列就不需要模型分离」的说法到此为止。

把细节也摊开，免得被断章取义：**按人数拆**，波束成形对 3 人反而略好（10.90 → 10.70%），对 2 人（4.84 → 4.96%）和 4 人（23.18 → 23.40%）都略差——即它对重叠密集的多人口径**没有正向收益**；且注意这是「8 通道阵列只取波束输出单通道」的配置，不等于「每人一波束」的理想阵列部署。所以正确读法不是「波束成形有害」，而是「**波束成形不构成重叠语音的解药**」。

---

## 6. 单通道 AI 分离：模型档位与选型

### 6.1 三档预算（全部跑 CPU，NPU 整块留给 ASR）

| 档 | 场景 / 占空比 | 每秒音频算力需求 | 板上（乐观口径，4×A55） | 能进的模型 |
|---|---|---|---|---|
| ① 全时 2 路盲分离 | 会议常开 | ≈1.1–2.2 GFLOP（一手 Conv-TasNet TPF 0.4 ms/5 ms 帧 ⇒ 推算 0.54 GMAC/音频秒） | RTF ≈0.05–0.10，10–20× 余量 | **TF-MLPNet-BSS 493 K**、**Conv-TasNet causal 5.1 M** ❌不是产品形态（盲分离回答不了「哪个是主人」，还带置换问题） |
| ② 常开单目标提取（产品主形态） | 只取 1 人，占空比 100% | ≈1.0–1.4 GFLOP（E3Net student 推算 0.50 GMAC） | RTF ≈0.13/核 ⇒ ≈24× 余量 | **TF-MLPNet-TSE 509 K**、**E3Net-student 4.5 M**（一手单核 x86 **RTF 0.036**）、**VoiceFilter-Lite 2.2 MB int8** |
| ③ VAD 触发段才跑（推荐） | 重叠占空比：**双人 8–15%（一手最近参照 eval 2 人 15.80%）；3 人 ≥27%；4 人 ≈50%（一手 49.75–59.00%，§3）** | 峰值同上，平均 ×占空比 | 双人平均 <0.3 核；**4 人口径只剩 2 倍节省 ⇒ 必须按档 ② 规划** | ②全部 + **SpeakerBeam-SS 7.93 M**（一手 RTF 0.36/20 ms，EPYC 单核）+ **SpEx+（非因果，只做离线补算，不进实时链）** |

**档位判定**：产品要的「同一栈同时支持阵列与单通道分离」在**档 ②** 成立；③给了把上限推到 ~8 G MAC 的自由度。TargetVoice（一手 6 G MACs、12 MB、10 ms）证明产业界认可的商用档位就在这里，但它的 block 是 **3× TF-GridNet 含 self-attention** ⇒ 按 C-2 算子约束出局，只当「目标规格」参照。

### 6.2 候选总表（关键列）

| 模型 | 参数量 | 每音频秒算力 | 流式/延迟 | 条件 | 权重 | 许可（三层） | 判定 |
|---|---|---|---|---|---|---|---|
| **TF-MLPNet**（arXiv 2508.03047，Clarity 2025，UW；**摘要与 Table 1 我已逐字核过**） | TSE **509 K** / BSS 493 K（一手）；GAP9 eMRAM 上限 **1.5 MB**（一手，与我们的 `mem_budget` 同构约束） | 论文未给。由「GAP9 @370 MHz，6 ms chunk 用 3.6 ms」反推 **≲0.5 GMAC/音频秒**（推算） | **因果流式，一手原句**：「**10 ms output window and a 6 ms hop size, resulting in a 10 ms algorithmic latency**」⇒ **10 ms**（**甲档**） | **d-vector + FiLM**（一手：encoder 之后 FiLM 注入） | **无**：论文未给任何代码/权重 URL | 权重：无 / 数据：LibriSpeech **CC BY-NC 4.0**（禁商用）/ 论文页 **CC BY 4.0** | ★★★★★ **结构首选**：一手即「**移除 self-attention、移除 LayerNorm、GELU→ReLU**」+ 混合精度 QAT int8（同表 TF-GridNet 因 LayerNorm 只能 fp16 ⇒ 23.5 ms/6 ms chunk **不实时**，正好反证我们的算子判断） |
| **E3Net**（Interspeech 2022, `thakker22_interspeech`, pp.992–995，Microsoft；标题一手为「Fast Real-time **Personalized Speech Enhancement**」⇒ 任务是 **PSE = 提取 + 降噪**，非纯 TSE） | student **4.50 M**（一手） | **推算 0.50 GMAC**（20/10 ms 分帧逐层累加；被其 RTF 反证一致） | 因果，≈10 ms | 静态 d-vector 逐帧 concat | **无** | 数据 DNS(riVox+AudioSet) 含商用限制 | ★★★★☆ **唯一有真·单核 x86 CPU RTF 一手实测**（student **0.036**、N=4 0.065、pDCCRN 0.195）；且**自带降噪能力**，远场噪声下比纯 TSE 更贴我们的场景 |
| **VoiceFilter-Lite**（**Interspeech 2020**, pp.2677–2681） | 论文未给总数；一手结构 = 3×uni-LSTM×512（或 256）+ 2×64 FF + FC mask | **论文全文 0 次出现 MACs/GFLOP/RTF**（一手否证） | 逐帧流式（ms 未给） | d-vector | **无**（官方页外链仅论文/slides） | 数据 LibriSpeech **CC BY-NC** | ★★★★★ **算子最贴 RKNN**：原生 LSTM + FC + Sigmoid、batch=1、卷积只走频率轴；int8 **2.2 MB**（一手） |
| **SpeakerBeam-SS**（arXiv 2407.01857 = Interspeech 2024, pp.5033–5037, NTT） | **7.93 M**（一手） | 由一手 RTF **反推 ≈4 GMAC**；MIT 复现测 **21.60 GFLOP/s**（复现者自警结构有出入） | **一手 RTF 0.36、延迟 20 ms**；同表朴素因果 Conv-TasNet-TSE **RTF 1.67** ⇒ 逐帧实现是分水岭 | d-vector | 官方无；第三方 `OpenSpeakerBeam-SS` 有 HF ckpt | **论文本身 CC BY-NC-ND 4.0（ND ⇒ 照它复现严格说不可商用）**；第三方复现代码 MIT（README 明文可商用） | ★★★☆☆ 只读工程结论，**不复用 S4D 结构**（RKNN 无递推原语 + channel-wise LN 仅 FP16） |
| **Conv-TasNet causal**（TASLP 2019） | **5.1 M**（一手 Table IV） | **推算 0.54 GMAC**（一手 TPF 0.4 ms 反证一致） | 一手「even with slower CPUs can perform real-time separation」，10 ms | **无条件** | 有（speechbrain 等） | 代码 Apache-2.0；**WSJ0-2mix 禁再分发** ⇒ 权重不可商用 | ★★★☆☆ 只能当 2 路前端 + 事后声纹配对 |
| **SpEx+**（`alibabasglab/log_wsj0-2mix_speech_SpEx-plus_2spk`） | **推算 11.14 M**（按官方 config 逐层；二手常写 22.24 M，未一手确证） | **推算 7.59 GMAC** | **非因果**（一手 `causal: 0` + `gLN`） | 多尺度语音 cue | **有**，`last_best_checkpoint.pt` **134,255,410 B**（一手） | HF tag **apache-2.0**；仓库 LICENSE 我逐字读 = 纯 Apache-2.0（11,357 B / 201 行）；**数据 WSJ0-2mix 禁再分发** | ★★☆☆☆ **只当训练基线/教师**，不进实时链。它是「字段干净、血统脏」的教科书样本 |
| **SkiM**（ICASSP 2022, pp.681–685） | 未一手取表 | 一手仅「较 DPRNN **省 75%**」 | 一手 online，「**<1 ms 延迟**、17.1 dB 提升」 | 盲分离（Graph-PIT，人数可变） | 仅复现 | 数据 WSJ0/WHAM/LibriSpeech（NC） | ★★☆☆☆ 方向对（会议式、变人数），规模与盲分离属性不合产品 |
| **Fast-ULCNet / ULCNet**（arXiv 2601.14925, B&O） | 0.338 M / 0.685 M（一手） | 一手 1.691/2.057 MMAC **每帧** ⇒ **106/129 MMAC 每音频秒**（62.5 fps，一手 32/16 ms + 512-FFT） | 帧级流式 | 无（**增强，不是 TSE**） | 有代码 | 论文 CC BY-4.0 | ★★☆☆☆ **它不是候选，它是校准锚**：一手 ARM 实测 RTF **0.927 @ Cortex-A53**、0.976 @ RPi3B+（单线程 10k 次均值） |
| **TSA-TS**（arXiv 2506.20288，CC BY-4.0） | overlap 头 **769 个训练参数**（一手） | 一手「**negligible cost / minimal overhead**」（FiLM 只加在首个 block） | 继承 ASR 流式延迟 | FiLM + speaker embedding | 无 | 论文 CC BY-4.0 | ★★★★★ **算力上唯一「几乎免费」的一条**，代价是必须能重训/重导出板上的 zipformer |
| SepFormer / DPRNN / TF-GridNet / MossFormer2 / Demucs / TargetVoice | 50–90 M 级 | >10 G | 多为非因果 | — | 部分有 | — | ✕ **Softmax + SDPA + 通用 MatMul 三者全缺（C-2）**，直接筛除 |
| SepMamba / S4D 类 | — | 甲/乙 | 有 causal | — | 部分有 | — | ✕ **RKNN 无 SSM/复数对角递推原语** |
| **PocketTASNet（Sony CSL）** | — | — | — | — | — | — | ✕ **查无此物**（8 路否证，见 §10-7）。上一轮曾把它当候选提及，**正式撤销** |

### 6.3 算力口径：这件事比选模型更重要

同一类语音图在 Cortex-A 上有两个真实端点，差近 **100×**，用错口径整份选型都作废：

| 口径 | 一手依据 | 单核有效吞吐 |
|---|---|---|
| **乐观**（手工/编译器充分优化的 1-D conv+LSTM 图） | Conv-TasNet TPF 0.4 ms @ i7-5820K、E3Net RTF 0.036 @ Xeon W-2133 单线程 ⇒ 反推 **26–28 GFLOP/s** ≈ Haswell/Skylake 峰值 24–26%。A55 fp32 ASIMD 峰值 = 2×128-bit FMA×1.8 GHz = **28.8 GFLOP/s**（= 参照核 0.27） | **≈7.5 GFLOP/s/核 fp32**；4 核 22–29；int8 SDOT 再 ×4 ⇒ **≈30 GFLOP-eq/核** |
| **悲观**（通用后端、未深度优化） | Fast-ULCNet：129 MMAC/音频秒 + Cortex-A53 **RTF 0.927** ⇒ **≈0.28 GFLOP/s** | **0.3–0.6 GFLOP/s/核** |

⇒ 上一版 §4 写的「5–13 GFLOP/s」落在乐观口径下沿，**成立但前提严格**：必须是强优化图。**若最终走 RKNN `op_target=cpu` 的通用 CPU kernel，请按悲观口径重算，本文所有 RTF 结论退 10–20×，档 ② 立刻不成立。**这就是为什么 §9 的 M/T 系列实测是 Go/No-Go 的唯一裁判。

### 6.4 RKNN 算子约束下的可编译图（自研必须照这张表画）

```
波形 ─► 过参数化 1-D 因果卷积编码器 (k=20ms, stride=10ms, F=512~2048) ─► 100 帧/秒
  └ 每块 ×4~6：
      · 时间轴：**RKNN 原生 LSTM**（batch=1，正好绕开「batch>1 须为 4 的倍数」）
      · 频率轴：Depthwise + 1×1 Pointwise Conv（4D Conv，✅）
      · 需要「全连接」处一律写成 **1×1 Conv** —— RKNN 无通用 MatMul（只有退化形状
        exMatMul A:[b,k,1,n]×B:[b,k,1,m]），而 4D Conv 不受该形状限制。这是本轮最关键的工程规避。
      · 非线性：ReLU/PReLU/Sigmoid（✅）；**禁用 Softmax、禁用 attention**
      · 归一化：**优先去掉**（TF-MLPNet 一手证明「无 LN」是设计目标而非权宜）；
        必须留时用 cgLN（累积 LN，可用 conv+mean 表达），真 LayerNorm 只能走 FP16（exNorm）
  └ 因果膨胀 1-D 卷积堆（dilation 1..64，R 从 3 压到 1–2 以缩流式历史缓冲）
  └ 说话人条件：小 d-vector 编码器（ECAPA-lite）→ **FiLM(scale/shift) 或 concat**，只用 FC/Conv+Mul+Add
  └ 解码头：ConvTranspose1d（✅）+ **Sigmoid mask**
```

三条硬性设计决定（都来自 C-1/C-2，不是审美）：

1. **STFT/iSTFT 放在图外、放 CPU**。图只吃频谱、只出 mask ⇒ 图里没有 FFT、没有复数乘，也不会把非因果的窗函数拖进图。
2. **所有历史（LSTM state、膨胀卷积缓冲、cgLN 累积量）显式作为图的输入/输出张量**，每帧一次 `eval`。RKNN 无状态原语，这一步做不对就是 SpeakerBeam-SS 那张表里的 **RTF 1.67 vs 0.36** 的差距——**「小」不等于「能实时」，逐帧实现才是分水岭**。
3. **帧长固定 20 ms / hop 10 ms**，不用可变窗（`dynamic_input` 仍是实验特性）。注：母本 TF-MLPNet 用的是一手 **10 ms 窗 / 6 ms hop**（hop < window ⇒ 需要 overlap-add 与更深的历史缓冲），我们取 20/10 ms 是为了与 E3Net / VoiceFilter-Lite 的帧口径对齐、少一套缓冲；两者都要**定长**，选哪个由 T2 实测延迟决定。

**量化不是免费的——一手反例（TF-MLPNet Table 3，我逐字核过）**：同一模型 BSS SI-SDRi 从 FP32 **14.12 dB** 掉到纯 INT8 **10.21 dB（−3.9 dB）**，要回到 **13.52 dB** 必须叠加 mixed-precision LSTM + BF16 Conv + 蒸馏损失 KD + MixMLP，代价是**运行时 3.6 → 5.6 ms、功耗 54.9 → 80.1 mW**（6 ms chunk 的实时余量只剩 7%）。⇒ 三条结论写进设计：① **QAT 是训练目标不是部署后处理**，自训流程必须从第一天就带 QAT + KD；② 「−0.6 dB 就搞定」的说法只适用于**最终混合精度档**，朴素 int8 的真实数字是 −3.9 dB；③ 这直接加重选型文档里 CAM++ 的同类风险（存疑 3：全网无 W8A8 实测）——**M6 与 T3 必须各测「fp32 / int8 直接量化 / 混合精度 QAT」三档**，不能只测一档。

训练配方（对齐一手成绩线）：目标 SI-SDR ≈12 dB 档（一手参照 TF-MLPNet TSE 12.37 dB / PESQ 2.37；SpeakerBeam-SS d1 SDR 11.58）；损失用 **VoiceFilter-Lite 的非对称抑制损失** + 自适应强度 `w∈[0.3,1.0]`（一手：w=0.3 显著减轻对非语音与单人语音的伤害）——这条直接回答产品侧「分离不能伤害正常识别」；因果化代价一手记录为 1.8 dB、蒸馏可补回约 0.9 dB；教师用非因果 SpEx+（权重在手）。

### 6.5 可商用中文重叠语料：真正比算力更硬的瓶颈

**世界上不存在任何一份「已混合好的中文 2-talker 重叠语音」带商用许可。** 唯一可行路线 = 用可商用中文干净语音在线自混。

| 语料 | 规模 | 许可（一手逐字） | 商用 | 用法 |
|---|---|---|---|---|
| **AISHELL-1**（OpenSLR SLR33） | 178 h / **400 说话人** | `License: Apache License v.2.0` | ✅ | **主力**：混合素材池 + d-vector 的 speaker 标签 |
| **THCHS-30**（SLR18） | 10 h / ≈60 人，附 `test-noise.tgz` | `License: Apache License v.2.0` | ✅ | 说话人多样性 + **自带噪声集** |
| **AliMeeting**（SLR119） | 真多通道会议 | `License: CC BY-SA 4.0` | ⚠ SA 传染 | **仅评测**，不进训练集（是否构成 derivative 无定论） |
| **REAL-T / REAL-TSE** | 真人真实重叠对话 | CC BY-SA-4.0 + 明文「**Do not train … on DEV**」 | ⚠ | 第二阶段微调/评测 |
| MAGICDATA-ST-CMDS（SLR68） | 755 h | `CC BY-NC-ND 4.0` | ❌ | 排除 |
| VoxCeleb / CN-Celeb / WenetSpeech / WSJ0-2mix / LibriSpeech | — | 各自非商用/已撤回分发/禁再分发 | ❌ | 排除 |

最小可行训练集（全 Apache-2.0）：`AISHELL-1(400 spk) + THCHS-30(60 spk)` → 在线 2-talker 混合 `SIR ∈ {−5,0,5} dB` + 随机 RIR + THCHS 噪声 → 4 s @16 kHz；enrollment 取同一 speaker 的另一条 utterance。**最大风险**：两者都是**朗读**语料，缺真实竞谈韵律 ⇒ 用 AliMeeting/REAL-T 做**只评测**的分布漂移监控。

---

## 7. 级联、总预算与降级阶梯

### 7.1 四档运行形态

| 档 | 前端 | `ISeparator` | 轨数 | 计数上界 `n_upper` | 「谁在说」来源 | 重叠段文本 | 停在该档的可观测 reason |
|---|---|---|---|---|---|---|---|
| **A1** | 阵列 | 开（对重叠波束再提） | M（+K 子轨） | ≤ M | 波束能量 + 声纹 + TSE cue | 每波束 ASR，必要时子轨 ASR | — |
| **A2** | 阵列 | 关 | M | ≤ M | 同上 | 同方位重叠 ⇒ **R7**（整句 ASR + `overlap=True`） | `tse_unavailable` / `tse_license_unverified` / `tse_rtf_fail:T1` |
| **M1** | 单通道 | 开 | 1（+K） | ≤ `max_extract_targets`=3（`spatial_dof=0` 时不再受 M 封顶，但受锚点数与簇分离度封顶） | embedding 软分配 | K 条子轨各跑 ASR | `no_array_hw` / `array_selftest_fail:S3` / `array_aliasing:geometry_unverified` |
| **M2** | 单通道 | 关 | 1 | 只报 `MULTI`/`SINGLE`，**不承诺人数** | 活动线仍由声纹软分配给出 | **R7** | `separation_enabled=False`（默认） |

设计文档 R6/R7 不需要改：R6 = 「MULTI+SIMULTANEOUS 且 enabled」⇒ 在 A1/M1 生效；R7 = 「disabled」⇒ 在 A2/M2 生效。新增的只是**同一个 `separation_enabled` 在前端不同时的效果不同**，以及 A2 内部「同方位重叠仍走 R7」这条断言 (k)。

### 7.2 预算表（推荐形态 M1/A1，4 GB SKU，推算 + 口径标注）

| 组件 | 单元 | 常驻 | 每秒音频占用 | 口径 |
|---|---|---|---|---|
| 流式 zipformer（每轨一份 handle，**权重单例共享**） | **NPU 独占** | 25 MB int8 | RTF 0.183/轨；4 轨 = **0.73 < 1** | **一手**（RK3566/3568, FP16, 仅推理） |
| Silero VAD v4 × M | CPU core0 | 2 MB（int8 208 KB） | ≈0.03 | 一手 x86，需重测 |
| CAM++ 声纹窗提取（静态 151 帧重导出 + 共享增量 fbank） | CPU core1 | 28 MB fp32 | ≈1.15 GFLOP/音频秒 ⇒ 外推 RTF 0.09–0.23 | **推算/外推**，无一手 ARM 值 |
| 阵列 DOA + GSC | CPU core1 | 67 KB/帧 缓冲 | RTF 0.08 + 0.23 | **一手（Espressif）外推** |
| **TSE（档 ② / ③）** | **CPU core2/3** | **0.5–4.5 MB int8** | **0.5–1.4 GFLOP/音频秒**；③ 再乘占空比（**双人 8–15%，4 人口径 ≈50%，见 §3**） | **推算**（母本一手 RTF 折算） |
| 合计（A1） | — | **≈100–170 MB** | NPU 0.73；CPU ≈1.6–2.6 核 | 推算，未含系统与唤醒链路 |

冲突要摊开：4 条 NPU 轨 0.73 只在**VAD + 声纹 + 分离全在 CPU** 时成立（C-1：NPU 单引擎串行、`core_mask` 不支持、`async_mode` "Not Supported yet"）。⇒ **任何把 TSE 或 CAM++ 往 NPU 挪的想法都要重做 ASR 时间片方案**，当前设计**明确否决**（断言 (n)：`separation.device != "npu"`）。

---

## 8. P0 前置改造（`com/robot/segment`——现状挡路，按行号）

不改这七处，阵列与双前端都进不了现有链路。**只列设计与判据，不改代码。**

| # | 位置 | 现状 | 为什么挡路 | 改法（设计层） |
|---|---|---|---|---|
| P0-1 | `config.py:21` `channels: int = 1`；`config.py:66-67` `if ... or c.channels != 1: raise ConfigError` | 硬 gate | 任何多通道配置在**构造期**就抛 | 允许 `channels ∈ {1,2,4,8}`；新增 `track_role`/`geometry` 校验（`path-map` 4 cells 0..3 对齐驱动）；把断言从「channels==1」改成「**每个 IFrontend 交给下游的轨是单通道**」 |
| P0-2 | `collector.py:581` `UtteranceBundle(..., channels=1, ...)` 硬编码；`:659` AudioSegment 通道数；`:864` wav writer `setnchannels(1)` | 三处写死 1 | bundle 无法携带轨身份 | `bundle.track: str`（§1.2 命名空间）+ `channels` 实取；writer 按实通道写（多通道 wav 的 interleaving 顺序须显式） |
| P0-3 | `to_bundle()` 输出**无几何、无同步质量、无前端类型**字段 | 下游无法区分 beam/raw/tse | §2 断言 (l)(m) 无法执行；声纹侧会把不同前端/不同方位的窗混进同一簇 | 新增 `BundleProvenance`：`frontend_kind, track, doa_deg, geometry_id, sync_ok, mclk_hz, mic_layout_hash`；并规定 **簇内求 cos 前 `geometry_id`+`model_id` 必须全等**，不等直接 raise（同 `IWindowExtractor.model_id` 的做法） |
| P0-4 | `usable_for["separation"] = "ok" if (full.n_samples and not pos_holes) else ...` | 只看有无空洞 | 阵列轨的空洞语义与单通道不同：丢帧 = **相位断裂**，波束成形产物不可用 | 按 `frontend_kind` 分派：raw/tse 沿用现规则；beam 额外要求该段内 `seq` 连续且 `sync_ok` |
| P0-5 | `demo2.py` 的 `--mix`（取值 mean / energy / multi）、`--channels 4 --input sim` | **是原始麦克风通道，不是波束** | 极易被误当「已经支持阵列」；`--mix multi` = 每路一个 VAD 实例，语义与 M 波束不同 | 文档与 `--help` 明确区分「raw channel」与「beam」；新增 `--frontend`（mono / array），array 走 IFrontend |
| P0-6 | 采集侧无帧序号/丢帧计量（`MicSource` 不做 drop 记账） | 静默补零风险 | `seq` 跳变被填零 ⇒ DOA 出假峰、TSE 出爆音，且不可观测 | `push()` 的 `seq` 必须校验；丢弃数、最大 gap 进 `FrontendStatus` 与 `PipelineMetrics` |
| P0-7 | VAD 单实例假设（每轨一份状态机） | M 轨 × N 实例的内存/延迟未建模 | 4 轨就是 4 份 VAD + 4 份 ASR handle | 明确「**权重单例 + 每轨 handle**」模型：`RSS ≈ S + N·P`；写进 §7.2 预算并在 M13 实测 |

另附上一条已提过的老账：`com/robot/models/asr/asr.py` 是脚本形状（funasr `SenseVoiceSmall` + FSMN-VAD、`device="cpu"`），**抽成 `IASRBackend` 是 P2 前置**（设计文档 §13-P2），双前端把这件事从「整洁性」升级成「阻塞项」——因为一个会话要 `1 + M` 次 `recognize()` 并发。

---

## 9. 度量与验收门（板端只有实测能定生死）

### 9.1 阵列自测 S1–S7（出厂/ bring-up 阶段，纯电气+声学，不需要模型）

| # | 测什么 | 方法 | 通过判据 | 不过怎么办 |
|---|---|---|---|---|
| S1 | 4 路 PDM 同时出流 + 16 kHz | `arecord -f S16_LE -r 16000 -c 4`，检查 `path-map` | 无 xrun、无通道错位、时长线性 | 退回 M 档（单通道） |
| S2 | 通道间**启动延迟** | 同一宽带源（拍手/扫频）灌所有通道 | 通道间时延 **< 100 µs** 且固定（注意驱动自带 "PDM Start Delay 20 ms"/"Filter Delay" 需对齐） | 静态延迟补偿；不可补则放弃 DOA |
| S3 | 相位/增益一致性 | 远场单频扫频 0.3–8 kHz，测通道间互谱相位 | **±10° 以内 @1.5–4.5 kHz**；增益差 **<1 dB** | 加校准矩阵；超差判「阵列不可用」 |
| S4 | 失配估计（DMIC 本底） | 静房 60 s 测通道间噪声相关 | 参考量级：PDM 麦间群延迟失配一手报道 **18–115 ns**、灵敏度 **±1–3 dB**；显著超此 ⇒ 硬件问题 | 换麦/换布局，软件救不回 |
| S5 | 几何与混叠 | 实测麦距，算 `aliasing_fmax` | 记录进 `ArrayGeometry`；若 `< 2.6 kHz` ⇒ DOA 只准用 1.5–2.6 kHz 子带 | 缩窄工作频段 |
| S6 | 真实房间 SNR / 混响收益 | 1 m / 3 m 双人在场，测每波束 SNR 与误识 | **SNR ≥ +8 dB**（一手同类实测 GSC +12 dB）；T60 记录 | 加/换增强模块（XVF3800 一类） |
| S7 | 方位可分性 | 两人分别在 0°/90°/同方位，跑 `Counter` | 异方位必出 `MULTI`；**同方位允许失败**（这是 §5.6 的已知上限，写进验收而不是当 bug） | 若异方位也漏 ⇒ DOA/BF 坐标不一致，先查 §5.3 |

### 9.2 算力/延迟 M 系列（沿用选型文档 §7，追加 M13–M15）

M8（PDM 同步）/M9（GCC-PHAT+MVDR 实耗时）由 S1–S3、§5.2 承接，**判据改为一手对齐口径**：以 8 ms 帧测，`RTF_doa ≤ 0.10`、`RTF_gsc ≤ 0.30`。新增：

| # | 测什么 | 判据 |
|---|---|---|
| M13 | 每轨 VAD/ASR handle 的边际内存（`RSS ≈ S + N·P`） | `P ≤ 12 MB` 且 4 轨总 RSS ≤ 250 MB（2 GB SKU） |
| M14 | 帧级 CPU harness（手写 C++，逐帧、带显式历史缓冲）与 RKNN `op_target=cpu` 通用后端**各测一遍** | 两者差 >5× ⇒ 必须走自研 harness，禁用通用 CPU fallback（§6.3 悲观口径） |
| M15 | NPU 时分复用排队公平性（阵列 M 轨 + 子轨 K 同时请求 ASR） | P95 队列等待 ≤ 300 ms，否则砍 `max_extract_targets` |

### 9.3 分离效果 T 系列（自训模型的门，任何一条不过就不出厂形态开启 M1/A1）

| # | 测什么 | 判据（初始线，需标定） |
|---|---|---|
| T1 | 板端逐帧 RTF（档 ③ 占空比下） | **≤ 0.30/核**；>0.6 ⇒ 退回 M2 |
| T2 | 算法延迟（波形进 → mask 出） | **≤ 20 ms** |
| T3 | 目标人 SI-SDR 提升 | **≥ 8 dB**（一手同档参照 11–12 dB，先取保守） |
| T4 | **对单人语音的过度抑制** | 单人段 ASR CER 恶化 **≤ 0.5 绝对点**（这是硬门，对应 §6.4 的非对称损失；不满足就不许常开） |
| T5 | 泄漏拦截 | 自建 2-talker 集上 `CosLeakageGate` 的漏判率 ≤ 5%、误判 ≤ 3% |
| T6 | 中文泛化 | 朗读自混集 vs AliMeeting/REAL-T 真重叠集的 **TER 差距 ≤ 10 绝对点**（超了说明朗读语料分布不够，§6.5 的风险兑现） |
| T7 | 置换/身份稳定 | 同一会话内 `tse:` 轨的 `speaker_id` 不得跨句翻转（cue 条件天然免疫，此项用于抓实现 bug） |

---

## 10. 许可增量（本轮新增、修正与撤销）

1. ⚠ **新增：论文许可本身可以是雷**。`SpeakerBeam-SS` 的 arXiv 页字段是 **CC BY-NC-ND 4.0**——**ND 意味着「照着它复现/改造」在严格解释下不可商用**。⇒ 只允许读其**工程结论**（逐帧实现、RTF 0.36 vs 1.67 的对照），不得复用其 S4D 结构。这条上一版完全没写。
2. ⚠ **修正：`ClearerVoice-Studio` 的许可定性要改口径**。上一版记它「含 private data」——本轮逐字核验：仓库 `LICENSE` = **纯标准 Apache-2.0（11,357 B / 201 行）**，无任何权重专有条款、**不含 "private data" 字样**；主 `README.md`（9,796 B）`grep license|private|commercial` **0 命中**。⇒ "private data" 只可能出自 **ModelScope/HF 的 model card 正文**，而该正文**本轮抓取多次失败（302/超时/429）**。**状态：存疑，既未坐实也未撤销**，出厂前必须逐字读那张卡。
3. ⚠ **新增「字段干净、血统脏」样本**：`alibabasglab/log_wsj0-2mix_speech_SpEx-plus_2spk` HF tag **apache-2.0**、仓库 LICENSE 干净，但**训练数据 WSJ0-2mix 上游禁再分发**。⇒ 结论：**Apache 字段不构成数据层举证**，与 §5（选型文档）VoxCeleb 那条是同一个错误的两种形态。
4. ⚠ **新增：音频-only TSE 在 ClearVoice 里事实上不可用**。一手核验 `clearvoice/config/inference/` 只有 `AV_MossFormer2_TSE_16K`（唇动）、`FRCRN_SE_16K`、`MossFormer2_SE_48K`、`MossFormer2_SS_16K` 等；`clearvoice/models/` 下 TSE 只有 `av_mossformer2_tse`。⇒ 它的「目标说话人提取」= **音视频 TSE**，产品用不上。
5. ✅ **可商用素材正面清单（本轮唯一好消息）**：**AISHELL-1（SLR33）与 THCHS-30（SLR18）OpenSLR 官方页字段均为 `License: Apache License v.2.0`** ⇒ 中文 TSE/声纹自训有法可依的最小底座。仍建议对 AISHELL 正文「academic and commercial」原句留档截图。
6. ⚠ **保留但降级**：AliMeeting **CC BY-SA 4.0**（只评测不训练）、MAGICDATA-ST-CMDS **CC BY-NC-ND 4.0**、REAL-T **CC BY-SA-4.0 + 明文禁训 DEV**、LibriSpeech/WSJ0 系（**所有甲档母本论文都用它们 ⇒ 任何「直接拿来」的权重生来不可商用**）。
7. ✕ **两条正式撤销**：① 我自己上一轮提到的 **「TSEC-Array challenge」这个名字不存在**（GitHub `search/repositories?q=TSEC-Array` → `total_count: 0`；Delcroix et al. ICASSP 2024 一手数字未取得）；相关领域证据改用 **MISP 2023（arXiv 2309.08348）**、**Clarity CEC2（arXiv 2302.07928）**、**REAL-TSE（arXiv 2607.15198）**。② **PocketTASNet 查无此物**，8 路否证：arXiv API `totalResults=0`、arXiv 站内「Sorry, your query … produced no results」、GitHub 网页与 API 均 **0 results**、Sony CSL Paris 组织 132 个仓库逐名核对无 TASNet、ISCA Archive 2023/2024/2025 三份官方目录 `grep -ci pocket = 0/0/0`（已用同期真实标题做阳性对照）。**覆盖缺口如实声明**：DBLP 被反爬拦截、Semantic Scholar API 429、IEEE Xplore 未尝试 ⇒ 不能称「绝对不存在」。
8. ✕ **新增：一条搜索索引污染记录，防止后续再被引**。`penta2himajin/tse-conv-tasnet-48k`（自称 1.45 M 参数、因果零前瞻、ECAPA-192 条件、cumulative LN、VCTK+DEMAND 均 CC BY 4.0、SI-SDR +8.55 dB，描述完美得像答案）**已证伪**：HF API curl 40 s 超时、镜像 `hf-mirror.com` 返回 `{"error":"Repository not found"}`，同一结果页还含明显不存在的 arXiv 编号。⇒ **谁再引用它，以本条为准。**
9. ✅ **阵列路线的许可结论不变**：波束成形/GCC-PHAT/MVDR/GSC **无第三方权重**，许可风险为零；XMOS/ReSpeaker 类模块只涉及固件使用条款（ReSpeaker 固件语义：16k6ch / 48k2ch、v2.1.0），且**它们都不输出「每人一轨」⇒ §1 的身份绑定与 TSE 工作量一分不省**。
10. ⚠ **更正一处书目**：`VoiceFilter-Lite` 是 **Interspeech 2020, pp. 2677–2681**（官方页 BibTeX `year=2020`），不是 2022；并且**该论文全文 0 次出现 MACs/GFLOP/RTF，未给任何设备实测**——「论文里有手机端 RTF」这个前提**不存在**，不得补造。

---

## 11. 对既有文档的回改清单（R11–R20，接选型文档 §6 的 R1–R10）

| # | 位置 | 现状 | 应改为 | 依据 |
|---|---|---|---|---|
| R11 | 选型文档 §0 表「语音分离 / TSE」行 + 「最重要的一句」 | 「**不上模型**，靠 4×PDM 阵列」；「阵列比任何 TSE 便宜两三个数量级」 | 改为「**双前端**：阵列（流级）+ 甲档自训 TSE（话语级），默认 A2，甲档模型待自训」；「数量级」那句删除，改为「同一量级、竞争同一张预算表」 | §5.2/§6.1 |
| R12 | 选型文档 §3.3.1「算不到」 | 以 SepFormer 238 GFLOPs 否掉整类 | 保留 Transformer/Mamba 出局，但补「甲档 ≤2 G MAC/音频秒 且跑 CPU ⇒ 算得到」 | §6.1/§6.2 |
| R13 | 选型文档 §3.3.2「长期关闭 ⇒ LeakageGate 空转」 | 排期降级 | **不降级**：M1/A1 要它；改为「按 `descriptor.kind` 分派两套实现，A2 用 `BeamCrosstalkGate`」 | §4 |
| R14 | 选型文档 §3.3.3「阵列是正解」 | 单条路线 | 保留但加 **M−1 零陷**、**λ/2 与 2.6 kHz 混叠**、**AliMeeting 负面结果**、**AEC3 下混否决** 四条上限 | §5.3/§5.5/§5.6 |
| R15 | 设计文档 §2 类清单 `IEvidenceProbes` | 「单通道时 `SpatialEvidenceProbe` 返回 unavailable」 | 补：返回 `unavailable` 时计数的**权重表**同时切换（§3 表），`evidence_votes_for_multi` 从 1 升到 2、新增 `cluster_gap_min_single` | §3 |
| R16 | 设计文档 §3 `ISeparator` | 只吃 bundle | 签名**不变**，但新增约束：targets 来自 `IAnchorProvider`；**禁止**在 `IFrontend` 内部调 `ISeparator`（层级倒置） | §1 |
| R17 | 设计文档 §4 `Evidence` 位图 | `SPATIAL/SPECTRAL/EMBEDDING/ANCHOR/UNAVAILABLE_SPATIAL/DEGRADED` | 新增 `IDENTITY_FROM_BEAM` / `IDENTITY_FROM_CUE` 两位（§1.2 的绑定时机差别必须可观测，否则 `explain()` 说不清「凭什么说他」） | §1.2/§4 |
| R18 | 设计文档 §5 config | 14 个旋钮 | 新增 §2 断言所需的 `frontend.kind/auto`、`beams`、`geometry_id`、`cluster_gap_min_single`、`low_quality_threshold{beam,tse}`、`overlap_duty_window_s`；`separation.device` 固定 `"cpu"`（断言 n） | §2/§4/§7.2 |
| R19 | 需求文档 G17/G18（通道/身份边界） | 只讲单通道 | 追加「轨来源三态 raw/beam/tse 的边界语义」与降级阶梯 A1/A2/M1/M2 的**产品可见承诺**（尤其 A2 同方位重叠只能给 `overlap=True` 这件事必须写进需求，不能被当成 bug） | §5.6/§7.1 |
| R20 | 声纹文档 §5.1 后端表 | 未含几何/前端字段 | 簇内求 cos 前必须校验 `geometry_id + model_id` 全等（P0-3）；不同前端的窗**不得同簇** | §2 断言 (l)(m) |

---

## 12. 未决问题（新增 Q9–Q14；Q1–Q8 见选型文档 §9）

- **Q9 阵列是板载还是外接模块？** 决定 §5.5 三条 AEC 路线选哪条；外接 DSP（XVF3800/ReSpeaker）省 CPU 与调试成本，但**不减少任何身份侧工作**，且引入固件黑盒。
- **Q10 麦间距定多少？** 现在能算出的只有物理约束：要 8 kHz 无混叠需 ≤1.07 cm（几乎不可能做成环形），所以必须接受「窄带 DOA 到 2.6 kHz + ±10° 扇区」。**这是硬件决策，软件侧无法补救。**
- **Q11 允不允许自训 TSE？**（= 选型文档 Q5 的具体化）甲档**没有任何可商用现成权重**，这是本轮最硬的一条。若不允许，单通道 AI 分离在商用口径下**不成立**，只剩 TSA-TS（同样要重训 ASR）和 M2 兜底。
- **Q12 能否重训/重导出板上的流式 zipformer？** 决定 §6.2 那条 769 参数的免费路线（TSA-TS）是否可用——这是算力上最便宜的目标说话人能力。
- **Q13 真实房间的 T60 与重叠占比是多少？** §3 的按人数重叠占比（2 人 15.8% → 4 人 49.75%）与 §6.1 档 ③ 的占空比假设都靠它校准；没有它，档 ③ 的余量是纸上的。
- **Q14 产品是否接受「同方位重叠不拆」？** A2 断言 (k) 是物理结论（AliMeeting 一手负面结果），如果 PM 把它当缺陷，就必须走 A1/M1 ⇒ 回到 Q11。

---

## 外部依据

**平台与算子（一手）**
- RKNN-Toolkit2 V2.5.0 官方文档：RK3566 支持算子集（4D Conv kernel 1–31 + BN/ReLU 融合、Depthwise、ConvTranspose、GRU/LSTM per-channel INT8 且 `batch>1` 须为 4 的倍数、pools/slice/concat/tile/expand/pad；**无 Softmax、无通用 MatMul（仅退化 `exMatMul`）、无 SDPA、`exNorm` FP16-only、`dynamic_input` 实验性、无 vanilla RNN**）；`core_mask` 仅 RK3588/3576、`async_mode` = "Not Supported yet"；`op_target` 逐算子放置；`eval_perf(perf_debug=True)` / `eval_memory()` / `accuracy_analysis()` / `remove_weight`。
- Rockchip 内核一手源码（我本会话逐字读过）：`sound/soc/rockchip/rockchip_pdm.c`（`channels_min=2/channels_max=8` @763–764、`PDM_PATH_MAX=4` @26、`case 8/6/4/2 → PDM_PATH*_EN` @431–440、`PDM_RX_CLR` "channel disorder" @236–259、kcontrols `PATH Source Select`/`HPF Cutoff` @609–614、`PDM Start Delay Ms`(20ms) @620、`PDM Filter Delay Ms` @627、`PDM PCM Clk Compensation In PPM` @676、`of_match` 仅 `"rockchip,rk3568-pdm"` @945、`rockchip,path-map` 4 cells 0..3 @957–971）；`arch/arm64/boot/dts/rockchip/rk3566-evb2-lp4x-v10-pdm-mic-array.dts`（2164 B，3 dai-links、`pdmm0_sdi0..3`、`rockchip,clk-trcm=<1>`、MCLK 12288000、`pdmdata-out-enable`/`adc-for-loopback`/`mic-in-differential`）。
- `rknn_model_zoo` v2.5.0 RK3566/3568 性能表（FP16，仅推理）：streaming zipformer **0.183**、wav2vec2_base(20s) 0.839、whisper_base(20s) 1.207、mms_tts 0.311、yamnet 0.011。
- KICKPI K11C 手册（RK3566 4×A55@1.8 GHz、Mali-G52、1 TOPS INT8、LPDDR4 2/4 GB、1.5 W、0–80 ℃、30-pin PDM_SDI0..3 + I2S1）。

**阵列与波束（一手）**
- Espressif 音频文档（嵌入式实测）：Capon/MVDR DOA **0.65 ms / 8 ms 帧**（31 bins 1.5–4.5 kHz，10° 网格，RTF 0.08 / 8.1% CPU）；GSC **1.83 ms / 8 ms 帧**（RTF 0.23 / 22.9% CPU），SNR **+12 dB**，收敛 ≈1 s；「DOA 与 BF 必须使用同一套麦克风坐标数组」。
- SRP-PHAT+DNN **8.59 ms/帧**（RPi4 / Cortex-A72）；TD-SRP / LC-SRP / LC-SRP-Edge 每源 **45.49 / 33.13 / 21.97 MFLOPS 每秒音频**。
- WebRTC AEC3：多通道 capture **下混**、10 ms 块、32k/48k；ESP32-S3 AEC ≤2 麦、2.29 ms/32 ms = 7.2%。DMIC 群延迟失配 **18–115 ns**、灵敏度 **±1–3 dB**。
- arXiv 2312.10979（3S-TSE，ICASSP 2024）：TS-DOA 0.037 M/0.038 G → GSC → ICRN 0.190 M/1.000 G；STOI 0.620 → 0.713 → 0.793（**+17.3%**）；T60 0.2→0.7 s 退化。
- arXiv 2605.18442（阵列失配退化）、2611.00894（几何感知 **+5.1 dB SI-SDRi**，跨阵列差距 <0.6 dB）、2610.29778（导向矢量条件数）、2211.02420（方向条件化循环非线性滤波，人数可变）、**2403.06856**（多通道 0/1/>1 说话人分类，AMI/AliMeeting/CHiME5）。
- **AliMeeting / M2MeT** 官方论文 arXiv **2110.07393v3**（Table 2 / Table 3 与 beamformer 那句原文，**我逐字核过**）：重叠占比 OR 按说话人数 **2 人 14.65%、3 人 32.43%、4 人 59.00%**（train，会话数 71/15/126），eval **15.80 / 27.21 / 49.75%**（3/1/4 场），混合 2,3,4 人 **42.27%（train）/ 34.20%（eval）**；「beamformer will suppress the voice of the secondary speaker … the speaker diarization performance of the overlap segments is **not improved**」；Eval-Ali-far → Ali-far-bf DER@0.25s **15.24 → 15.46%**（0-collar 24.52 → 24.67%；分档 2 人 4.84→4.96、3 人 10.90→10.70、4 人 23.18→23.40）。

**单通道分离 / TSE（一手）**
- **TF-MLPNet** arXiv 2508.03047（Clarity 2025，UW；摘要、Table 1、Table 3 我已逐字核过）：TSE **509 K** / BSS 493 K；**GAP9 eMRAM 约束 ⇒ 模型 ≤1.5 MB**；10 ms output window + 6 ms hop ⇒ **10 ms 算法延迟**（一手原句）；GAP9@370 MHz **3.6 ms / 6 ms chunk**（TF-GridNet 同条件 23.5 ms ⇒ 不实时）；d-vector + FiLM（encoder 之后）；**移除 self-attention、移除 LayerNorm、GELU→ReLU**（一手原句）；量化阶梯（Table 3，SI-SDRi / 体积 / 运行时 / 功耗）：FP32 **14.12 dB / 1926 kB** → 纯 INT8 **10.21 dB / 481 kB / 3.6 ms / 54.9 mW** → +MixLSTM 11.22 → +FPConv 12.57 → +KD 13.07 → +MixMLP **13.52 dB / 483 kB / 5.6 ms / 80.1 mW** → +FullMLP 13.65 / 483 / 6.5 ms；时间轴为 **conv-batched LSTM**（一手：batch=1 下把各频点的 LSTM 并行化，等价于循环网络单步推理）；论文页 **CC BY 4.0**，训练数据 LibriSpeech（CC BY-NC）；**无公开权重**。
- **E3Net** = 「**Fast real-time Personalized Speech Enhancement: End-to-End Enhancement Network (E3Net) and Knowledge Distillation**」Interspeech 2022（ISCA Archive `thakker22_interspeech`，**条目存在已我本人核验**；作者 Manthan Thakker, Sefik Emre Eskimez, Takuya Yoshioka, Huaming Wang），pp.992–995：student **4.50 M** / N=4 6.61 M / teacher 10.85 M；**单线程 Xeon W-2133 CPU RTF 0.036 / 0.065 / 0.122**（pDCCRN 0.195）；20/10 ms 因果；**无权重**（代理回报：论文内 `released|available|open source` 0 命中）。
- **VoiceFilter-Lite** arXiv 2009.04323 = **Proc. Interspeech 2020, pp.2677–2681**：3×uni-LSTM×512/256 + 2×64 FF + FC mask；频域-only 卷积；int8 **6.8 / 5.8 / 2.2 MB**；非对称抑制损失、`w∈[0.3,1.0]`；**全文无 MACs/GFLOP/RTF/设备实测**；官方页无代码无权重。
- **SpeakerBeam-SS** arXiv 2407.01857（Interspeech 2024, pp.5033–5037, NTT）：**7.93 M**，**RTF 0.36 / 20 ms**（EPYC 7502P 单核 C++ 逐帧）；同表朴素因果 Conv-TasNet-TSE **RTF 1.67**；**arXiv 页 license 字段 CC BY-NC-ND 4.0**；第三方复现 `OpenSpeakerBeam-SS`（**MIT, © 2025 Yasushi Sakita**，README 明文可商用）。
- **TargetVoice** Interspeech 2025, pp.3535–3536：一手 **6 G MACs / 12 MB**（+10 MB speaker encoder）、**10 ms** 处理延迟、无全局 LN 无 deconv；**无参数量、无 RTF、无设备、无权重**；含 3× TF-GridNet self-attention ⇒ 出局。
- **Conv-TasNet** arXiv 1809.07454（TASLP 2019）：Table IV **5.1 M**；Table VIII TPF **0.4 ms**（cLN，因果）vs LSTM-TasNet 4.3 ms。
- **SpEx+**：官方 config（L=20,N=256,X=8,R=4,B=256,H=512,P=3,101 spk）⇒ 推算 11.14 M / **7.59 GMAC 每音频秒**；`causal: 0` + `gLN`；ckpt `last_best_checkpoint.pt` **134,255,410 B**（HF API 一手字节），tag `license:apache-2.0`；`clearvoice` 仅非因果 SpEx+ 一条音频 TSE 路线。
- **SkiM** arXiv 2201.10800（ICASSP 2022, pp.681–685）：较 DPRNN 省 **75%**；online，「**<1 ms latency**、17.1 dB」。
- **Fast-ULCNet** arXiv 2601.14925（B&O）：0.338/0.685 M；**1.691/2.057 MMAC 每帧**；32/16 ms + 512-FFT；**RTF 0.927 (Cortex-A53) / 0.976 (RPi 3B+)**，0.604/0.657（Fast 版），单线程 10,000 次均值。
- **TSA-TS** arXiv 2506.20288（CC BY-4.0）：overlap 头 **769 参数**，FiLM 注入冻结流式 SI ASR，「negligible cost」。
- 数据集许可一手页面：OpenSLR **33 / 18**（`Apache License v.2.0`）、**119**（`CC BY-SA 4.0`）、**68**（`CC BY-NC-ND 4.0`）；ClearerVoice-Studio `LICENSE` 11,357 B / 201 行纯 Apache-2.0、`README.md` 9,796 B（license|private|commercial 0 命中）。
- 相关评测/领域：MISP 2023（arXiv 2309.08348）、Clarity CEC2（arXiv 2302.07928）、REAL-TSE（arXiv 2607.15198）。

---

## 存疑（不装懂）

1. **本文零条 K11C 实测**。所有 RTF 都是 x86/ESP32/GAP9/RPi/A53 口径**外推**，唯一芯片内一手数字只有 RK3566/3568 的 zipformer 0.183 等 5 项。
2. **A55 单核吞吐两个口径差 100×**（§6.3）。若板端只能走通用 CPU 后端，档 ② 不成立、整份 M1/A1 作废 ⇒ **M14 是本文最高优先实测项**。
3. TF-MLPNet / E3Net / Conv-TasNet 的**每音频秒算力是我逐层推算**（论文均不给 MACs），虽有各自一手 RTF/TPF 反证自洽，但**不能当采购依据**。
4. VoiceFilter-Lite 的**参数量与算力论文未给**；本文只引用其一手体积与结构描述，LSTM×512 的 MACs 未推。
5. SpEx+ 的 11.14 M / 7.59 GMAC 为推算，二手「22.24 M / 19.66 GMACs」**未采信**；SpEx(v1)、L-SpEx(2202.09995)、rTNN、X-TSE **本轮未完成一手拆解，不填任何数字**。
6. 「Borra et al. 低资源实时分离 / TC-RNN」在 arXiv 与 **Interspeech 2022 官方目录（882,135 B）逐字 grep `Borra`/`Musso`/`Germain` = 0**（已阳性对照）⇒ 该文不可检索，本文未引用其任何数字。
7. Wavesplit：参数量/MACs/流式性/权重**均未一手确证**，官方仓库 HTTP 404 ⇒ **不作为候选**。
8. 阵列的 31 bins / 10° 网格是 **ESP32 侧实现**的规格，移植到 A55 后网格与频带选择会改变耗时曲线；§5.2 那两行只能当量级参考。
9. `ClearerVoice` model card 正文的 "private data" 措辞**仍未逐字核验**（抓取 302/超时/429）；**AISHELL-1 正文「commercial usages」原句**也仍未逐字抓取（本轮只核了 License 字段）。
10. 覆盖缺口：DBLP（反爬 Anubis）、Semantic Scholar（HTTP 429）、IEEE Xplore（未尝试）、Sony CSL 东京站 publications（未尝试）。
11. **产品语义待定**：M1（单通道 TSE）在同一 bundle 上产生 K 条子轨后，ASR 要跑 K 遍 ⇒ 端到端延迟与 NPU 时间片冲突（M15），设计文档 `multi_budget_ms = 1200` 是否够，**必须先有 M15 数字再谈**。
12. **本轮我亲自回原文逐字核过的条目**（其余均为检索代理回报，见 13）：arXiv **2508.03047** TF-MLPNet 的标题/摘要/Fig.1/Table 1/Table 3（509 K、493 K、10 ms 算法延迟、3.6 ms 与 5.6 ms 运行时、1926→481→483 kB、14.12→10.21→13.52 dB、去 attention 去 LN、d-vector+FiLM、LibriSpeech、CC BY 4.0、无权重）；arXiv **2110.07393v3** AliMeeting 的 Table 2（OR 14.65/32.43/59.00 与 15.80/27.21/49.75，**按 2/3/4 人**，混合 42.27/34.20%）与 Table 3（DER 15.24→15.46 等）及那句 beamformer 原文；arXiv **2009.04323 / 2407.01857 / 2601.14925 / 2506.20288 / 2312.10979 / 2403.06856** 的标题与摘要；ISCA Archive 上 `thakker22_interspeech` 条目（E3Net, Interspeech 2022, Thakker/Eskimez/Yoshioka/Wang）；以及上一轮的 RKNN V2.5.0 算子表与 Rockchip `rockchip_pdm.c` + `rk3566-evb2-lp4x-v10-pdm-mic-array.dts`。
13. **仍属「代理回报、我未复核表格原值」的承重数字**——出厂决策前必须逐条回原文再核：E3Net 的 **RTF 0.036 / 4.50 M**（我只核到论文存在与作者/会议，表值未复核）、SpeakerBeam-SS 的 **RTF 0.36 vs 1.67** 与 arXiv 页 `CC BY-NC-ND`、VoiceFilter-Lite 的 **2.2 / 5.8 / 6.8 MB** 与「全文无 RTF」的 grep 结论、TargetVoice 的 **6 G MACs / 12 MB / 10 ms**、Espressif 的 **0.65 ms / 1.83 ms / +12 dB**、Fast-ULCNet 的 **RTF 0.927 @ Cortex-A53**、OpenSLR **33/18/119/68** 四页的 License 字段原文、ClearerVoice `LICENSE` 的 11,357 B / 201 行。另：`export.arxiv.org` 的 `id_list` 接口对 2508.03047 返回 0 条、而检索接口返回该条 ⇒ **arXiv id_list 偶发不可靠，不能用它判「查无此物」**（这条方法论对上一轮的否证式结论同样适用，需回检）。
14. **E3Net 的任务名要写准**：其标题是一手「Fast Real-time **Personalized Speech Enhancement**」⇒ 它是 **PSE（人声提取 + 降噪）**，不是纯 TSE。对我们**更有利**（远场噪声本来就要处理），但也意味着它的算力/指标含增强成分，与纯 TSE 的 TF-MLPNet/SpeakerBeam-SS **不完全可比**，§6.1 表里的档位并列是近似。
15. **本轮由我复核后已修正的两处代理口径**：① AliMeeting 的 14.65/32.43/59.00% 是**按说话人数 2/3/4 人**，不是「会议规模 2/4/8+」（这个错误会把档 ③ 的节省算高 3–5 倍，已改 §3/§6.1）；② arXiv **2403.06856** 的三态并发说话人检测**本身就是 Transformer 模型**，不能引成「不需要模型」（已改 §3）。
