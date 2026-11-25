# 多人对话链路 v2 —— 数人 / 声纹驱动提取 / 残差开放集（重设计，清空重来）

> 版本 2026-11-23。**本文是一次全新的设计**：不从旧文档的编号与结论出发，接口、参数、断言全部在本文件内自洽定义。
> 旧文档（`multi_speaker_pipeline_design.md`、`voiceprint_pipeline_design.md` 已在本仓库；
> `dual_frontend_audio_architecture.md`、`embedded_model_selection.md`、`count_then_extract_pipeline.md`
> 为本地分析稿，未随本次提交推送）**未被删除**，它们关于平台事实与许可事实的取证仍作为本文附录引用；
> 凡结论与本文冲突处，**以本文为准**。删除旧文档需要单独授权，本文不擅自执行。
>
> 设计输入（产品提出的链路形态，原样接受为骨架）：
> 有麦阵 → 前端算法数人 → 声纹驱动目标说话人提取 → 残差开放集聚类 → 未知人注入临时声纹库 → 会话结束删除 → ASR；
> 无麦阵 → 已知声纹目标提取 → 残差聚类 → ASR。

---

## 0. 一页看懂

```
   物理麦克风 (M 路 或 1 路)
        │
   [L0 Frontend]  DOA 峰 → MVDR/GSC 波束          单通道则直通
        │            产出 N 条「空间干净」连续轨：beam:35°, beam:120°, …
        ▼
   VAD / 端点 / 打包 ──────────────────────────► TalkerBundle（一条话语，可含 M 轨切片）
        │
   [L1 Presence]  每条轨并行出两个**独立**数人器，融合成**区间**与**候选集合**
        │           n_id  = 声纹逐帧活动并发峰值（能指名的人数）
        │           n_sp  = 轨内结构并发数（阵列为方位峰数；单通道为谱/双F0弱证据）
        │           n_low = n_id_matched        n_high = clamp(max(n_id, n_sp) + 1)
        ▼
   [L2 Extraction]  递归目标提取，路数 = n_high
        │           cue ∈ (已知 ∪ 已验证临时) 按活动分数排序
        │           无人可取 → 从残差聚出候选 → 反身验证 → 过则入临时库，当轮即成为 cue
        │           停止依据 = 残差状态机 {EMPTY | SINGLE | MIXED}，不是「提够了」
        ▼
   [L3 Sink]  每条通过质量门的轨 → 串行过 NPU 跑 ASR
        │      Activity / 身份 / overlap 标记 / explain 一并导出
        ▼
   MultiTalkVerdict
        │
   会话结束 → [L1/L2 临时层] reclaim：向量出内存、未 merge 自动回滚
```

五句话结论：

1. **人数不是标量，是区间** `[n_low, n_high]`，并且同时给出一个**候选集合**。这样"数人"再错也不会短路下游——它只会多花或少花一路提取，不会让"三个人同时说话"退化成"一个人"。
2. **数人的主判据必须是声纹并发度 `n_id`，不是方位峰数 `n_sp`。** 同方位两个人在物理上就是一个峰，这是阵列的天花板；能指名的人在场，才是可行动的信息。
3. **残差不是"剩下那个人"，它有自己的状态机。** 用一次反身提取的能量收敛来判"残差里还剩几个人"，这是全链路唯一能区分"一个干净陌生人"和"两个人混着"的可观测手段。
4. **临时身份是可用的，但必须带 `verified` 位**，未验证的不许当 cue、不许参与指代稳定化、不许 merge。
5. **可行性上，阵列那条腿今天就能建、且许可干净；卡点在权重** —— 没有可商用、可下载、中文验证过的声纹驱动提取模型，必须自训；板上 CPU 算力是本文最大的未定量，用一个实测项裁决，不给纸面结论。

---

## 1. 设计公理（把硬事实变成设计约束，而不是事后否决）

| 编号 | 公理 | 对架构的直接后果 |
|---|---|---|
| AX-1 | M 个麦克风最多造 M−1 个空间零陷；16 kHz 下 λ/2 = 1.07 cm，66 mm 麦环约到 2.6 kHz 以上即空间混叠 ⇒ 窄带 DOA 只能当 ±10° 扇区 | `n_sp` 天生是**下界**；L1 不许把 `n_sp` 当人数答案（§3.3） |
| AX-2 | 波束成形对重叠语音无改善，一手结论「beamformer will suppress the voice of the secondary speaker … not improved」 | 同一 beam 内的多人**只能靠 L2 的模型提取**解决 |
| AX-3 | RK3566：NPU 单串行引擎 ⇒ 同一时刻只有一个模型在 NPU；算子上无 Softmax、无通用 MatMul、无 SDPA、LayerNorm 仅 FP16，但 **GRU/LSTM 原生** | L2 的分离器结构受限（§4.2）；L3 的多轨 ASR 只能时分复用（§7） |
| AX-4 | 不存在「已混合好的中文多人重叠语音 + 商用许可」，唯一可行路线是可商用干净中文语料在线自混 | L2 权重**只能自训**（§9.4）；出厂默认关闭 L2 |
| AX-5 | 混合语音的说话人向量是「复合音色」，它在整段话语里同样稳定 | 残差注册必须过验证趟；光看稳定性会误判（§5.2） |
| AX-6 | 单通道、全重叠下，精确说话人数目在学界仍是开放难题；重叠越多 diarization 越退化 | 对外承诺只能是区间与 `{SINGLE, MULTI, UNCERTAIN}`（§9.6） |

---

## 2. 分层与接口

包名 `com/robot/talker/`（与 `com/robot/segment`、`com/robot/voiceprint` 同层）。

### 2.1 类清单

| 组件 | 接口 | 职责 | 一期是否必做 |
|---|---|---|---|
| `TalkerPipeline` | — | 门面：编排 + 路由 + `explain()` + `stats()` | ✅ |
| `IFrontend` | `descriptor() / open() / push() / poll() / status() / close()` | 把物理麦变成 N 条连续轨；VAD 之前 | ✅ |
| `IPresenceEstimator` | `estimate(bundle, cues) -> Presence` | **唯一数人出口**，出区间与候选集合 | ✅ |
| `IIdentityActivity` | `frame_activity(track, cues) -> ScoreMatrix` | 逐帧 K 路声纹活动（TS-VAD 式），给 `n_id` | ⚠ 需自训小头 |
| `IStructureProbe` | `structure(track) -> (n_sp, why)` | 阵列峰数 / 单通道谱与双 F0 弱证据 | ✅ 阵列；单通道仅佐证 |
| `ICueProvider` | `cues(scope) -> List[Cue]` | 已知声纹 + 本会话已验证临时声纹；只读 | ✅ |
| `ISeparator` | `extract(mixture, cue) -> Track` | 声纹驱动目标提取，产出波形 | ❌ 默认关（AX-4） |
| `IResidualProbe` | `probe(residual, cue_provider) -> ResidualState` | 残差状态机 + 验证趟 | 随 L2 |
| `IOpenSetProposer` | `propose(residual) -> Candidate` | 残差聚类出未注册者候选 | ✅（无新权重） |
| `ITemporaryRegistry` | `create/verify/merge/reclaim/dump` | 临时声纹生命周期与会话回收 | ✅ |
| `IQualityGate` | `admit(track) -> Quality` | 轨质量与泄漏判定 | ✅ |
| `ITalkerAsr` | `recognize(samples, sr) -> AsrPiece` | 单路无状态识别，串行上 NPU | ✅ |
| `TalkerMetrics` | — | 区间命中率、空跑率、污染率、队列等待 | ✅ |

**关键取舍：`IPresenceEstimator` 与 `ISeparator` 之间没有"开关"关系。** Presence 出的是路数与配方；要不要跑 L2 只由「候选集合非空且该轨有活动」决定。这一条写成 INV-02，是整份设计里唯一用来防"数人漏报导致整条链路退化"的机制。

### 2.2 核心 DTO

```python
@dataclass(frozen=True)
class Cue:
    speaker_id: str            # "spk_xxx" | "tmp_<sess>_<seq>"
    vector: np.ndarray         # 192-d，与身份库同一嵌入空间、同一 model_id
    origin: str                # "known" | "temporary_verified"
    verified: bool             # False 时禁止作为 cue（见 INV-05）

@dataclass(frozen=True)
class Presence:
    n_low: int                 # 可指名的在场人数（保守下界）
    n_high: int                # 建议提取路数（含 1 个未知名额，截到上限）
    candidates: List["CueScore"]   # 按活动分数排序，长度 ≥ n_high 或候选耗尽
    mode: str                  # "single" | "sequential" | "simultaneous"
    overlap_ratio: float
    evidence: IntFlag          # IDENTITY | STRUCTURE | SPECTRAL | ANCHOR
    def says_alone(self) -> bool: return self.n_high <= 1 and self.mode == "single"

@dataclass(frozen=True)
class Track:
    speaker_id: Optional[str]; identity_kind: str   # KNOWN / TEMPORARY / NONE
    samples: np.ndarray; cue_used: Optional[str]
    quality: float; activity: "Activity"; leaked: bool
    from_state: str            # "beam" | "raw" | "tse"
    discarded_by: Optional[str]

@dataclass
class ResidualState:
    kind: str                  # "empty" | "single" | "mixed"
    rms_ratio: float           # 残差 / 原输入
    verify: Optional["VerifyEvidence"]   # 验证趟的三条读数
    note: str
```

---

## 3. 数人：出区间，不出答案

### 3.1 两个独立估计器

* **`n_id`（身份并发度）**：对该轨的每一帧，用 `IIdentityActivity` 对全部 cue 出一个活动分数；`n_id(t)` = 阈值以上的路数；`n_id` = 滑窗并发峰值。它对"同时开始同时结束"完全免疫，因为它问的是"这些人在不在"，不依赖任何一段音频是纯的。分数矩阵同时就是活动线与 overlap 的来源（INV-06：三处必须同源，不许跑第二套 diarization）。
* **`n_sp`（结构并发数）**：阵列 = 该 utterance 内的有效方位峰数（峰间隔 ≥ `n_doa_min_sep_deg`、旁瓣抑制达标、零陷深度达标才算一个峰）；单通道 = 谱结构证据（谐波堆数量 / 双 F0 同时成立帧占比），一手多 F0 方法的实验范围只到 2 人，所以它只能当**弱证据位**。

### 3.2 融合成区间

```
n_id_matched = 活动分数 ≥ activity_threshold 且持续 ≥ activity_min_ms 的 cue 数
n_sp         = 结构并发数（阵列可靠；单通道记为 None 或 1，除非双 F0 帧占比 ≥ spectral_ratio_min）
未知预留     = 1（只要 n_sp 或 n_id 提示有重叠，就给一个"陌生人"名额）

n_low  = n_id_matched
n_high = clamp( max(n_id_matched, n_sp or 1) + reserved_unknown, 1, max_paths )
```

`reserved_unknown` 不是拍脑袋：AX-4/AX-6 说陌生人无法被身份并发度看见，如果路数只按 `n_id` 给，未注册者永远不会出现在任何轨里。多留一路的代价是一路提取算力，少留一路的代价是"那个人彻底消失"。

### 3.3 真值表（`estimate()` 的全部逻辑）

| `n_id` | `n_sp` | 前端 | n_low | n_high | mode | 处置 |
|---|---|---|---|---|---|---|
| 0 | 0 | any | 0 | 1 | single | 预门控已拦，不进 L2 |
| 1 | 1 | any | 1 | 1 | single | **直通单人链路**（不提取，只 ASR）——这是最省的一档 |
| 1 | ≥2 | array | 1 | 2 | simultaneous | 有一个可指名者 + 一个陌生者；陌生者走 §5 残差 |
| ≥2 | 1 | array | `n_id` | `n_id+1` | simultaneous | **同方位多人**：阵列看不见，靠 `n_id` 拆，这正是主判据换人的理由 |
| ≥2 | ≥2 | any | `n_id` | `n_id+1` | simultaneous | 完整多人 |
| 0 | ≥2 | any | 0 | 2 | simultaneous | 全是陌生人 ⇒ 只能给轨，不给身份（INV-04） |
| 0 | 1 | mono | 0 | 1 | single | **判 UNCERTAIN**，不判 single：无法排除"1 个已注册 + 1 个陌生人" |
| 1 | 1 | any，但 `n_id` 分数带内抖动 ≥2 | 1 | 2 | simultaneous | 分数落在阈值附近时**向上取**（漏拆的代价高于多拆） |

三条规则化约定：

* **INV-01** 冲突时禁止取 `min`。`n_sp` 与 `n_id` 不一致 ⇒ 取较大者，`mode` 判 `simultaneous`。
* **INV-02** Presence 不产生布尔开关。`ISeparator` 是否被调用只取决于 `candidates` 非空 + 该轨有活动 + `separation_enabled`。
* **INV-03** `n_low == 0 且 n_high == 1` 之外的一切情形，`explain()` 必须能说出"为什么是这几路"。

---

## 4. 声纹驱动提取

### 4.1 cue 规则

1. **同一嵌入空间**：cue 必须是身份库那个后端产出的向量（192 维，`model_id` 一致），另训一套 d-vector 会让活动阈值、锚点打分、泄漏判定三处门限同时失效（AX-5）。
2. **冻结**：cue 编码器不参与分离器联合训练，否则声纹每换一版就要重训分离器。注入方式取 **FiLM(scale/shift)**。
3. **顺序**：`candidates` 按 `活动分数 × 时长 × (origin=='known' ? 1 : 0.8)` 排序；已知优先，验证过的临时其次，未验证的临时**根本不进列表**（INV-05）。
4. **提取的输入是"当前残差"，不是原始混合**：每轮减去已接受的轨，这样第 2、3 路面对的信噪条件比一次性三路盲提要好，也让 `IResidualProbe` 的能量收敛判据成立。

### 4.2 结构与算子（受 AX-3 约束）

图形 = 因果 1-D 卷积编码器（定长 20 ms 帧 / 10 ms hop）→ 时间轴 **LSTM/GRU**（RKNN 原生，batch=1 流式）＋ 频率向 Depthwise + 1×1 pointwise → 全连接一律写成 1×1 Conv → 因果膨胀卷积 → FiLM 注入 cue → ConvTranspose1d + Sigmoid 掩码；STFT/iSTFT 出图到 CPU；**去 LayerNorm**（或 cgLN）；无 Softmax、无注意力。所有隐状态（LSTM hidden、膨胀缓冲、cgLN 累积）显式作为图的输入/输出张量。

形状母本取一手核验过的轻量 TF 域 TSE：509 K 参数、10 ms 算法延迟、无自注意力无 LayerNorm、d-vector+FiLM、int8 约 0.48 MB。同一来源还给出本文最重要的工程告诫：FP32 14.12 dB → **朴素 INT8 10.21 dB（掉 3.9 dB）**，靠混合精度 + 蒸馏才恢复到 13.52 dB。⇒ **量化是训练目标，不是导出选项**；验收必须跑 fp32/int8/混合精度三档。

人数维度必须进训练配方：主流公开集以 2-talker 混合为主（这条是我的判断，需 V-05 分档验证），因此 ① 仿真按 2/3/4-talker 分层采样，② 排列用人数依赖的 target array 而不枚举 K!（一手：过分离要求输出源数取最大人数两倍，且错判人数是已知失效来源；PIT/uPIT 枚举排列在人数增加时不可行），③ 指标按人数分档报，禁止出一个混合平均。

### 4.3 权重来源（本文明确更正旧稿）

一手读过 `wenet-e2e/wesep` README（2026-11-06）：**master 不提供预训练权重**（官方模型与自动下载、本地 CLI 均 coming soon，ONNX/TorchScript/C++ runtime 待更新，旧 checkpoint 在 `wesep_2024` 分支；Apache-2.0 但排除 `THIRD_PARTY_NOTICES.md` 列出的第三方组件）。它的正确定位是**自训工具与配方**，其 recipe 覆盖 speaker / spatial / speaker+spatial / visual / textual 五类 cue、骨干含 BSRNN / SpEx+ / DPCCN / TF-GridNet / NBC2 —— 恰好与本设计的 L0 双前端和 L1 cue 融合对得上，可直接当训练底座。

### 4.4 递归主循环

```python
def run(bundle, presence, frontend, sep, registry, gates, asr, cfg):
    residual = bundle.track            # 阵列：选定待拆的那条 beam；单通道：raw 轨
    accepted, notes = [], []
    cands = presence.candidates        # 已按 §4.1 排序，含 verified 过滤

    for path in range(presence.n_high):
        cue = cands.pop_if_available()
        if cue is None:
            cand = proposer.propose(residual)                 # 残差聚类出陌生人候选
            if cand is None: break
            state = residual_probe.probe(residual, cue=cand)  # ★ 验证趟，见 §5.2
            if state.kind != "single":
                notes.append(f"residual_{state.kind}")        # 不建身份，只保留文本
                break
            cue = registry.create(cand, verified=True)         # 入临时库，当轮即用
        tr = sep.extract(residual, cue.vector)
        q  = quality_gate.admit(tr, residual)                 # 质量 + 泄漏
        if not q.ok:
            notes.append(q.reason); continue
        accepted.append(tr)
        residual = subtract(residual, tr)
        if residual_probe.is_empty(residual): break            # 提前收敛
    return emit(accepted, residual, presence, notes), asr_serial(accepted, cfg)
```

`asr_serial` 与预算：整轮受 `multi_budget_ms` 约束，验证趟占一次前向，因此 `verify_mode` 提供 `per_step`（默认，稳）与 `once_at_end`（省，用于算力紧张时）两档，取舍由 V-01 裁决。

---

## 5. 残差与开放集

### 5.1 残差状态机

| 状态 | 判据 | 处置 |
|---|---|---|
| **EMPTY** | `rms(residual) / rms(input) < empty_ratio`，且对所有 cue 的活动分数低于阈值 | 丢弃，不建身份 |
| **SINGLE** | 存在一条独立活动线（持续 ≥ `temp_min_ms`），且 §5.2 三条读数全过 | 建 `verified=True` 临时声纹；下一轮它自动成为 cue |
| **MIXED** | 仍含 ≥2 条活动线，或验证趟读数不过 | **只出文本 + `overlap=true`，禁止建身份**，记 `residual_mixed:<估计数>` |

### 5.2 验证趟（本文的核心机制，不是补丁）

把候选向量 `v` 反过来当 cue，对残差再提一次，读三条数：

```
cos(embed(extracted), v)          ≥ verify_cos        # 抽出来的确实是他
cos(embed(residual_after), v)     <  anchor_threshold  # 抽完以后他不在残差里了
rms(residual_after) / rms(residual) ≤ drop_ratio       # 能量确实降了
```

理由（对应 AX-5）：如果残差真是"一个人的声音"，用它的向量就能把它抽走，三条同时成立；如果残差是 B+C 的混合，`v` 是复合音色，那么要么抽不出东西（第一条不过），要么"抽完"后残差里那两个人还在（第二、三条不过）。**这是唯一能区分这两种情况的、不需要标注的可观测检验。** 稳定性检验（窗间 cos 高）只能作必要条件——混合语音在整段话语里同样稳定，这正是"假第三人"的来源。

### 5.3 为什么必须这么严（污染代价）

复合向量一旦进 cue 池，会产生三个互相放大的后果：① 它对"任意两人同时说话"的帧都给高分，把别人的活动线抢走；② 下一轮以它为条件，分离器被要求提取一个不存在的人，输出通常是最响那位，于是真正的 B 被记到 `tmp_*` 名下；③ 它在会话内出现在 merge 候选里，人工确认时看着像真的（因为它稳定），污染就固化。所以 **INV-05**：`verified=False` 的临时记录只能用于"这里可能还有个人"的提示与文本归属，**禁入 cue 列表、禁入 merge 候选、禁用于指代稳定化**。

### 5.4 卫生门（沿用产品既有约束，重新编号）

建任何临时声纹前，逐条过：非 TTS 回声 / 非机器人外放（回声与外放场景**一律禁止**由残差建身份）/ 时长 ≥ `temp_min_ms` / 无截断与可疑标记 / `dedup_key` 未出现 / 未超 `temp_max_per_session` / `temp_enabled`。任一条不过即拒，并把拒绝原因写进 `explain()`。

---

## 6. 临时声纹生命周期与会话回收

```
       create(cand, verified=True)
(无) ─────────────────────────────► TEMP ──touch()──┐
              ▲                     │  │            │
              │ 验证趟过            │  │ merge(人工) │ TTL
              │                     ▼  ▼            ▼
              │                  reject  MERGED   RECLAIMED
              │                            │        identity_kind=NONE
              └──── 会话结束 / reclaim ◄────┘        向量丢弃，不留痕
```

`tmp_id = "tmp_<session_uuid>_<seq>"`，命名空间保留 `临时:`，**只驻内存**（`temp_persist=False` 为出厂唯一形态）。

`reclaim(session)` 的五条可验证语义（每条对应一个 CI 用例）：

1. 内存向量与质心行数归零，`who_is(tmp_id)` 报未找到；
2. 检索/标签查找不再命中任何 `tmp_*`，正式库矩阵行数回到会话开始时的基线；
3. 未 merge 的指代串自动回滚，不留悬空 `speaker_id`；
4. 导出包不含任何临时记录（默认无落盘 ⇒ 无需 purge、无需密钥轮换即可自证）；
5. 审计日志保留 create/verify/merge/reclaim 四类动作，**不含向量、不含音频定位信息**。

**INV-07（容易漏的竞态）**：`reclaim` 前必须等 `pending_refs == 0`（ASR 回填、二遍补算、UI 指代串尚未固化），否则回填时 cue 已销毁，身份串漂成 `tmp_unknown`。实现形态是给临时库挂一个引用计数，回收走"先摘除检索、后排空引用、最后清内存"三步。

升级通道只有一条：`promote(tmp_id, speaker_id, consent=True)` 两步式 + 显式同意。分离器/残差来源的音频**不得**直接写入正式模板（来源不可信），merge 只改写指代、不回写模板。

---

## 7. 汇合到 ASR 与调度

* **NPU 归 ASR 独占**（AX-3）。VAD、声纹、活动分数、DOA/波束、分离器全部 CPU。`max_paths` 的天花板由 NPU 队列而非 CPU 决定：一手板端 RTF（RK3566，FP16，仅推理）streaming zipformer **0.183** ⇒ 3 轨满载 0.55、4 轨 0.73，仍 < 1。
* **串行发送顺序**：已接受轨按 `quality × 活动时长` 降序；判为 SINGLE 的残差轨最后送；`overlap=true` 的整句轨**只在没有任何轨达标时**送，避免同一段话两份文本入库。
* **活动线不另算**：由 §3.1 的分数矩阵 × 软分配导出（INV-06）。"谁在说"和"拆给谁"必须是一套证据，否则两处口径迟早漂。
* **采样率 16 kHz** 是硬前提；阵列若原生 48 kHz，重采样在前端内部完成，DOA 计算留在原生采样率上做，否则 AX-1 的混叠结论会漂。
* 时序多人（有切换点、无帧级重叠）不进本层：直接向打包侧发重切请求，按单人链路逐条走，并允许正常建临时声纹。

---

## 8. 配置与断言

```python
@dataclass
class TalkerConfig:
    sample_rate: int = 16000
    frontend: str = "auto"              # auto | array | mono
    max_paths: int = 3                  # = 产品承诺的同时说话人上限
    separation_enabled: bool = False     # AX-4：无合规权重前出厂关闭
    verify_mode: str = "per_step"        # per_step | once_at_end
    # 数人
    activity_threshold: float = 0.50     # 逐帧声纹活动分数（需 V-02 标定）
    activity_min_ms: int = 300
    spectral_ratio_min: float = 0.25     # 单通道双 F0 帧占比
    n_doa_min_sep_deg: int = 20
    reserved_unknown: int = 1
    # 残差与临时
    empty_ratio: float = 0.25
    drop_ratio: float = 0.40
    verify_cos: float = 0.60
    anchor_threshold: float = 0.45
    temp_enabled: bool = True
    temp_min_ms: int = 1500
    temp_ttl_s: int = 900
    temp_max_per_session: int = 8
    temp_persist: bool = False           # 唯一出厂形态
    # 轨质量与预算
    min_track_quality: float = 0.55
    min_track_coverage: float = 0.30
    multi_budget_ms: float = 1200.0
    single_budget_ms: float = 30.0
    license_gate: bool = True

    def validate(self) -> None: ...
```

```
INV-01  融合冲突取 max，禁止取 min；mode 取 simultaneous（宁可多拆一路，不可漏人）
INV-02  Presence 不产生开关；是否调 ISeparator 只看 candidates 非空 + 该轨有活动 + separation_enabled
INV-03  一切 n_high != 1 的情形，explain() 必须报出每路的归属理由与证据位图
INV-04  n_low == 0 时禁止输出任何身份标签（只给轨与文本）
INV-05  verified=False 的临时记录不得出现在 cue 列表、merge 候选、指代稳定化中
INV-06  活动线、overlap_ratio、n_id 必须同源（同一分数矩阵），不得存在第二套 diarization
INV-07  reclaim 前 pending_refs 必须为 0；否则先摘除检索、排空引用，再清内存
INV-08  verify_cos > anchor_threshold，否则"验证通过"与"锚点命中"语义重叠、门失效
INV-09  cue 的 model_id 必须与身份库一致，混版本直接 raise
INV-10  外放/回声场景下残差建身份一律禁止；license_gate=True 时任何 enabled 组件必须 license_verified()
INV-11  前端切换只允许发生在话语边界（切轨须重建 VAD 并核对 model_id）
```

---

## 9. 可行性评估

### 9.1 分段判定

| 段 | 判定 | 还缺什么 | 裁决手段 |
|---|---|---|---|
| L0 阵列出轨（PDM + DOA + MVDR/GSC） | ✅ **成立且许可干净**（纯自研算法，无权重） | 硬件决策；AEC 冲突三选一（WebRTC AEC3 对多通道 capture 先下混，4 麦相位过不去） | V-06/V-07 |
| L0 单通道直通 | ✅ 成立 | — | — |
| `n_sp` 结构数人 | ⚠ **只当下界** | 真实麦距/间距公差、房间混响 | V-03 |
| `n_id` 声纹并发度 | ⚠ **需自训一个小的逐帧活动头** | 带逐帧"谁在说"标签的中文数据（只能自混） | V-02 |
| L2 声纹驱动提波形 | ⚠ **需自训 + 算力未定** | 权重；板上 CPU 实测 | **V-01**、V-04 |
| L2 残差验证趟 | ✅ 逻辑成立 | 判据阈值需在真 3 人集上标定 | V-08 |
| L1/L2 临时声纹 + 会话回收 | ✅ **算法成立**（numpy + 现有声纹后端，无新权重） | 污染率验收 | V-05 |
| L3 多轨 ASR | ✅ 成立（3 轨 0.55 < 1） | 建议 4 GB SKU；16 kHz 通路 | V-09 |
| 整机商用出厂（含多人） | ❌ **当前不放行** | 声纹数据层举证 + 自训提取权重/数据授权 | INV-10 闸门 |

### 9.2 一句话版本

**阵列 + 逐帧声纹并发 + 残差临时声纹 + 多轨 ASR 这条完整形态，除了 L2 的分离器权重之外全部可以现在建**；而 L2 恰恰是"同方位重叠"与"单通道多人"的唯一解药。⇒ 结论是：**先建骨架（L0/L1/L3 + 临时声纹），把 L2 做成一个默认关闭、闸门保护的插槽**，等自训权重过验收再点亮。骨架本身已经把"3 个人同时说话"从"看不见"提升到"知道至少有两个人、能指名其中一个、能给出可行动的轨数"。

### 9.3 算力：本文最大的未定量

4×Cortex-A55 fp32 有效吞吐存在两个相差约 100 倍的口径：乐观按每核 ≈7.5 GFLOP/s 折算；悲观用一个 Cortex-A53 上轻量增强模型的 RTF 0.927 反推 ≈0.28 GFLOP/s——**注意这个 0.927 是代理读取、我未一手复核（见 §12 存疑），所以悲观口径的绝对值不可信，但"两个口径差两个数量级"这个结论本身成立**。**本文不接受任何纸面结论**：V-01（板端单核 fp32/int8 有效吞吐 + 目标模型实测）是唯一仲裁。这条不确定性直接决定 `verify_mode` 取 `per_step` 还是 `once_at_end`，也决定 `max_paths` 是否要从 3 降到 2。

### 9.4 内存

音频缓冲 `(max_paths+2) × 8000 ms × 16 × 4 B ≈ 2.5 MB` 为主项，窗向量与临时表 < 20 KB，本模块新增 ≈3 MB；甲档分离器 int8 < 1 MB；声纹模型 ≈28 MB 由声纹侧预算承担。**2 GB SKU 可行但 `max_paths` 必须降到 2**；推荐 4 GB。

### 9.5 许可（出厂闸门）

三层链条 = 代码 / 权重 / 训练数据，任一层写"仅研究用途"或查不到书面出处即不得随产品分发。本文新增一条取证结论：WeSep 代码 Apache-2.0 但**无权重可取**，`THIRD_PARTY_NOTICES.md` 排除项仍受上游非商用条款；REAL-T / REAL-TSE 数据集 CC BY-SA-4.0 且 README 明文禁止在 DEV 上训练/微调/增强 ⇒ 只能评测；打 Apache 标签但依赖不可再分发训练集的 TSE 工作是"字段干净、血统脏"的样板；论文页许可本身也可能是非商用（SpeakerBeam-SS 的 arXiv 页面为 CC BY-NC-ND 4.0）。

### 9.6 对外承诺边界

| 可承诺 | 不可承诺 |
|---|---|
| `{SINGLE, MULTI, UNCERTAIN}`、`overlap_ratio`、轨列表与质量分 | **精确人数**（除"全员已注册"外）；"就是 3 个人" |
| 已注册者的"谁在说"与活动区间 | 未注册者的稳定身份（临时身份带 `verified`，会话内即失效） |
| 异方位多人分轨 | **同方位多人分轨**（AX-1/AX-2，必须写进需求，不能被当 bug） |
| 每轨文本 + 身份 + `overlap` 标记 | 重叠帧文本的逐人正确归属（允许出，必须降级） |

---

## 10. 失效模式

| # | 失效 | 可观测信号 | 架构内处置 |
|---|---|---|---|
| 1 | 阵列把同方位 2 人合成 1 峰 | `n_sp=1, n_id≥2` | INV-01 取 `n_id+1` 路 ⇒ 不依赖 `n_sp` 也能拆 |
| 2 | 数人漏报（`n_id=1` 但场上 2 人） | `residual` 落在 MIXED | INV-02 保证 L2 仍被调用；`explain` 出 `residual_mixed` |
| 3 | 全是陌生人 | `n_low=0` | INV-04 只给轨与文本，不给身份 |
| 4 | 残差是混合却被注册 | 验证趟三条不过 | INV-05 + §5.2；拒绝并记原因 |
| 5 | 提出的人还在残差里（泄漏） | `quality_gate.leaked` | 丢轨并记 `discarded_by`，禁止建身份 |
| 6 | 无阵列 / 自检失败 / 无几何与同步 | `descriptor.kind=mono` / self_test 不过 | `n_sp=None`，仅靠 `n_id`；承诺降一档 |
| 7 | L2 未过许可或 RTF 不达标 | `separation_enabled=False` / V-01 不过 | 只跑 L0+L1+L3：阵列出轨 + 声纹活动 + 每轨 ASR（异方位多人仍可拆） |
| 8 | NPU 队列饥饿 | V-09 P95 > 300 ms | `max_paths` 降到 2，残差轨不做二遍 |
| 9 | 会话结束与 ASR 回填竞态 | `pending_refs > 0` | INV-07 三步回收 |
| 10 | 前端中途切换 | descriptor 变更 | INV-11 只在话语边界切 |
| 11 | 声纹后端换版 | `model_id` 不一致 | INV-09 直接 raise，不许静默混用 |
| 12 | 朴素 int8 掉性能 | fp32→int8 掉 ≈3.9 dB 量级先例 | 三档量化验收，QAT 进训练目标 |

---

## 11. 验收与待决策

### 11.1 验收项（本文自有编号）

| 编号 | 内容 | 通过条件 | 不过则 |
|---|---|---|---|
| **V-01** | 板端单核有效吞吐 + 甲档分离器实测（fp32/int8/混合精度） | 单趟 RTF < 0.3；int8 掉 ≤1.0 dB | `separation_enabled=False` 长期化；`verify_mode=once_at_end` |
| V-02 | `n_id` 逐帧活动头精度与算力 | 帧级 F1 ≥ 0.85（自混 3 人集）；单帧 < 0.5 ms/核 | 退回 `n_sp` 主判据并承认同方位盲区 |
| V-03 | DOA 峰数在真实房间的召回 | 2 人异方位 ≥ 90% 分成 2 峰；同方位误分可量化 | `n_doa_min_sep_deg` 重标 |
| V-04 | cue 空间一致性 | `n_id` 与身份库使用同一 `model_id` 且分数分布一致 | 全链路重算，禁止混版本 |
| V-05 | 临时声纹污染率 | 会话内因临时身份导致的活动线错抢 ≤ 5% 帧 | `temp_enabled=False` 对残差分支 |
| V-06 | 4 通道 PDM 采集与同步（帧对齐、通道一致性） | 通道间相位误差满足 DOA 扇区 ±10° | L0 退单通道 |
| V-07 | AEC 与阵列共存方案三选一落地 | 4 麦相位信息可用 | 外接 DSP 或降单通道 |
| V-08 | 验证趟三条读数判别力 | 真 3 人集上 MIXED 被拒 ≥ 90%，SINGLE 误拒 ≤ 10% | 关闭残差建身份 |
| V-09 | 多轨 ASR 队列公平性 | P95 等待 ≤ 300 ms | 砍 `max_paths` |
| V-10 | 全重叠退化用例（3 人同起同止） | 系统给出 `n_high ≥ 2` 且至少一条可指名轨；绝不静默报 SINGLE | 复核 INV-01/INV-02 是否被绕过 |

### 11.2 待决策（按阻塞程度排序）

1. **是否允许自训声纹驱动分离器**（含可商用中文重叠语料的自混授权）—— 这是 L2 能否点亮的唯一前提，也是"同方位重叠/单通道多人"能否出厂的前提。
2. **身份库所用声纹模型的训练数据举证** —— 决定 `n_id`、cue、临时声纹整条身份链能不能商用。这一条没闭环时，本文 L1 的主判据同样不能出厂，骨架只能退回"能量分段 + 每波束 ASR"。
3. 是否配 4×PDM 麦阵 / 板载还是外接 DSP / 麦间距与公差 —— 决定 `n_sp` 这个下界有多低、AEC 冲突走哪条。
4. 板上流式 ASR 能否重训或重导出 —— 若能，逐帧活动头可与 ASR 特征域合并，`n_id` 的边际算力近乎为零（有先例：重叠检测头只有 769 个训练参数、FiLM 注入冻结流式 ASR）。
5. 真实房间混响与重叠占空比 —— 校准 `max_paths`、`verify_mode` 与 `multi_budget_ms`。
6. 产品是否接受"同方位重叠不拆" —— 不接受就必须同时要到第 1 与第 3 项。
7. 临时声纹会话内能否进入身份检索候选 —— 建议：仅 `verified=True` 可入，且界面必须显示为未注册。

---

## 12. 依据分层（本文自证，便于追责）

**一手（我逐字读过原文/README/表格）**

* `github.com/wenet-e2e/wesep` README（2026-11-06）：Apache-2.0；官方预训练权重、本地 CLI、ONNX/TorchScript/C++ runtime 均为 coming soon / planned / to be updated；旧 checkpoint 在 `wesep_2024` 分支；recipe 覆盖 speaker / spatial / speaker+spatial / visual / textual 五类 cue，骨干 BSRNN / SpEx+ / DPCCN / TF-GridNet / NBC2；`THIRD_PARTY_NOTICES.md` 排除项不受 Apache 覆盖。
* arXiv 2110.07393v3（AliMeeting/M2MeT 官方论文）Table 2/3：重叠占比按说话人数 2/3/4 人 = train 14.65 / 32.43 / 59.00%、eval 15.80 / 27.21 / 49.75%；原文「beamformer will suppress the voice of the secondary speaker … the speaker diarization performance of the overlap segments is **not improved**」；far DER 15.24 → 15.46%（0-collar 24.52 → 24.67%）。
* arXiv 2508.03047：TSE 分支 509 K 参数、TF 域、10 ms 算法延迟、无自注意力无 LayerNorm、d-vector+FiLM、int8 481–483 kB；FP32 14.12 dB → 朴素 INT8 10.21 dB（−3.9），混合精度 + 蒸馏恢复到 13.52 dB，代价 3.6 → 5.6 ms、54.9 → 80.1 mW。
* arXiv 2506.20288：重叠检测头仅 769 个训练参数、FiLM 注入冻结流式 ASR、开销「negligible」；原文含「一个重叠检测模块决定系统进单/多说话人模式」「共存解码器的数量限制了系统允许的同时说话人数」。
* arXiv 2507.09510：BSRNN 主干 + WeSpeaker ResNet34 / ECAPA-TDNN 作说话人编码器；提取成功判据 SI-SDRi > 1 dB。
* arXiv 2403.02288：过分离需输出源数为最大人数的两倍；错判人数是已知失效来源。arXiv 2508.10830 §II-B2：单通道未知人数分离为独立难题；PIT/uPIT 枚举排列在人数增加时不可行；源数估计靠阈值化。arXiv 2505.10975：单说话人 ASR 级联路线仅在低重叠下好用。
* rknn_model_zoo v2.5.0 一手板端 RTF（RK3566，FP16，仅推理）：streaming zipformer 0.183、wav2vec2_base 0.839、whisper_base 1.207、mms_tts 0.311、yamnet 0.011。
* RKNN-Toolkit2 v2.5.0 算子表：无 Softmax、无通用 MatMul、无 SDPA、`exNorm` 仅 FP16、`dynamic_input` 实验性、无 vanilla RNN；**GRU/LSTM 原生支持**（batch>1 须为 4 的倍数，维度 ≤8192）；`core_mask` 仅 RK3588/3576、`async_mode` 标注 Not Supported yet。
* Espressif 官方一手每 8 ms 帧计时：DOA Capon/MVDR 0.65 ms（RTF 0.08）、GSC 1.83 ms（RTF 0.23，SNR +12 dB，收敛约 1 s）；SRP-PHAT+DNN 8.59 ms/帧（A72）。
* WebRTC AEC3 对多通道 capture 先下混、10 ms 块；KICKPI K11C = RK3566（4×A55 @1.8 GHz、1 TOPS NPU、LPDDR4 2/4 GB、1.5 W）。

**二手综述/汇编（可用，定结论前需回溯原文）**

* EEND-EDA 的 attractor 计数机制：LSTM 编解码器逐个生成 attractor 并给出存在概率，低于阈值即停 ⇒ 可处理任意人数；同一帧多个高分点即判重叠。EEND-VC 块长两难：块要够长才好出嵌入、又要够短使块内人数不超架构槽位（ScienceDirect Topics 条目转述 Horiguchi et al. 2020/2022）。
* 聚类流水线（AHC / 谱聚类）"被告知的期望人数"正是主要困难来源；每帧单标签的系统在重叠时对另一人"by construction"必错，重叠长期是 DER 最大成分之一；短轮次饿死嵌入、音色相近击穿聚类几何。
* 端到端"重叠检测 + 说话人计数"是正式题目，含从原始波形直接做的版本（Zhang/Sun/Wang/Qian, ASRU 2019）；联合"计数 + 识别 + 说话人归属"支持任意重叠人数（Kanda et al., Interspeech 2020）。
* 逐短窗同时估"人数 + 各自 F0"（约束混合高斯极大似然 + AIC）实验仅覆盖 1 与 2 人（Kameoka 等，IEICE 技术报告 2003）。
* INTERSPEECH 2026 汇编：增大重叠利于 ASR、不利于 diarization；大模型系统在 2 人尚可，随人数与重叠上升退化。

**推算 / 判断（须实测裁决）**

* 主流 TSE 训练集以 2-talker 为主 ⇒ 3-talker 属分布外。
* 混合窗向量对单个注册者 cos 被拉低、窗间 cos 反而升高 ⇒ "全重叠下聚类恒不触发"（由定义可得，拉低幅度未测）。
* 双 F0 在中文三人 + 混响下只能作弱证据位。
* A55 上甲档模型 RTF 区间宽约 100 倍 ⇒ V-01 仲裁。

**存疑（不得作为依据）**

* 某 TSE 挑战赛分支的因果 BSRNN 权重、其配置名与中文 TER 数值 —— 来自代理报告，我未能一手核验权重文件与哈希；本沙箱内 huggingface.co 不可达。
* E3Net、SpeakerBeam-SS、VoiceFilter-Lite、TargetVoice、Fast-ULCNet 的具体参数/算力/RTF 表格数值 —— 均为代理读取，未逐表复核。§9.3 悲观口径所引的 Cortex-A53 RTF 0.927 亦属此类，已在正文标注"未一手复核"。
* 任何"某中文 TSE 权重可直接下载且许可干净"的说法，目前一条都不成立。
* 取证方法教训：arXiv `id_list` 不能用来证明"不存在"（曾产生假阴性）；本沙箱内网络请求必须 `-sS -L`。

---

## 13. 实现落点与实测修正（`com/robot/talker/`）

软件骨架已按本文落成单模块：`audio / voiceprint / separate / matcher / pipeline / asr / source / synth / demo` + `test_talker.py`（24 项自检，仓库根目录 `python -m unittest com.robot.talker.test_talker -v`）。下面只写**实现阶段实测出来、与本文原稿不一致**的地方，一律以实测为准。材料：合成类语音（谐波 + 共振峰 + 音节门控）、`StatsVoiceprint` 兜底后端、x86 沙箱 —— 证明的是机制方向，**不构成板端或真实语音精度结论**。

### 13.1 「残差」的时域定义被推翻（影响 §5）

最直觉的做法是量「混合减去各轨之和」。不可用：掩码在成分维归一后 Σₖ mₖ ≡ 1，时域相减只剩 iSTFT 的固定重构误差（实测相对 RMS 0.036 ≈ −29 dB），**覆盖齐全与缺人时是同一个数**。⇒ 残差只能在谱域量，代码即 `NmfSeparator.unexplained()`。

### 13.2 谱域残差还要投到 mel 带域才有判别力（新增约束）

在 257 个线性 bin 上直接算拟合误差也不行：单列平均谱模板拟合不了谐波梳齿，残差常年 0.5 上下，缺不缺人都挤在同一个区间，判据没有意义。改成 32 个 mel 带（`audio.mel_bank`；字典、求解、残差同域，掩码再插值回细 bin 并保持 Σₖ mₖ ≡ 1）后：

| 工况 | 带域残差实测 | 同工况细 bin 残差 |
|---|---|---|
| 库覆盖齐全（n=2/3/4） | 0.17 – 0.25 | 0.49 – 0.60 |
| 少录 1 人 | 0.24 – 0.43 | 0.51 – 0.66 |

⇒ `unexplained_min` 取 0.28（贴覆盖档上沿，宁可多跑一趟盲源）。附带收益：求解规模 257×T → 32×T，5.3 s 音频单趟分离 18 ms（RTF 0.003，x86）。

### 13.3 反身验证不能拿「拟合变好」当判据（影响 §5 验证趟 / V-08）

实测：往字典里加**任意**一个语音状谱列 —— 哪怕那个人根本不在混合里 —— 都能让带域误差再降 0.00~0.05。所以「加了候选就解释得更好」在无权重后端上是恒真命题。可用的替代是**份额区间**：候选列参与联合分离时拿到的能量份额须落在 [0.20, 0.60]。实测真·缺失说话人份额 0.18~0.53；局外人模板最高冲到 0.79，而那种列其实是混合的平均谱，进库会把已录入的人抢没。⇒ 判据落在 `MatcherConfig.verify_gain_ratio` / `verify_max_share`。**V-08 的三条读数仍未被验证，须板端换真模型复测。**

### 13.4 三条工程细节，漏了就误判人数

* **活动门限随成分数折算**：K 路的公平份额是 1/K，固定 0.35 会让 K=4 把正在说话的人判成"没说话"，人数上界直接掉到 1。现取 `active_threshold × 2 / K`（K=2 时仍是 0.35）。
* **候选谱模板只取该轨真正说话的帧**：整段平均得到的是混合平均谱 —— 它既能骗过验证，又会在重分时吃掉全部能源。现先 `clip_by_activity` 再取模板。
* **身份贴附用最优分配（Hungarian）而非贪心 + 否决**：2×2 接近分数下贪心只贴对 1 个、最优解贴对 2 个；歧义否决保留，但只在"还有无人认领的 cue 同样接近"时生效。

### 13.5 实测分离增益（合成夹具，非真实语音）

覆盖齐全时 exemplar 分支的平均 SI-SDRi：2 人 **+9.8 dB**、3 人 **+4.8 dB**、4 人 **+4.0 dB**（每档 10 组混合，2.5 s 与 4 s 两档长度）；路级增益 86/90 为正 —— 负的那几路正是"音色撞车的模板把人抢没"，即 §10 已写的失效模式在单列模板下的具体形态。链路层整段（5.3 s、1 段，含断句 + 匹配 + 盲源 + 验证 + 重分）107~146 ms ⇒ RTF 0.02，**x86 数字，板端须按 §9 的口径重测**。

### 13.6 本沙箱未实测的部分（不得当作已验证）

`CamPlusBackend`（无 modelscope / funasr）、`OnnxVoiceprintBackend` / `OnnxTargetExtractor` / `OnnxAsrBackend`（无权重）、`FunAsrBackend`。接口已就位，接上即换，上层不动。

### 13.7 与仓库现有代码的接缝（已核对，非推测）

* **demo3 的输出形态已确认**，别名表那套容错删掉了。真实落盘是
  `collector.py::UtteranceWriter`：`<utt-out>/<tag>/utt%06d_<start>-<end>_<close_reason>.wav`
  ＋同名 `_trim.wav` ＋ `<utt-out>/<tag>/manifest.jsonl`（一句一行，`with_frames` 时内嵌
  `frames[{i,start_ms,end_ms,rms_db,peak_db,in_speech,zeroed}]`）。清单里的 `files` 是
  `join(out_dir, tag, stem)`，`out_dir` 是写入当时的字符串（可能是相对 cwd 的），所以读取侧
  按 cwd / `--audio` / `--audio/<tag>` 三个根依次解析，找不到就计数跳过。
* **分段直接复用上游 VAD**：`ISource.utterances()` 有整句时 `TalkerPipeline` 不再自己做能量断句，
  只按 `max_segment_ms` 封顶；可用性照抄 `suspect` / `usable_for["asr"]`，丢弃条数进
  `upstream_utterance_skipped` 红旗。§5 里「先断句」的口径据此改成「优先用上游整句」。
* **活动线口径**：`in_speech and not zeroed`。补零空洞不是真声音，拿它当活动帧会让模板吃掉
  混合平均谱（13.4 的第一条失效模式会复发）。
* **ASR 后端与仓库一致**：默认 `iic/SenseVoiceSmall`，`generate(input=float32, language="auto",
  use_itn=True)`，输出抹掉 `<|...|>` 标记 —— 与 `com/robot/models/asr/asr.py` 同写法。该适配器
  在本沙箱仍未运行验证（无 funasr）。
* **代码位置**：`com/robot/talker/`（与 `com/robot/segment`、`com/robot/models` 平级），
  测试 `com/robot/talker/test_talker.py`，跑法
  `python -m unittest com.robot.talker.test_talker -v`（24 项，其中 reclaim 一项依赖验证是否通过）。
