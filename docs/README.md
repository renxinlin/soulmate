# 设计文档目录

本目录存放项目的所有设计文件，包括：

- 模块架构设计
- 接口定义
- 技术方案
- 流程说明

## 目录结构

```
docs/
├── README.md                        # 本文件
├── scheduler/                       # 调度模块设计（待补充）
├── emotion/                         # 情感模块设计（待补充）
├── memory/                          # 记忆模块设计（待补充）
├── models/                          # 模型模块设计（待补充）
├── segment_pipeline_design.md       # 实时语音分段（com/robot/segment）
├── voiceprint_pipeline_design.md    # 声纹链路（早期版本）
├── multi_speaker_pipeline_design.md # 多人对话链路 v1
├── multi_speaker_pipeline_requirements.md  # 需求与验收口径
└── multi_speaker_pipeline_v2.md     # 多人对话链路 v2（简版）：模板分离 / 声纹匹配 / 残差告警
                                     #   → 实现见 com/robot/talker/readme.md
```
