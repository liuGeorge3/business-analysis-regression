# 经营分析 Agent 回归评测 Skill

这是一份供 Codex 使用的项目级 Skill，用于设计经营分析 Agent 的多轮回归场景、用独立参考 SQL 核验结果、复盘轨迹，以及比较状态注入和证据复用。覆盖条件继承、口径更正、查询范围、撤销授权和工单回执。

## 使用

把 [`SKILL.md`](SKILL.md) 放到 Codex 工作区的 `.agents/skills/business-analysis-regression/`，然后在兼容的经营分析项目中调用 `$business-analysis-regression`。例如，可以让它回放一条预算更正会话，并核对查询范围、事实字段和工单写入数。

运行回归需要另备 `business-analysis-pipeline` 项目。具体入口和场景以该项目的 `README.md` 为准。Skill 依赖项目内的 Agent、参考 SQL、场景和评测器。真实 API 模式从环境变量读取凭据，Mock 模式可直接用于合成数据。
