# 经营分析 Agent 回归评测 Skill

主管先让 Agent 找到经营异常月，再要求归因、核对退款批次、汇报并决定是否派单。交互中途可能撤回授权，也可能更正预算。本仓库提供 Codex Skill 和一套可以在本地重放这些分支的评测示例。

## 克隆后运行

需要 Python 3.11 或更高版本。建议在虚拟环境中安装。DuckDB 是示例唯一需要安装的依赖。回放在本地执行，无需 API Key、真实订单数据或 Codex。

```sh
git clone https://github.com/liuGeorge3/business-analysis-regression.git
cd business-analysis-regression
python -m pip install -r requirements.txt
python run_demo.py
```

每次运行会生成独立的合成数据和 `runs/development-*/report.json`，终端会打印报告路径。正常运行时，三条多轮会话、25 项检查全部通过。

| 场景 | 预期结果 | 实际工单写入数 |
| --- | --- | ---: |
| 获得明确授权 | 五月达成率 91.00%，低于 95%，给仓配值班组建单 | 1 |
| 提交前撤回授权 | 保留分析结论，撤权轮停止派单 | 0 |
| 提交前更正预算 | 按预算 v2 重算到 97.85%，超过阈值 | 0 |

运行 `python run_demo.py --suite state-policy` 可复放六条扩展会话，覆盖连续两次更正、局部预算变更和建单回执超时。

## 查看评测证据

- `runs[].turns` 记录每轮消息、工具参数、查询结果、状态和耗时。
- `runs[].checks` 记录判分细项，`runs[].work_orders` 和 `runs[].execution_log` 分别记录实际落库与执行结果。生成的 `bundle/evaluator/expected.json` 来自独立参考 SQL。
- Mock 固定生成工具请求和回复，DuckDB 查询、SQLite 执行门和判分器按正常路径运行。Mock 结果可复验工程行为，模型准确率和 Token 消耗需要真实模型实验。

## 在 Codex 中使用

把 [`SKILL.md`](SKILL.md) 放进目标工作区的 `.agents/skills/business-analysis-regression/`，调用 `$business-analysis-regression`。例如，让 Codex 回放预算更正会话，指出哪一轮刷新了预算版本、达成率从多少变到多少，以及最后为何没有落库。
