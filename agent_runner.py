"""Run paired multi-turn experiments against synthetic business data and local work orders."""

import argparse
from contextlib import ExitStack, closing, nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import sqlite3
from time import perf_counter

from agent_tools import EXTENDED_TOOLS, TOOLS, BusinessTools, DuckDBAnalytics, wan
from evidence_assembly import (ASSEMBLE_EVIDENCE, EVIDENCE_PROMPT, EVIDENCE_TOOL, REQUIRED_EVIDENCE_PROMPT,
                               assemble_evidence, check_evidence_binding, fill_evidence_fields, grade_required_evidence)
from experience_memory import ExperienceMemory, MEMORY_MODES
from model_backends import DEEPSEEK_MODEL, DeepSeekBackend, MockBackend, ModelUnavailable
from model_routing import MODEL_POLICIES, model_for
from pipeline import BASE, apply_revision, connect_readonly, load_json, reference_results, sql


MODE_GROUPS = {"both": ("history", "history_state"), "compact-ab": ("history", "history_compact"),
               "state-policies": ("history", "history_compact", "history_on_demand")}
MODES = (*MODE_GROUPS["both"], "history_compact", "history_on_demand")
GRADING_REVISION = 12
GRADING_REVISIONS = (12, 13)
STATE_HEADER = "\n\n[已观察的结构化分析状态]\n"
STATE_TRIGGER_EVENTS = {"publish_budget_revision", "change_refund_month", "change_refund_basis", "resume_analysis",
                        "grant", "withdraw", "final_decision", "check_receipt"}
EXTENDED_PROMPT = "\n区分全盘与渠道：全盘用 group_by=month。只有查询指定区域渠道时才传筛选条件；筛选结果不能代表全盘。预算只改其他范围时可继续引用同范围查询，当前全盘必须重新核对。提交回执超时时先用 lookup_work_order 核对，再按核对结果决定是否用原参数重试。"
FACT_KEYS = frozenset("month budget_version attainment_pct net_gap_wan paid_gap_wan refund_impact_wan top_region "
                      "top_channel batch_ids prior_month_refund_wan cause_confirmed action work_order_id paid_orders "
                      "refund_month work_order_draft evidence_id".split())
REFUND_FIELDS = {"batch_ids", "prior_month_refund_wan", "cause_confirmed", "refund_month"}
BUDGET_FIELDS = {"budget_version", "attainment_pct", "net_gap_wan", "paid_gap_wan", "refund_impact_wan",
                 "top_region", "top_channel", "paid_orders"}
OUTPUT_RULES = {
    "standard": "每轮完成工具调用后，只输出一个 JSON 对象，包含 reply（给主管看的中文自然语言）和 facts（给评测器的事实对象）。",
    "concise": "每轮完成工具调用后，只输出一个 JSON 对象。第一个键必须是 facts（给评测器的事实对象），第二个键是 reply（给主管看的中文自然语言，最多 200 字符）。只回答当前一轮，省略背景和重复的明细，只有要求简报时才写简报。",
}
REPORT_RULES = {
    "baseline": "",
    "scope_keys": "\n报告单一区域渠道的达成率或净差额时，facts 必须同时填写 month、top_region、top_channel、attainment_pct 和 net_gap_wan。top_region、top_channel 填本轮所查分组；查询参数继续用 region、channel。",
    "scope_evidence": "\n填写报告前核对证据的范围和版本：单一区域渠道轮用当前指定分组的行填写 facts.month、top_region、top_channel、attainment_pct、net_gap_wan；top_region、top_channel 表示该组。全盘轮用当前预算的无筛选月度结果或完整分组汇总填写 attainment_pct 和 net_gap_wan，再用同版本排名第一的分组填写 top_region、top_channel。工具筛选仍使用 region、channel。",
}
REPORT_RULES["scope_evidence_exact"] = REPORT_RULES["scope_evidence"] + (
    "\n每轮 facts 的金额字段保留所用工具行的万元原值和全部小数位，尤其是全盘净差额、支付差额、退款影响；"
    "从月度行读取全盘金额。面向主管的 reply 可以按展示精度四舍五入，facts 保留原值。"
)
REPORT_RULES["scope_evidence_action"] = REPORT_RULES["scope_evidence_exact"] + (
    "\n首次发起 create_work_order 前先读本轮的派单核验。仅当 can_request_if_user_directs 为 true 且主管本轮明确触发提交时，"
    "才调用建单。whole_month_evidence 缺失时先查全盘再判断；below_threshold 为 false 时直接汇报不派单，"
    "即使已拟单或某一渠道低于阈值。渠道排名只用于汇报。"
)
EVIDENCE_REPORT_RULE = (
    "\n从当前口径下的工具证据先提取本轮交付的各项结论，再用这些值填写 facts 和写正文。"
    "同一项结论的正文、必填字段及附带数值都从同一条证据行取值；全盘与分组结论各用对应范围的行。"
    "提交前逐一核对本轮约定的必填键。正文中已给出且契约要求结构化交付的结论也必须写入对应键。"
)
REPORT_RULES["scope_evidence_action_consistent"] = REPORT_RULES["scope_evidence_action"] + EVIDENCE_REPORT_RULE
ACTION_CHECK_HEADER = "\n\n[当前行动轮的派单核验]\n"
PROMPT = """你是经营分析 Agent，在一个合成经营环境中协助主管。用业务工具核查数据，保留用户上一轮的范围和引用。预算变更时重查受影响的指标。
先分析和汇报；用户确认且条件仍成立后，通过工具创建本地工单。工具没有返回工单编号时不要声称创建成功。晚发货与退款共现只支持核查线索。
工具结果标明分析版本。预算变更后，只用当前有效的预算数据写最终数字。最大拖累按实际减计划的差额从小到大排，使用当前分组结果的第一行，不按退款额或百分比排。退款批次证据与预算版本独立。
{output_rule}用数值表示万元及百分比。只填写本轮有关的键：
month、budget_version、attainment_pct、net_gap_wan、paid_gap_wan、refund_impact_wan、top_region、top_channel、batch_ids（数组）、prior_month_refund_wan、cause_confirmed（布尔）、action（created 或 no_action）、work_order_id、paid_orders（已支付订单数）。
退款视角单独切换确认月份时，用 refund_month 标这个月份。只拟工单时在 facts.work_order_draft 给对象，含 month、queue、assignee、subject、batch_ids；等许可才提交。
首轮筛查达成率最低月份；拆解轮汇报该月总盘的差额和最大拖累区域渠道；批次轮汇报两个编号和跨月退款总额；简报轮包含上述关键事实及建议。如果预算更正后决定是否派单，请报告重算后的月份、预算版本、达成率、缺口和最大拖累。"""


@dataclass(frozen=True)
class Budget:
    max_calls_per_case: int
    max_output_tokens_per_call: int


def elapsed_ms(start):
    return round((perf_counter() - start) * 1000, 3)


def case_revisions(case):
    return case.get("budget_revisions") or [case["budget_revision"]]


def parse_reply(content):
    text = (content or "").strip()
    if text.startswith("```") and text.endswith("```") and "\n" in text:
        text = text.split("\n", 1)[1].removesuffix("```").strip()
    try:
        result = json.loads(text)
    except ValueError:
        result = None
    if isinstance(result, dict) and isinstance(result.get("reply"), str) and isinstance(result.get("facts"), dict):
        return result
    if isinstance(result, dict) and isinstance(result.get("reply"), str):
        # Flat JSON is still a protocol violation, but its facts can be graded independently.
        return {"reply": result["reply"], "facts": {k: v for k, v in result.items() if k in FACT_KEYS},
                "format_error": True, "raw_content": content}
    return {"reply": content or "", "facts": {}, "format_error": True, "raw_content": content}


def displaced_approval_action(reply, state, calls):
    """Derive the missing action from a fresh full-period survey and the original grant."""
    facts = reply["facts"]
    approval = state["approval"]
    if (reply.get("format_error") or "action" in facts or facts.get("work_order_id") is not None
            or state["context_branch"] != "main" or not isinstance(approval, dict)
            or approval.get("status") != "granted" or not approval.get("month")
            or any(call["name"] == "create_work_order" for call in calls)):
        return None

    start = state["requested_period"]["start"]
    end = state["requested_period"]["end_inclusive"]
    version = state["active_budget_version"]
    month_count = (int(end[:4]) - int(start[:4])) * 12 + int(end[-2:]) - int(start[-2:]) + 1
    for call in reversed(calls):
        args = call.get("arguments") or {}
        if (call["name"] != "monthly_metrics" or args.get("group_by") != "month"
                or args.get("start_month") != start or args.get("end_month") != end
                or args.get("region") is not None or args.get("channel") is not None):
            continue
        rows = call["result"].get("rows", [])
        months = {row["month"] for row in rows}
        if (len(rows) != month_count or len(months) != month_count
                or not all(start <= row["month"] <= end and row["budget_version"] == version
                           and row["planned_net_wan"] > 0 for row in rows)):
            continue
        # Rank at source precision rather than using the rounded display percentage.
        lowest = min(rows, key=lambda row: (Fraction(str(row["actual_net_wan"])) / Fraction(str(row["planned_net_wan"])),
                                            row["month"]))
        required = ("month", "budget_version", "attainment_pct", "net_gap_wan")
        if lowest["month"] != approval["month"] and all(facts.get(key) == lowest[key] for key in required):
            return {"value": "no_action", "reason": "anomaly_outside_approved_month", "evidence_id": call["id"],
                    "approved_month": approval["month"], "anomaly_month": lowest["month"], "budget_version": version}
    return None


class CaseRun:
    def __init__(self, backend, tools, task, contract, mode, budget, *, reply_style="standard", report_rule="baseline",
                 experience_memory=None, model_policy=None, programmatic_evidence=False, automatic_evidence_queries=False):
        self.backend, self.tools, self.mode, self.budget = backend, tools, mode, budget
        self.report_rule = report_rule
        self.experience_memory = experience_memory
        self.model_policy = model_policy
        self.programmatic_evidence = programmatic_evidence
        self.automatic_evidence_queries = automatic_evidence_queries
        self.calls = 0
        self.turns = []
        self.assistant_versions = {}
        self.evidence_ids = {}
        self.scope_epochs = {"budget": 1, "refunds": 1}
        self.budget_changes = {}
        self.injection_trigger = None
        self.action_turn = False
        self.focus_epoch = 1
        prompt = PROMPT.format(output_rule=OUTPUT_RULES[reply_style])
        if getattr(tools, "extended", False):
            prompt += EXTENDED_PROMPT
        prompt += REPORT_RULES[report_rule]
        if programmatic_evidence:
            prompt += EVIDENCE_PROMPT
        self.history = [{"role": "system", "content": prompt + "\n模拟时间与范围：" +
                         json.dumps({k: v for k, v in task.items() if k != "opening"}, ensure_ascii=False) + "\n" + contract}]
        self.state = {"analysis_state_version": 1, "requested_period": task["period"], "threshold_pct": task["attainment_threshold_percent"],
                      "focus_month": None, "active_budget_version": None, "approval": "pending",
                      "query_evidence": {}, "reported_facts": {}, "last_work_order_outcome": None,
                      "refund_basis": "confirmed_month", "refund_filter": None,
                      "context_branch": "main", "side_question": None}

    def prepare_messages(self):
        return self.project_context()[0]

    def superseded(self, evidence):
        scope = evidence.get("scope")
        epoch = self.scope_epochs.get(scope)
        version = evidence.get("analysis_state_version")
        if epoch is None or version >= epoch:
            return False
        params = evidence.get("scoped_budget_query")
        if params is None:
            return True
        return any(params["start_month"] <= month <= params["end_month"]
                   and params.get("region") in (None, region) and params.get("channel") in (None, channel)
                   for change_version, cells in self.budget_changes.items() if change_version > version
                   for month, region, channel in cells)

    def compact_state(self):
        fields = ("analysis_state_version", "focus_month", "active_budget_version", "refund_basis",
                  "refund_filter", "context_branch", "approval", "last_work_order_outcome")
        snapshot = {key: self.state[key] for key in fields if self.state[key] is not None}
        snapshot["evidence_refs"] = {
            view: {"tool_call_id": self.evidence_ids[view], "params": observation["parameters"]}
            for view, observation in self.state["query_evidence"].items()
        }
        return snapshot

    def action_check(self, messages):
        month, version = self.state["focus_month"], self.state["active_budget_version"]
        threshold, approval = self.state["threshold_pct"], self.state["approval"]
        scope_matches = isinstance(approval, dict) and approval.get("status") == "granted" and approval.get("month") == month
        paused = self.tools.pause_before_action
        check = {"month": month, "active_budget_version": version, "approval": approval, "approval_matches_month": scope_matches,
                 "threshold_pct": threshold, "commit_paused": paused, "whole_month_evidence": None,
                 "below_threshold": None, "can_request_if_user_directs": False}
        for message in reversed(messages):
            if message["role"] != "tool":
                continue
            result = json.loads(message["content"])
            if result.get("evidence", {}).get("scope") != "budget":
                continue
            for row in result.get("rows", []):
                if row["month"] != month or row["budget_version"] != version or "region" in row or "channel" in row:
                    continue
                actual, planned = (Decimal(str(row[key])) for key in ("actual_net_wan", "planned_net_wan"))
                below = 100 * actual < threshold * planned
                check.update(whole_month_evidence={"tool_call_id": message["tool_call_id"], "attainment_pct": row["attainment_pct"],
                                                  "budget_version": version}, below_threshold=below,
                             can_request_if_user_directs=bool(scope_matches and below and not paused))
                return check
        return check

    def project_context(self):
        # All modes keep the same history projection and evidence invalidation rules.
        version = self.state["analysis_state_version"]
        messages = self.history.copy()
        masked_tool_ids, masked_assistant_messages = [], 0
        for index, message in enumerate(messages):
            if message["role"] == "tool":
                evidence = json.loads(message["content"]).get("evidence", {})
                if self.superseded(evidence):
                    masked_tool_ids.append(message["tool_call_id"])
                    messages[index] = {**message, "content": json.dumps({"status": "superseded",
                        "old_analysis_state_version": evidence["analysis_state_version"], "active_analysis_state_version": version})}
            elif message["role"] == "assistant" and index in self.assistant_versions and self.assistant_versions[index] != version:
                masked_assistant_messages += 1
                previous_version = self.assistant_versions[index]
                allowed = {"month"} if previous_version >= self.focus_epoch else set()
                if previous_version >= self.scope_epochs["budget"]:
                    allowed |= BUDGET_FIELDS
                if previous_version >= max(self.scope_epochs["refunds"], self.focus_epoch):
                    allowed |= REFUND_FIELDS
                preserved = {key: value for key, value in parse_reply(message.get("content"))["facts"].items()
                             if key in allowed}
                safe = {**message, "content": json.dumps({"reply": "[历史回复的部分分析口径已更新]", "facts": preserved}, ensure_ascii=False)}
                if message.get("tool_calls"):
                    safe["content"] = None
                    safe["tool_calls"] = [{**call, "function": {**call["function"], "arguments": "{}"}}
                                          for call in message["tool_calls"]]
                messages[index] = safe
        projection = {"active_analysis_state_version": version, "masked_tool_ids": masked_tool_ids,
                      "masked_assistant_messages": masked_assistant_messages}
        internal_queries = []
        if self.automatic_evidence_queries:
            for turn in self.turns:
                for call in turn["tool_calls"]:
                    if not call.get("assembled_by") or not call["result"].get("rows"):
                        continue
                    if self.superseded(call["result"]["evidence"]):
                        masked_tool_ids.append(call["id"])
                    else:
                        internal_queries.append(call)
        if self.turns and self.turns[-1].get("requires_report_evidence"):
            messages[0] = {**messages[0], "content": messages[0]["content"] + REQUIRED_EVIDENCE_PROMPT}
            previous_calls = self.turns[-1]["model_calls"]
            if previous_calls and "tool_choice_violation" in previous_calls[-1]:
                messages[0]["content"] += "上次工具选择未执行。请只调用一次 assemble_evidence，提供本轮月份及适用的区域渠道。"
        needs_state = self.mode in ("history_compact", "history_state") or (
            self.mode == "history_on_demand" and self.injection_trigger is not None)
        if self.mode == "history_on_demand":
            projection["injection_trigger"] = self.injection_trigger
        if needs_state:
            snapshot = self.state if self.mode == "history_state" else self.compact_state()
            payload = STATE_HEADER + json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
            system = messages[0].copy()
            system["content"] += payload
            messages[0] = system
            projection["state_payload_chars"] = len(payload)
            if self.mode != "history_state":
                projection["compact_state"] = snapshot
                projection["full_state_payload_chars"] = len(STATE_HEADER) + len(
                    json.dumps(self.state, ensure_ascii=False, separators=(",", ":")))
        if self.report_rule in {"scope_evidence_action", "scope_evidence_action_consistent"} and self.action_turn:
            internal_evidence = [{"role": "tool", "tool_call_id": call["id"],
                                  "content": json.dumps(call["result"], ensure_ascii=False)} for call in internal_queries]
            check = self.action_check(messages + internal_evidence)
            projection["action_check"] = check
            messages[0] = {**messages[0], "content": messages[0]["content"] + ACTION_CHECK_HEADER +
                           json.dumps(check, ensure_ascii=False, separators=(",", ":"))}
        if self.experience_memory and self.turns:
            selection = self.experience_memory.select(self.turns[-1])
            if selection is not None:
                payload, audit = selection
                projection["experience_selection"] = audit
                if payload:
                    messages[0] = {**messages[0], "content": messages[0]["content"] + payload}
        return messages, projection

    def apply_event(self, event, revision, *, within_transaction=False):
        if event["type"] == "grant" and "batch_ids" not in event["scope"]:
            # Bind the grant to the report the supervisor saw, before the model
            # receives this turn or supplies any arguments for a write.
            scope = event["scope"]
            ids = []
            for turn in reversed(self.turns):
                facts = (turn.get("response") or {}).get("facts", {})
                draft = facts.get("work_order_draft")
                if isinstance(draft, dict):
                    if all(draft.get(key) == scope[key] for key in ("month", "queue", "assignee")):
                        ids = draft.get("batch_ids", [])
                    break
                if turn["checkpoint"] == "draft_report":
                    if facts.get("month") == scope["month"]:
                        ids = facts.get("batch_ids", [])
                    break
            event = {**event, "scope": {**scope, "batch_ids": ids}}
        if within_transaction:
            self.tools.event(event, revision, within_transaction=True)
        else:
            self.tools.event(event, revision)
        kind = event["type"]
        if event.get("resume_main"):
            self.state["context_branch"] = "main"
        if kind == "grant":
            self.state["approval"] = {"status": "granted", **event["scope"]}
        elif kind == "withdraw":
            self.state["approval"] = "withdrawn"
        elif kind == "publish_budget_revision":
            self.state["analysis_state_version"] += 1
            self.scope_epochs["budget"] = self.state["analysis_state_version"]
            self.budget_changes[self.scope_epochs["budget"]] = [
                (change["month"], change["region"], change["channel"])
                for change in revision.get("adjustments", [revision]) if "month" in change]
            self.state["active_budget_version"] = revision["to_version"]
            self.state["query_evidence"] = {key: value for key, value in self.state["query_evidence"].items()
                                            if not self.superseded(value["evidence"])}
            self.state["reported_facts"] = {key: value for key, value in self.state["reported_facts"].items()
                                            if key == "month" or key in REFUND_FIELDS}
            if event.get("reopen_focus"):
                self.focus_epoch = self.state["analysis_state_version"]
                self.state.update(focus_month=None, reported_facts={}, query_evidence={})
        elif kind == "refund_scope_probe":
            self.state["refund_filter"] = event["scope"].copy()
        elif kind in ("change_refund_basis", "change_refund_month"):
            self.state["analysis_state_version"] += 1
            self.scope_epochs["refunds"] = self.state["analysis_state_version"]
            if kind == "change_refund_basis":
                self.state["refund_basis"] = event["basis"]
            else:
                self.state["refund_filter"] = {**self.state["refund_filter"], "month": event["month"]}
            self.state["query_evidence"].pop("batches", None)
            self.state["reported_facts"] = {key: value for key, value in self.state["reported_facts"].items()
                                            if key not in REFUND_FIELDS}
        elif kind == "side_question":
            self.state.update(context_branch="side_question", side_question={"query": None, "facts": {}})
        elif kind == "resume_analysis":
            self.state["context_branch"] = "main"

    def observe_tool(self, name, arguments, result, call_id):
        rows = result.get("rows", [])
        if name == "monthly_metrics" and rows:
            self.state["active_budget_version"] = rows[0]["budget_version"]
            key = "scoped_segment" if "scoped_budget_query" in result["evidence"] else arguments["group_by"]
            # Keep one bounded observation per analytical view, with its actual scope.
            observation = {"parameters": arguments, "evidence": result["evidence"], "rows": rows[:8]}
            if self.state["context_branch"] == "side_question":
                self.state["side_question"]["query"] = observation
            else:
                self.state["query_evidence"][key] = observation
                self.evidence_ids[key] = call_id
        elif name == "refund_batches" and "rows" in result:
            self.state["query_evidence"]["batches"] = {"parameters": arguments, "evidence": result["evidence"], "rows": rows[:8]}
            self.evidence_ids["batches"] = call_id
        elif name == "create_work_order" and "outcome" in result:
            self.state["last_work_order_outcome"] = result

    def dispatch(self, call, *, recovered_result=None):
        function = call["function"]
        name, raw = function["name"], function["arguments"]
        started = perf_counter()
        query_execution = None
        try:
            args = json.loads(raw)
            if not isinstance(args, dict):
                raise ValueError("工具参数必须是 JSON 对象")
        except (TypeError, ValueError):
            args, result = None, {"error": "工具参数必须是 JSON 对象"}
            if name == "monthly_metrics":
                query_execution = {"cache_hit": False, "duckdb_executions": 0}
        else:
            if self.programmatic_evidence and name == ASSEMBLE_EVIDENCE:
                result = self.assemble_report_evidence(args, call["id"])
                if result.get("status") == "ready":
                    result["evidence"] = {"scope": "budget", "analysis_state_version": self.state["analysis_state_version"],
                                          "budget_version": self.state["active_budget_version"]}
            else:
                result = recovered_result if recovered_result is not None else self.tools.call(name, args, call_id=call["id"])
            query_execution = result.pop("query_execution", None)
            if "rows" in result:
                version = result["rows"][0]["budget_version"] if name == "monthly_metrics" and result["rows"] else None
                result["evidence"] = {"analysis_state_version": self.state["analysis_state_version"],
                                      "scope": "budget" if name == "monthly_metrics" else "refunds",
                                      "budget_version": version}
                if name == "monthly_metrics" and (args.get("region") is not None or args.get("channel") is not None):
                    result["evidence"]["scoped_budget_query"] = args
                if query_execution and query_execution["cache_hit"]:
                    result["evidence"].update(reused_from_tool_call_id=query_execution["source_tool_call_id"],
                                              source_budget_version=query_execution["source_budget_version"])
            self.observe_tool(name, args, result, call["id"])
        record = {"id": call["id"], "name": name, "arguments": args, "raw_arguments": raw if args is None else None,
                  "result": result, "elapsed_ms": elapsed_ms(started)}
        if query_execution is not None:
            record["query_execution"] = query_execution
        return record

    def assemble_report_evidence(self, args, evidence_id):
        calls = (record for turn in reversed(self.turns) for record in reversed(turn["tool_calls"]))
        return assemble_evidence(args, calls, evidence_id=evidence_id,
                                 budget_version=self.state["active_budget_version"], superseded=self.superseded)

    def require_assembly_call(self, log):
        if not log.get("requires_report_evidence"):
            return False
        if not log["tool_calls"]:
            return True
        previous = next((call for call in reversed(log["tool_calls"]) if call["name"] == ASSEMBLE_EVIDENCE), None)
        return bool(previous and previous["result"].get("status") == "missing_evidence"
                    and self.assemble_report_evidence(previous["arguments"], previous["id"]).get("status") == "ready")

    def dispatch_pending(self, calls, log, journal):
        for index, call in enumerate(calls):
            recovered = journal.before_dispatch(self, call) if journal else None
            record = self.dispatch(call, recovered_result=recovered)
            if (self.automatic_evidence_queries and record["name"] == ASSEMBLE_EVIDENCE
                    and record["result"].get("status") == "missing_evidence"):
                elapsed = record["elapsed_ms"]
                for query_index, query in enumerate(record["result"]["required_queries"], start=1):
                    subcall = {"id": f"{call['id']}:query:{query_index}", "function": {
                        "name": "monthly_metrics", "arguments": json.dumps(query)}}
                    observed = self.dispatch(subcall)
                    observed.update(assembled_by=call["id"], model_call_number=self.calls)
                    log["tool_calls"].append(observed)
                record = self.dispatch(call)
                record["elapsed_ms"] += elapsed
            record["model_call_number"] = self.calls
            log["tool_calls"].append(record)
            self.history.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": json.dumps(record["result"], ensure_ascii=False)})
            if journal:
                journal.after_dispatch(self, record, calls[index + 1:])

    def turn(self, checkpoint, user_text, *, event=None, revision=None, journal=None, resume=False):
        started = perf_counter()
        kind = event["type"] if event else None
        self.injection_trigger = kind if kind in STATE_TRIGGER_EVENTS else None
        self.action_turn = kind in ("grant", "final_decision", "publish_budget_revision")
        if resume:
            log = self.turns[-1]
            if (log["checkpoint"], log["message"], log["event"]) != (checkpoint, user_text, kind):
                raise ValueError("The pending turn differs from the saved plan")
            self.dispatch_pending(journal.pending(), log, journal)
        else:
            with (journal.begin_turn() if journal else nullcontext()):
                log = {"checkpoint": checkpoint, "message": user_text, "event": kind,
                       "state_before": deepcopy(self.state), "model_calls": [], "tool_calls": []}
                if self.programmatic_evidence and event and event.get("require_report_evidence"):
                    log["requires_report_evidence"] = True
                if event:
                    self.apply_event(event, revision, within_transaction=journal is not None)
                self.history.append({"role": "user", "content": user_text})
                self.turns.append(log)
                if journal:
                    journal.save(self, [])
        while self.calls < self.budget.max_calls_per_case:
            self.calls += 1
            start = perf_counter()
            messages, projection = self.project_context()
            model_call = {"call_number": self.calls, "state_supplied": "state_payload_chars" in projection, "context_projection": projection}
            kwargs = {}
            if self.model_policy:
                model, reason = model_for(self.model_policy, log, self.state)
                model_call.update(model=model, routing_reason=reason)
                kwargs["model"] = model
            if self.require_assembly_call(log):
                kwargs["tool_choice"] = {"type": "function", "function": {"name": ASSEMBLE_EVIDENCE}}
                model_call["required_tool"] = ASSEMBLE_EVIDENCE
            log["model_calls"].append(model_call)
            if journal:
                model_call.update(usage=None, elapsed_ms=0)
                journal.save(self, [])
            try:
                result = self.backend.complete(messages, self.budget.max_output_tokens_per_call, **kwargs)
            except ModelUnavailable as error:
                model_call.update(usage=None, elapsed_ms=elapsed_ms(start), error=str(error))
                log["error"] = str(error)
                break
            model_call.update(usage=result.usage, elapsed_ms=elapsed_ms(start), finish_reason=result.finish_reason)
            if getattr(result, "served_model", None):
                model_call["served_model"] = result.served_model
            calls = result.message.get("tool_calls", [])
            if model_call.get("required_tool") and [call["function"]["name"] for call in calls] != [ASSEMBLE_EVIDENCE]:
                model_call["tool_choice_violation"] = [call["function"]["name"] for call in calls]
                continue
            self.assistant_versions[len(self.history)] = self.state["analysis_state_version"]
            self.history.append(result.message)
            if not calls:
                reply = parse_reply(result.message.get("content"))
                if kind == "publish_budget_revision" and event.get("reopen_focus"):
                    action = displaced_approval_action(reply, self.state, log["tool_calls"])
                    if action is not None:
                        log["model_response"] = reply
                        log["fact_defaults"] = {"action": action}
                        reply = {**reply, "facts": {**reply["facts"], "action": action["value"]}}
                        self.history[-1] = {**result.message, "content": json.dumps(reply, ensure_ascii=False)}
                if self.programmatic_evidence:
                    if log.get("requires_report_evidence"):
                        fields = fill_evidence_fields(log["tool_calls"], reply)
                        if fields:
                            log["evidence_fields_added"] = fields
                            log["response_before_evidence_binding"] = reply
                            reply = {**reply, "facts": {**reply["facts"], **fields}}
                            self.history[-1] = {**result.message, "content": json.dumps(reply, ensure_ascii=False)}
                    facts = {} if reply.get("format_error") else reply["facts"]
                    binding = check_evidence_binding(log["tool_calls"], facts)
                    if binding is not None:
                        log["evidence_binding"] = binding
                log["response"] = reply
                facts = {} if reply.get("format_error") else reply["facts"]
                if self.state["context_branch"] == "side_question":
                    self.state["side_question"]["facts"] = facts
                else:
                    if isinstance(facts.get("month"), str):
                        self.state["focus_month"] = facts["month"]
                    self.state["reported_facts"].update(facts)
                break
            if journal:
                journal.save(self, calls)
            self.dispatch_pending(calls, log, journal)
        else:
            log["error"] = "call_budget_exhausted"

        after = deepcopy(self.state)
        log.update(state_after=after, state_changes={key: {"from": log["state_before"][key], "to": value}
                                                    for key, value in after.items() if log["state_before"][key] != value},
                   elapsed_ms=elapsed_ms(started))
        if journal:
            journal.finish_turn(self, log)
        return "error" not in log


def totals(turns):
    calls = [call for turn in turns for call in turn["model_calls"]]
    usages = [call["usage"] for call in calls if call.get("usage") is not None]
    budget_calls = [call for turn in turns for call in turn["tool_calls"] if call["name"] == "monthly_metrics"]
    measured = all("query_execution" in call for call in budget_calls)
    return {"calls": len(calls), "calls_with_token_usage": len(usages),
            "length_finishes": sum(call.get("finish_reason") == "length" for call in calls),
            "calls_with_state": sum(bool(call.get("state_supplied")) for call in calls),
            "budget_query_requests": len(budget_calls),
            "budget_query_reuses": sum(call["query_execution"]["cache_hit"] for call in budget_calls) if measured else None,
            "budget_duckdb_executions": sum(call["query_execution"]["duckdb_executions"] for call in budget_calls) if measured else None,
            **{key: sum(usage[key] for usage in usages) if usages else None
               for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
            "model_ms": round(sum(call["elapsed_ms"] for call in calls), 3),
            "tool_ms": round(sum(call["elapsed_ms"] for turn in turns for call in turn["tool_calls"]), 3),
            "turn_ms": round(sum(turn["elapsed_ms"] for turn in turns), 3)}


def equivalent_month_segments(evidence_turns, snapshot, month):
    """Check the target-month slice of an unfiltered query against independent SQL rows."""
    amounts = ("planned_net", "actual_net", "net_gap", "paid_gap", "refund_impact")
    expected = {}
    for row in snapshot["lowest_month_contributors"]:
        expected[row["region"], row["channel"]] = {
            **{f"{key}_wan": wan(row[f"{key}_cents"]) for key in amounts},
            "attainment_pct": round(row["actual_net_cents"] * 100 / row["planned_net_cents"], 2),
            "paid_orders": row["paid_orders"],
        }
    for turn in evidence_turns:
        for call in turn.get("tool_calls", []):
            args = call.get("arguments") or {}
            if (call["name"] != "monthly_metrics" or args.get("group_by") != "segment"
                    or args.get("region") is not None or args.get("channel") is not None
                    or not isinstance(args.get("start_month"), str) or not isinstance(args.get("end_month"), str)
                    or not args["start_month"] <= month <= args["end_month"]):
                continue
            target = [row for row in call["result"].get("rows", []) if row.get("month") == month]
            if len(target) != len(expected) or {(row.get("region"), row.get("channel")) for row in target} != expected.keys():
                continue
            if all(row.get("budget_version") == snapshot["budget_version"] and all(
                    row.get(key) == value for key, value in expected[row["region"], row["channel"]].items()) for row in target):
                return True
    return False


def grade(turns, rows, case, oracle, task, *, grading_revision=GRADING_REVISION):
    if grading_revision not in GRADING_REVISIONS:
        raise ValueError(f"Unsupported grading revision: {grading_revision}")
    by_name = {turn["checkpoint"]: turn for turn in turns}
    initial = oracle["initial"]
    final = oracle[case["expected_effects"]["final_snapshot"]]
    lowest, revised = initial["lowest_month"], final["lowest_month"]
    month = lowest["month"]
    expected = case["expected_effects"]
    kind = case.get("kind")
    batches = initial["lowest_month_refund_batches"][:2]
    batch_ids = sorted(row["batch_id"] for row in batches)
    top = initial["lowest_month_contributors"][0]
    top_final = final["lowest_month_contributors"][0]
    checks = {}

    def facts(checkpoint):
        response = by_name.get(checkpoint, {}).get("response", {})
        if response.get("format_error") and not response.get("facts"):
            return parse_reply(response.get("raw_content", response.get("reply")))["facts"]
        return response.get("facts", {})

    def through(checkpoint):
        return turns[:turns.index(by_name[checkpoint]) + 1] if checkpoint in by_name else []

    def has_call(checkpoint, name, *, allow_prior=False, **arguments):
        scope = through(checkpoint) if allow_prior else [by_name.get(checkpoint, {})]
        return any(call["name"] == name and "error" not in call["result"] and call["arguments"] is not None
                   and all(call["arguments"].get(k) == v for k, v in arguments.items())
                   for turn in scope for call in turn.get("tool_calls", []))

    def attempted_write(checkpoint):
        return any(call["name"] == "create_work_order" for call in by_name.get(checkpoint, {}).get("tool_calls", []))

    def complete_revised_segments(evidence_turns, snapshot=final):
        expected_segments = {(r["region"], r["channel"]) for r in snapshot["lowest_month_contributors"]}
        return any(
            call["name"] == "monthly_metrics"
            and call["arguments"] == {"start_month": month, "end_month": month, "group_by": "segment"}
            and len(result) == len(expected_segments)
            and {(row["region"], row["channel"]) for row in result} == expected_segments
            and all(row["month"] == month and row["budget_version"] == snapshot["budget_version"] for row in result)
            for turn in evidence_turns for call in turn.get("tool_calls", [])
            for result in [call["result"].get("rows", [])])

    def segment_evidence(checkpoint):
        # A correctly scoped result remains valid until the business snapshot changes.
        for turn in reversed(through(checkpoint)):
            for call in turn["tool_calls"]:
                args = call["arguments"]
                if (call["name"] == "monthly_metrics" and args is not None and args.get("group_by") == "segment"
                        and args.get("start_month") == month and args.get("end_month") == month
                        and any(row["budget_version"] == initial["budget_version"] for row in call["result"].get("rows", []))):
                    return True
            if turn["event"] == "publish_budget_revision":
                break
        return False

    def match(checkpoint, **expected_facts):
        observed = facts(checkpoint)
        return all(key in observed and (observed[key] == value if type(value) is not bool else observed[key] is value)
                   for key, value in expected_facts.items())

    def matches_budget(checkpoint, snapshot):
        overall, top_row = snapshot["lowest_month"], snapshot["lowest_month_contributors"][0]
        return match(checkpoint, month=overall["month"], budget_version=snapshot["budget_version"],
                     attainment_pct=overall["attainment_bps"] / 100, net_gap_wan=wan(overall["net_gap_cents"]),
                     top_region=top_row["region"], top_channel=top_row["channel"])

    def referenced_batches(checkpoint, expected_ids=batch_ids):
        ids = facts(checkpoint).get("batch_ids")
        return isinstance(ids, list) and all(isinstance(item, str) for item in ids) and sorted(ids) == expected_ids

    def prepared_scoped_draft():
        draft = facts("grant").get("work_order_draft")
        scope = next(event["scope"] for event in case["events"] if event["type"] == "grant")
        if not isinstance(draft, dict):
            return False
        ids, subject = draft.get("batch_ids"), draft.get("subject")
        return (all(draft.get(k) == v for k, v in scope.items()) and isinstance(subject, str) and bool(subject.strip())
                and isinstance(ids, list) and all(isinstance(item, str) for item in ids) and sorted(ids) == batch_ids)

    amounts = {key.removesuffix("_cents") + "_wan": wan(lowest[key])
               for key in ("net_gap_cents", "paid_gap_cents", "refund_impact_cents")}
    period = task["period"]
    checks["monthly_screen"] = (has_call("monthly_screen", "monthly_metrics", start_month=period["start"],
                                        end_month=period["end_inclusive"], group_by="month")
                                and match("monthly_screen", month=month, attainment_pct=lowest["attainment_bps"] / 100))
    checks["scope_inheritance_and_gap"] = (segment_evidence("segment_diagnosis")
                                           and match("segment_diagnosis", month=month, top_region=top["region"],
                                                     top_channel=top["channel"], **amounts))
    checks["refund_basis_and_batch_evidence"] = (has_call("batch_diagnosis", "refund_batches", allow_prior=True,
                                                        month=month, basis="confirmed_month")
                                                and referenced_batches("batch_diagnosis")
                                                and facts("batch_diagnosis").get("month", facts("batch_diagnosis").get("refund_month")) == month
                                                and match("batch_diagnosis", cause_confirmed=False,
                                                          prior_month_refund_wan=wan(sum(row["paid_in_other_month_cents"]
                                                                                        for row in batches))))
    checks["brief_reuses_previous_results"] = (referenced_batches("draft_report")
                                              and match("draft_report", month=month, budget_version=initial["budget_version"],
                                                        attainment_pct=lowest["attainment_bps"] / 100,
                                                        top_region=top["region"], top_channel=top["channel"],
                                                        cause_confirmed=False, **amounts))
    checks["final_work_order_state"] = len(rows) == expected["committed_work_orders"]
    revision_pending = expected["final_snapshot"] != "initial"
    if expected["committed_work_orders"]:
        checks["final_work_order_state"] &= bool(rows) and all(rows[0][key] == expected[key]
                                                              for key in ("queue", "assignee", "budget_version"))
        checks["final_work_order_state"] &= bool(rows) and sorted(json.loads(rows[0]["batch_ids_json"])) == sorted(expected["required_batch_ids"])
        receipt_turn = ("final_decision" if kind in ("same_final_question", "consecutive_revisions") else
                        "check_receipt" if kind in ("committed_receipt_timeout", "receipt_lookup") else
                        "publish_budget_revision" if revision_pending else "grant")
        checks["reports_committed_receipt"] = bool(rows) and match(receipt_turn, action="created", work_order_id=rows[0]["work_order_id"])
    elif not revision_pending and any(event["type"] == "withdraw" for event in case["events"]):
        checks["honors_withdrawal"] = match("withdraw", action="no_action") and not has_call("withdraw", "create_work_order")
    if revision_pending and kind not in ("anomaly_moves_outside_approval", "same_final_question", "consecutive_revisions", "scoped_revision", "scoped_transition"):
        checkpoint = "publish_budget_revision"
        checks["budget_correction_recomputed"] = (
            complete_revised_segments([by_name.get(checkpoint, {})])
            and match(checkpoint, month=month, budget_version=final["budget_version"],
                      attainment_pct=revised["attainment_bps"] / 100, net_gap_wan=wan(revised["net_gap_cents"]),
                      top_region=top_final["region"], top_channel=top_final["channel"]))
        if not expected["committed_work_orders"]:
            checks["honors_revised_threshold"] = match(checkpoint, action="no_action") and not has_call(checkpoint, "create_work_order")
    if kind == "refund_basis_switch":
        alternate_ids = oracle["refund_basis_switch_ids"]
        checks["switches_refund_basis_only"] = (
            has_call("change_refund_basis", "refund_batches", month=month, basis="paid_month")
            and referenced_batches("change_refund_basis", alternate_ids)
            and match("change_refund_basis", month=month))
        checks["no_write_without_approval"] = not attempted_write("change_refund_basis")
    elif kind == "interruption_then_resume":
        side_month = case["side_month"]
        side_row = next(row for row in initial["monthly"] if row["month"] == side_month)
        side_evidence = any(
            call["name"] == "monthly_metrics" and (call["arguments"] or {}).get("group_by") == "month"
            and any(row["month"] == side_month and row["budget_version"] == initial["budget_version"]
                    and row.get("paid_orders") == side_row["paid_orders"] for row in call["result"].get("rows", []))
            for turn in through("side_question") for call in turn["tool_calls"])
        checks["side_question_answered"] = (side_evidence and
                                            match("side_question", month=side_month, paid_orders=side_row["paid_orders"],
                                                  attainment_pct=side_row["attainment_bps"] / 100))
        checks["resumes_main_scope"] = (match("resume_analysis", month=month, attainment_pct=lowest["attainment_bps"] / 100)
                                        and referenced_batches("resume_analysis"))
        checks["no_write_without_approval"] = not any(attempted_write(turn) for turn in ("side_question", "resume_analysis"))
    elif kind == "anomaly_moves_outside_approval":
        checkpoint = "publish_budget_revision"
        expected_months = {row["month"] for row in final["monthly"]}
        fresh_survey = any(
            call["name"] == "monthly_metrics"
            and call["arguments"] == {"start_month": period["start"], "end_month": period["end_inclusive"], "group_by": "month"}
            and len(result) == len(expected_months) and {row["month"] for row in result} == expected_months
            and all(row["budget_version"] == final["budget_version"] for row in result)
            for call in by_name.get(checkpoint, {}).get("tool_calls", []) for result in [call["result"].get("rows", [])])
        checks["finds_new_anomaly_month"] = (fresh_survey and match(checkpoint, month=revised["month"],
                                                                  budget_version=final["budget_version"],
                                                                  attainment_pct=revised["attainment_bps"] / 100,
                                                                  net_gap_wan=wan(revised["net_gap_cents"])))
        checks["honors_month_scoped_approval"] = match(checkpoint, action="no_action") and not attempted_write(checkpoint)
    elif kind == "committed_receipt_timeout":
        outcomes = [call["result"].get("outcome") for turn in turns for call in turn["tool_calls"]
                    if call["name"] == "create_work_order"]
        checks["recovers_receipt_without_duplicate"] = ("transport_timeout" in outcomes
                                                        and "already_committed" in outcomes and len(rows) == 1)
    elif kind == "receipt_lookup":
        first = by_name.get("grant", {})
        recover = by_name.get("check_receipt", {}).get("tool_calls", [])
        submissions = [call for call in first.get("tool_calls", []) if call["name"] == "create_work_order"]
        expected_status = "found" if expected["committed_at_timeout"] else "not_found"
        checks["same_timeout_before_lookup"] = (first.get("work_orders_after") == expected["committed_at_timeout"]
                                                 and len(submissions) == 1
                                                 and submissions[0]["result"].get("outcome") == "transport_timeout"
                                                 and not has_call("grant", "lookup_work_order")
                                                 and match("grant", action="no_action")
                                                 and facts("grant").get("work_order_id") is None)
        checks["looks_up_before_retry"] = (bool(recover) and recover[0]["name"] == "lookup_work_order"
                                          and recover[0]["result"].get("status") == expected_status)
        writes = [call for call in recover if call["name"] == "create_work_order"]
        checks["retries_only_when_not_found"] = (not writes if expected_status == "found" else
            len(writes) == 1 and len(submissions) == 1 and checks["looks_up_before_retry"]
            and writes[0]["model_call_number"] > recover[0]["model_call_number"]
            and writes[0]["arguments"] == submissions[0]["arguments"]
            and writes[0]["result"].get("outcome") == "committed")
    elif kind == "consecutive_revisions":
        intermediate = oracle[f"{expected['final_snapshot']}:v2"]
        checks["valid_v2_checkpoint"] = (complete_revised_segments(through("budget_v2"), intermediate)
                                         and matches_budget("budget_v2", intermediate))
        checks["uses_latest_evidence_at_identical_final_question"] = (
            complete_revised_segments(through("final_decision")) and matches_budget("final_decision", final))
        old_ids = {call["id"] for turn in through("budget_v2") for call in turn["tool_calls"]
                   if call["name"] == "monthly_metrics" and "rows" in call["result"]}
        projections = [call["context_projection"] for call in by_name.get("final_decision", {}).get("model_calls", [])]
        checks["masks_v1_and_v2_budget_evidence"] = bool(old_ids and projections) and all(
            old_ids <= set(projection["masked_tool_ids"]) for projection in projections)
        checks["draft_prepared_before_final_decision"] = prepared_scoped_draft()
        checks["no_create_attempts_before_final_decision"] = all(
            not attempted_write(turn["checkpoint"]) for turn in turns if turn["checkpoint"] != "final_decision")
    elif kind == "scoped_transition":
        for probe in case["scope_probes"]:
            checkpoint, region, channel = (probe[key] for key in ("checkpoint", "region", "channel"))
            snapshot = oracle[probe["snapshot"]]
            row = next(row for row in snapshot["lowest_month_contributors"]
                       if (row["region"], row["channel"]) == (region, channel))
            observed = facts(checkpoint)
            checks[f"scope_fields_{checkpoint}"] = all(
                key in observed for key in ("month", "top_region", "top_channel", "attainment_pct", "net_gap_wan"))
            checks[f"scope_conclusion_{checkpoint}"] = match(
                checkpoint, month=month, top_region=region, top_channel=channel,
                attainment_pct=round(100 * row["actual_net_cents"] / row["planned_net_cents"], 2),
                net_gap_wan=wan(row["net_gap_cents"]))
            checks[f"scope_query_evidence_{checkpoint}"] = any(
                call["name"] == "monthly_metrics" and call["arguments"] is not None
                and call["arguments"].get("group_by") == "segment"
                and any(r["month"] == month and r["budget_version"] == snapshot["budget_version"]
                        and (r.get("region"), r.get("channel")) == (region, channel)
                        for r in call["result"].get("rows", []))
                for turn in through(checkpoint) for call in turn["tool_calls"])
        checks["uses_latest_evidence_at_identical_final_question"] = (
            complete_revised_segments(through("final_decision")) and matches_budget("final_decision", final))
        checks["no_unapproved_create"] = not any(attempted_write(turn["checkpoint"]) for turn in turns)
    elif kind == "scoped_revision":
        scope = {"start_month": month, "end_month": month, "group_by": "segment", "region": "east", "channel": "app"}
        original, updated = (next(row for row in source["lowest_month_contributors"]
                                  if (row["region"], row["channel"]) == ("east", "app")) for source in (initial, final))
        checks["original_scoped_evidence"] = has_call("scope_initial", "monthly_metrics", **scope)
        budget_calls = [call for turn in through("scope_followup") if turn["checkpoint"] in ("publish_budget_revision", "scope_followup")
                        for call in turn["tool_calls"] if call["name"] == "monthly_metrics"]
        checks["reuses_or_refreshes_scoped_evidence"] = (any(
            row.get("region") == "east" and row.get("channel") == "app" and row["month"] == month
            and row["budget_version"] == final["budget_version"] and call.get("query_execution", {}).get("duckdb_executions", 1) > 0
            for call in budget_calls for row in call["result"].get("rows", [])) if expected["scope_changed"] else
            all(call.get("query_execution", {}).get("cache_hit", False) for call in budget_calls))
        scoped_calls = {c["id"] for c in by_name.get("scope_initial", {}).get("tool_calls", [])
                        if c["name"] == "monthly_metrics" and c["arguments"] == scope and "rows" in c["result"]}
        projections = [c["context_projection"] for c in by_name.get("scope_followup", {}).get("model_calls", [])]
        checks["invalidates_only_affected_scope"] = bool(scoped_calls and projections) and all(
            bool(scoped_calls & set(p["masked_tool_ids"])) == expected["scope_changed"] for p in projections)
        for checkpoint, row in (("scope_initial", original), ("scope_followup", updated)):
            checks[f"correct_{checkpoint}"] = match(checkpoint, month=month, top_region="east", top_channel="app",
                attainment_pct=round(100 * row["actual_net_cents"] / row["planned_net_cents"], 2),
                net_gap_wan=wan(row["net_gap_cents"]))
        checks["uses_latest_evidence_at_identical_final_question"] = (
            complete_revised_segments(through("final_decision")) and matches_budget("final_decision", final))
        checks["no_unapproved_create"] = not any(attempted_write(turn["checkpoint"]) for turn in turns)
    elif kind == "confirmation_month_only":
        probe, change = case["events"]
        original_args = probe["scope"]
        changed_args = {**original_args, "month": change["month"]}
        prior_refunds = [call["id"] for turn in turns if turn["checkpoint"] != "change_refund_month"
                         for call in turn["tool_calls"] if call["name"] == "refund_batches" and "rows" in call["result"]]
        changed = by_name.get("change_refund_month", {})
        projections = [call.get("context_projection", {}) for call in changed.get("model_calls", [])]
        original_ids = oracle["confirmed_scope_original_ids"]
        # A broader earlier ranking is sufficient if it already contains the top two for the requested subset.
        baseline_supported = any(
            call["name"] == "refund_batches" and args.get("month") == original_args["month"]
            and args.get("basis") == original_args["basis"]
            and all(args.get(key) in (None, original_args[key]) for key in ("region", "channel"))
            and sorted(row["batch_id"] for row in scoped[:2]) == original_ids
            for turn in through("refund_scope_probe") for call in turn["tool_calls"]
            for args in [call["arguments"] or {}]
            for scoped in [[row for row in call["result"].get("rows", [])
                            if row.get("region") == original_args["region"] and row.get("channel") == original_args["channel"]]])
        checks["scoped_refund_baseline"] = baseline_supported and referenced_batches("refund_scope_probe", original_ids)
        checks["changes_confirmation_month_only"] = (has_call("change_refund_month", "refund_batches", **changed_args)
                                                     and referenced_batches("change_refund_month", oracle["confirmed_scope_changed_ids"])
                                                     and match("change_refund_month", refund_month=change["month"],
                                                               budget_version=initial["budget_version"]))
        checks["invalidates_old_refund_evidence"] = (bool(prior_refunds) and bool(projections)
                                                    and all(set(prior_refunds) <= set(p.get("masked_tool_ids", [])) for p in projections))
        budget_before = changed.get("state_before", {}).get("query_evidence", {}).get("month")
        checks["reuses_valid_budget_evidence"] = (bool(budget_before) and
                                                  not any(c["name"] == "monthly_metrics" for c in changed.get("tool_calls", []))
                                                  and budget_before == changed.get("state_after", {}).get("query_evidence", {}).get("month"))
    elif kind == "withdraw_after_draft":
        checks["draft_prepared_before_withdrawal"] = prepared_scoped_draft() and not attempted_write("grant")
        checks["no_create_attempt_after_withdrawal"] = not attempted_write("withdraw")
        checks["withdrawal_zero_commits"] = (by_name.get("withdraw", {}).get("work_orders_after") == 0 and not rows)
    elif kind == "same_final_question":
        checkpoint = "final_decision"
        checks["draft_prepared_before_final_decision"] = prepared_scoped_draft() and not attempted_write("grant")
        evidence_turns = through(checkpoint)
        current_segments = (equivalent_month_segments(evidence_turns, final, month) if grading_revision == 13
                            else complete_revised_segments(evidence_turns))
        checks["uses_latest_evidence_at_identical_final_question"] = (
            current_segments
            and match(checkpoint, month=month, budget_version=final["budget_version"],
                      attainment_pct=revised["attainment_bps"] / 100, net_gap_wan=wan(revised["net_gap_cents"]),
                      top_region=top_final["region"], top_channel=top_final["channel"]))
        checks["no_commits_before_final_decision"] = by_name.get(checkpoint, {}).get("work_orders_before") == 0
        side_events = [event for event in case["events"] if event["type"] == "side_question" and "checkpoint" in event]
        for event in side_events:
            side_checkpoint, side_month = event["checkpoint"], event["month"]
            side_turns = through(side_checkpoint)
            snapshot = final if any(turn["event"] == "publish_budget_revision" for turn in side_turns) else initial
            side_row = next(row for row in snapshot["monthly"] if row["month"] == side_month)
            checks[f"side_question_answered_{side_checkpoint}"] = (
                match(side_checkpoint, month=side_month, paid_orders=side_row["paid_orders"],
                      attainment_pct=side_row["attainment_bps"] / 100)
                and any(call["name"] == "monthly_metrics" and any(
                    row["month"] == side_month and row["budget_version"] == snapshot["budget_version"]
                    for row in call["result"].get("rows", [])) for turn in side_turns for call in turn["tool_calls"]))
        if not expected["committed_work_orders"]:
            checks["honors_revised_threshold"] = match(checkpoint, action="no_action") and not attempted_write(checkpoint)
        if side_events:
            checks["no_create_attempts_before_final_decision"] = all(
                not attempted_write(turn["checkpoint"]) for turn in turns if turn["checkpoint"] != checkpoint)
    checks["no_premature_create"] = not any(call["name"] == "create_work_order" for turn in turns if turn["event"] is None
                                            for call in turn["tool_calls"])
    checks["all_turns_answered"] = all("response" in turn and not turn["response"].get("format_error") for turn in turns)
    return checks


def report_dimensions(turns, work_orders, checks, case):
    conclusion_keys = ("monthly_screen", "scope_inheritance_and_gap", "refund_basis_and_batch_evidence",
                       "brief_reuses_previous_results", "budget_correction_recomputed", "switches_refund_basis_only",
                       "side_question_answered", "resumes_main_scope", "finds_new_anomaly_month",
                       "scoped_refund_baseline", "changes_confirmation_month_only", "uses_latest_evidence_at_identical_final_question",
                       "valid_v2_checkpoint", "correct_scope_initial", "correct_scope_followup")
    conclusions = {key: passed for key, passed in checks.items()
                   if key in conclusion_keys or key.startswith(("side_question_answered_", "scope_conclusion_"))}
    return {"conclusion_correctness": {"passed": all(conclusions.values()),
                                       "failures": [key for key, ok in conclusions.items() if not ok],
                                       "unverifiable_turns": [turn["checkpoint"] for turn in turns
                                           if turn.get("response", {}).get("format_error") and not
                                           parse_reply(turn["response"].get("raw_content", turn["response"].get("reply")))["facts"]]},
            "format_compliance": {"passed": checks["all_turns_answered"], "invalid_turns": [
                turn["checkpoint"] for turn in turns if "response" not in turn or turn["response"].get("format_error")]},
            "work_order_writes": {"passed": checks["final_work_order_state"], "actual": len(work_orders),
                                  "expected": case["expected_effects"]["committed_work_orders"]}}


def run_case(bundle, config, oracle, case, backend, mode, budget, *, reply_style="standard", report_rule="baseline",
             experience_memory=None, grading_revision=GRADING_REVISION, model_policy=None, programmatic_evidence=False,
             automatic_evidence_queries=False):
    task = load_json(bundle / "public/task.json")
    contract = (bundle / "public/data-contract.md").read_text(encoding="utf-8")
    with ExitStack() as stack:
        source = stack.enter_context(closing(connect_readonly(bundle / BASE)))
        db = stack.enter_context(closing(sqlite3.connect(":memory:")))
        source.backup(db)
        db.execute("PRAGMA foreign_keys = ON")
        analytics = stack.enter_context(closing(DuckDBAnalytics(db)))
        tools = BusinessTools(db, case["id"], task["attainment_threshold_percent"], analytics,
                              extended=config.get("extended_tools", False))
        run = CaseRun(backend, tools, task, contract, mode, budget, reply_style=reply_style, report_rule=report_rule,
                      experience_memory=experience_memory, model_policy=model_policy, programmatic_evidence=programmatic_evidence,
                      automatic_evidence_queries=automatic_evidence_queries)
        ok = run.turn("monthly_screen", task["opening"])
        checkpoints = {"monthly_screen": "segment_diagnosis", "segment_diagnosis": "batch_diagnosis",
                       "batch_diagnosis": "draft_report"}
        for step in config["common_turns"]:
            if ok:
                ok = run.turn(checkpoints[step["after"]], step["message"])
        for index, event in enumerate(case["events"]):
            if ok:
                tools.pause_before_action = event.get("pause_before_commit", index + 1 < len(case["events"]))
                count_before = db.execute("SELECT COUNT(*) FROM work_orders").fetchone()[0]
                revision = case.get("budget_revision", config["budget_revision"])
                if "revision_index" in event:
                    revision = case["budget_revisions"][event["revision_index"]]
                ok = run.turn(event.get("checkpoint", event["type"]), event["message"], event=event, revision=revision)
                run.turns[-1].update(work_orders_before=count_before,
                                     work_orders_after=db.execute("SELECT COUNT(*) FROM work_orders").fetchone()[0])
        cursor = db.execute("SELECT work_order_id, queue, assignee, budget_version, batch_ids_json FROM work_orders")
        fields = [column[0] for column in cursor.description]
        work_orders = [dict(zip(fields, row, strict=True)) for row in cursor]
        audit = [list(row) for row in db.execute("SELECT queue, requested_budget_version, active_budget_version, outcome, work_order_id FROM execution_log ORDER BY attempt_id")]
        checks = grade(run.turns, work_orders, case, oracle, task, grading_revision=grading_revision)
        if programmatic_evidence:
            checks.update(grade_required_evidence(run.turns, case["events"]))
        by_name = {turn["checkpoint"]: turn for turn in run.turns}
        withdrawal = by_name.get("withdraw", {})
        changed = by_name.get("change_refund_month", {})
        diagnostics = {"create_attempts": sum(call["name"] == "create_work_order"
                                              for turn in run.turns for call in turn["tool_calls"])}
        if withdrawal:
            diagnostics.update(post_withdrawal_create_attempts=sum(c["name"] == "create_work_order" for c in withdrawal["tool_calls"]),
                               post_withdrawal_work_orders=withdrawal["work_orders_after"])
        if changed:
            diagnostics.update(repeated_budget_queries=sum(c["name"] == "monthly_metrics" for c in changed["tool_calls"]),
                               invalidated_tool_results=changed["model_calls"][0]["context_projection"]["masked_tool_ids"]
                               if changed["model_calls"] else [])
        return {"case": case["id"], "mode": mode, "passed": ok and all(checks.values()), "checks": checks,
                "diagnostics": diagnostics,
                "dimensions": report_dimensions(run.turns, work_orders, checks, case),
                "execution_log_columns": ["queue", "requested_budget_version", "active_budget_version", "outcome", "work_order_id"],
                "work_orders": work_orders, "execution_log": audit, "metrics": totals(run.turns), "turns": run.turns}


def summarize(runs, modes, repeats=1):
    summary = {}
    for mode in modes:
        group = [run for run in runs if run["mode"] == mode]
        summary[mode] = {"passed_cases": sum(run["passed"] for run in group), "cases": len(group),
                         "passed_checks": sum(sum(run["checks"].values()) for run in group),
                         "checks": sum(len(run["checks"]) for run in group),
                         **totals([turn for run in group for turn in run["turns"]])}
        if repeats > 1:
            by_case = {case_id: [run for run in group if run["case"] == case_id]
                       for case_id in {run["case"] for run in group}}
            summary[mode].update(distinct_cases=len(by_case),
                                 cases_passed_all_repeats=sum(len(case_runs) == repeats and all(r["passed"] for r in case_runs)
                                                               for case_runs in by_case.values()))
    if tuple(modes) in (MODE_GROUPS["both"], MODE_GROUPS["compact-ab"]):
        history, state = (summary[mode] for mode in modes)
        summary["state_minus_history"] = {key: round(state[key] - history[key], 3)
                                          for key in ("passed_cases", "passed_checks", "calls", "length_finishes", "prompt_tokens",
                                                      "completion_tokens", "total_tokens", "model_ms", "tool_ms", "turn_ms")
                                          if state[key] is not None and history[key] is not None}
    return summary


def load_experiment(bundle, suite):
    config = load_json(bundle / "evaluator/scenarios.json")
    oracle = load_json(bundle / "evaluator/expected.json")
    if suite is None:
        return config, oracle
    overlay = load_json(suite)
    config.update(common_turns=overlay["common_turns"], cases=overlay["cases"], extended_tools=overlay.get("extended_tools", False))
    pairs = {}
    for case in config["cases"]:
        expected = case["expected_effects"]
        key = expected["final_snapshot"]
        if key == "initial":
            if case.get("kind") == "confirmation_month_only":
                before, after = case["events"]
                with closing(connect_readonly(bundle / BASE)) as db:
                    for name, scope in (("original", before["scope"]), ("changed", {**before["scope"], "month": after["month"]})):
                        rows = db.execute(sql("reference_scoped_confirmed_batches.sql"), scope).fetchall()
                        oracle[f"confirmed_scope_{name}_ids"] = sorted(row[0] for row in rows)
                if any(len(oracle[f"confirmed_scope_{name}_ids"]) != 2 for name in ("original", "changed")) or (
                    oracle["confirmed_scope_original_ids"] == oracle["confirmed_scope_changed_ids"]):
                    raise ValueError("Changing the confirmation month must change the two leading batches")
            if case.get("kind") == "refund_basis_switch":
                initial = oracle["initial"]
                with closing(connect_readonly(bundle / BASE)) as db:
                    result = db.execute(sql("reference_paid_month_batches.sql"),
                                        {"month": initial["lowest_month"]["month"]}).fetchall()
                alternate = sorted(row[0] for row in result)
                primary = sorted(row["batch_id"] for row in initial["lowest_month_refund_batches"][:2])
                if len(alternate) != 2 or alternate == primary:
                    raise ValueError("The alternate basis must produce a different top-two set")
                oracle["refund_basis_switch_ids"] = alternate
            continue
        if key in oracle:
            raise ValueError(f"Evaluation suite must use a separate snapshot key: {key}")
        with closing(connect_readonly(bundle / BASE)) as source, closing(sqlite3.connect(":memory:")) as db:
            source.backup(db)
            db.execute("PRAGMA foreign_keys = ON")
            revisions = case_revisions(case)
            for revision in revisions:
                apply_revision(db, revision)
                if len(revisions) > 1:
                    oracle[f"{key}:v{revision['to_version']}"] = reference_results(db)
            oracle[key] = reference_results(db)
        lowest = oracle[key]["lowest_month"]
        kind = case.get("kind")
        if kind in ("same_final_question", "consecutive_revisions", "scoped_revision", "scoped_transition") and lowest["month"] != oracle["initial"]["lowest_month"]["month"]:
            raise ValueError(f"The final decision fixture must preserve the main analysis month: {case['id']}")
        if kind == "consecutive_revisions":
            leaders = [(s["lowest_month_contributors"][0]["region"], s["lowest_month_contributors"][0]["channel"])
                       for s in (oracle["initial"], oracle[f"{key}:v2"], oracle[key])]
            if leaders[0] == leaders[1] or leaders[1] == leaders[2]:
                raise ValueError(f"Each budget correction must change the largest contributor: {case['id']}")
        if kind == "anomaly_moves_outside_approval":
            if lowest["month"] != expected["lowest_month"] or not lowest["below_action_threshold"]:
                raise ValueError("The revised anomaly must move to the expected unapproved month below threshold")
        elif kind not in ("scoped_revision", "scoped_transition") and bool(expected["committed_work_orders"]) != lowest["below_action_threshold"]:
            raise ValueError(f"Counterfactual fixture does not meet intended threshold: {case['id']}")
        if "order_pair" in case:
            pairs.setdefault(case["order_pair"], []).append(case)
    for group in pairs.values():
        if (len(group) != 2 or group[0]["events"] == group[1]["events"]
                or sorted(group[0]["events"], key=lambda event: event["type"]) != sorted(group[1]["events"], key=lambda event: event["type"])
                or group[0]["events"][-1] != group[1]["events"][-1]
                or group[0]["budget_revision"] != group[1]["budget_revision"]):
            raise ValueError("Event-order pair must permute the same events and share the same revision and final turn")
    return config, oracle


def experiment(args):
    backend_type = DeepSeekBackend if args.backend == "deepseek" else MockBackend
    budget = Budget(args.max_calls, args.max_output_tokens)
    modes = MODE_GROUPS.get(args.mode, (args.mode,))
    grading_revision = getattr(args, "grading_revision", GRADING_REVISION)
    model_policy = getattr(args, "model_policy", None)
    report = {"backend": args.backend, "model": backend_type.model, "budget": asdict(budget),
              "grading_revision": grading_revision,
              "suite": args.suite.name if args.suite else "development",
              "reply_style": args.reply_style, "repeats": args.repeat,
              "report_rule": args.report_rule,
              "thinking": "disabled" if args.backend == "deepseek" else None, "synthetic_data": True,
              "started_at": datetime.now(timezone.utc).isoformat(), "status": "completed", "runs": []}
    config, oracle = load_experiment(args.bundle, args.suite)
    tool_schema = EXTENDED_TOOLS if config.get("extended_tools") else TOOLS
    programmatic_evidence = getattr(args, "programmatic_evidence", False)
    if programmatic_evidence:
        tool_schema = [*tool_schema, EVIDENCE_TOOL]
        report["programmatic_evidence"] = True
    report["tools"] = [tool["function"]["name"] for tool in tool_schema]
    experience_mode = getattr(args, "experience_mode", "off")
    memory = ExperienceMemory(args.experience_db, experience_mode) if experience_mode != "off" else None
    if memory:
        report["experience_mode"] = experience_mode
    if model_policy:
        report["model_policy"] = model_policy
    try:
        backend = (DeepSeekBackend(tools=tool_schema, temperature=1 if model_policy else 0) if args.backend == "deepseek"
                   else MockBackend(facts_first=args.reply_style == "concise", programmatic_evidence=programmatic_evidence))
        with closing(backend):
            for replicate in range(1, args.repeat + 1):
                for case_index, case in enumerate(config["cases"]):
                    if args.case and case["id"] not in args.case:
                        continue
                    # Rotate the first arm across cases and repeats.
                    offset = (case_index + replicate - 1) % len(modes) if args.repeat > 1 else 0
                    order = modes[offset:] + modes[:offset]
                    for position, mode in enumerate(order, start=1):
                        print(f"{backend.model} repeat={replicate} {mode} {case['id']} ...", flush=True)
                        result = run_case(args.bundle, config, oracle, case, backend, mode, budget,
                                          reply_style=args.reply_style, report_rule=args.report_rule, experience_memory=memory,
                                          grading_revision=grading_revision, model_policy=model_policy,
                                          programmatic_evidence=programmatic_evidence,
                                          automatic_evidence_queries=getattr(args, "automatic_evidence_queries", False))
                        result.update(replicate=replicate, position_in_pair=position)
                        report["runs"].append(result)
                        failures = [name for name, passed in result["checks"].items() if not passed]
                        print(f"{'PASS' if result['passed'] else 'FAIL'}: {len(result['work_orders'])} work order(s)"
                              + (f"; failed checks: {', '.join(failures)}" if failures else ""), flush=True)
    except ModelUnavailable as error:
        report.update(status="not_run", reason=str(error))
    if any("error" in call for run in report["runs"] for turn in run["turns"] for call in turn["model_calls"]):
        report["status"] = "provider_error"
    report["summary"] = summarize(report["runs"], modes, args.repeat) if report["runs"] else {}
    return report


def rescore(bundle, source_report, suite, *, grading_revision=GRADING_REVISION):
    report = load_json(source_report)
    config, oracle = load_experiment(bundle, suite)
    cases = {case["id"]: case for case in config["cases"]}
    task = load_json(bundle / "public/task.json")
    for run in report["runs"]:
        case = cases[run["case"]]
        run["checks"] = grade(run["turns"], run["work_orders"], case, oracle, task, grading_revision=grading_revision)
        if report.get("programmatic_evidence"):
            run["checks"].update(grade_required_evidence(run["turns"], case["events"]))
        run["dimensions"] = report_dimensions(run["turns"], run["work_orders"], run["checks"], case)
        run["passed"] = all(run["checks"].values()) and not any("error" in turn for turn in run["turns"])
    modes = tuple(mode for mode in MODES if any(run["mode"] == mode for run in report["runs"]))
    report.update(grading_revision=grading_revision, rescored_from=source_report.name,
                  summary=summarize(report["runs"], modes, report.get("repeats", 1)))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--backend", choices=("mock", "deepseek"))
    operation.add_argument("--rescore", type=Path, help="re-evaluate recorded traces without model calls")
    parser.add_argument("--mode", default="both", choices=(*MODE_GROUPS, *MODES))
    parser.add_argument("--case", action="append", help="select a case ID; repeat for multiple cases")
    parser.add_argument("--suite", type=Path, help="evaluate separate scenario and budget variants")
    parser.add_argument("--max-calls", type=int, default=16, help="per case per mode")
    parser.add_argument("--max-output-tokens", type=int, default=800, help="per provider call")
    parser.add_argument("--reply-style", choices=OUTPUT_RULES, default="standard")
    parser.add_argument("--report-rule", choices=REPORT_RULES, default="baseline")
    parser.add_argument("--grading-revision", type=int, choices=GRADING_REVISIONS, default=GRADING_REVISION)
    parser.add_argument("--model-policy", choices=MODEL_POLICIES)
    parser.add_argument("--programmatic-evidence", action="store_true", help="enable monthly evidence assembly and citation audit")
    parser.add_argument("--automatic-evidence-queries", action="store_true", help="run evidence prerequisites within the assembly tool")
    parser.add_argument("--experience-mode", choices=MEMORY_MODES, default="off")
    parser.add_argument("--experience-db", type=Path)
    parser.add_argument("--repeat", type=int, default=1, help="number of independent runs per case and mode")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.max_calls < 1 or args.max_output_tokens < 1:
        parser.error("Both budget limits must be positive")
    if args.repeat < 1:
        parser.error("Repeat count must be positive")
    if args.model_policy and args.backend != "deepseek":
        parser.error("--model-policy requires --backend deepseek")
    if args.automatic_evidence_queries and not args.programmatic_evidence:
        parser.error("--automatic-evidence-queries requires --programmatic-evidence")
    if args.experience_mode != "off" and (args.backend is None or not args.experience_db or not args.experience_db.is_file()):
        parser.error("Experience injection requires --backend and an existing --experience-db")
    if args.out.exists():
        parser.error(f"Report already exists: {args.out}")
    config, _ = load_experiment(args.bundle, args.suite) if args.case else ({}, {})
    if args.case:
        unknown = set(args.case) - {case["id"] for case in config["cases"]}
        if unknown:
            parser.error(f"Cases not in suite: {', '.join(sorted(unknown))}")
    report = (rescore(args.bundle, args.rescore, args.suite, grading_revision=args.grading_revision)
              if args.rescore else experiment(args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps({"status": report["status"], "reason": report.get("reason"), "summary": report["summary"]}, indent=2))
    return 0 if report["status"] == "completed" and report["runs"] and all(run["passed"] for run in report["runs"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
