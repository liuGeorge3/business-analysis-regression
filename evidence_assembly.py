"""Assemble a report from observed monthly metric results and retain provenance."""

from decimal import Decimal
from itertools import product

from agent_tools import MONTH, SCOPE_FILTERS, tool, valid_month


ASSEMBLE_EVIDENCE = "assemble_evidence"
EVIDENCE_TOOL = tool(
    ASSEMBLE_EVIDENCE,
    "从本会话已查到的当前有效经营数据整理报告证据。只传 month 整理全盘和最大拖累；"
    "同时传 region 和 channel 整理该分组。若返回 missing_evidence，按 required_queries 补查后再整理。",
    {"month": MONTH, **SCOPE_FILTERS}, optional=tuple(SCOPE_FILTERS),
)
EVIDENCE_PROMPT = (
    "\n核对某月的全盘结论及最大拖累，或核对明确区域和渠道的指标时，优先调用 assemble_evidence 整理证据。"
    "只传月份表示全盘，同时传 region 和 channel 表示单一分组。按 required_queries 调用 monthly_metrics 补查；"
    "缺少全盘月度和完整分组时可以并行补查。补查后"
    "再调用 assemble_evidence。拿到 status=ready 后，把返回的 facts（含 evidence_id）写入最终 facts，正文用同一份结果。"
    "初步筛查最低月份、查退款批次、提交和核对工单仍使用各自的业务工具。"
)
REQUIRED_EVIDENCE_PROMPT = (
    "\n[本轮报告必须附证据] 先根据本轮和对话历史确定月份及是否为单一区域渠道，调用 assemble_evidence。"
    "如果返回 required_queries，先执行这些查询，再用原范围重新整理。报告只引用本轮成功整理的证据。"
)
SEGMENTS = frozenset(product(SCOPE_FILTERS["region"]["enum"], SCOPE_FILTERS["channel"]["enum"]))
REPORT_FIELDS = ("month", "budget_version", "attainment_pct", "net_gap_wan", "paid_gap_wan", "refund_impact_wan", "paid_orders")
ADDITIVE_FIELDS = ("planned_net_wan", "actual_net_wan", "net_gap_wan", "paid_gap_wan", "refund_impact_wan", "paid_orders")


def assemble_evidence(arguments, calls, *, evidence_id, budget_version, superseded):
    """Use trusted tool records to compile one month or one region-channel report."""
    try:
        month = valid_month(arguments.get("month"))
        region, channel = arguments.get("region"), arguments.get("channel")
        scope = None if region is None and channel is None else (region, channel)
        if arguments.keys() - {"month", "region", "channel"} or (scope is not None and scope not in SEGMENTS):
            raise ValueError("区域和渠道必须一起提供，或只传月份核对全盘")
    except (TypeError, ValueError) as error:
        return {"error": str(error)}

    monthly = segments = None
    for call in calls:
        result = call["result"]
        evidence = result.get("evidence")
        if call["name"] != "monthly_metrics" or not evidence or superseded(evidence):
            continue
        rows = [row for row in result["rows"] if row["month"] == month]
        if not rows:
            continue
        args = call["arguments"]
        if scope is not None:
            if (args.get("region"), args.get("channel")) == scope and len(rows) == 1:
                row = rows[0]
                return report(evidence_id, row, row, scope, budget_version, {"scoped_segment": source(call, row)})
            continue
        if any(row["budget_version"] != budget_version for row in rows):
            continue
        if args.get("region") is not None or args.get("channel") is not None:
            continue
        if monthly is None and args["group_by"] == "month" and len(rows) == 1:
            monthly = rows[0], call
        if segments is None and args["group_by"] == "segment" and len(rows) == len(SEGMENTS) and {
                (row["region"], row["channel"]) for row in rows} == SEGMENTS:
            segments = rows, call
        if monthly and segments:
            break

    query = {"start_month": month, "end_month": month}
    if scope is not None:
        return {"status": "missing_evidence", "required_queries": [
            {**query, "group_by": "segment", "region": region, "channel": channel}]}
    if monthly is None or segments is None:
        return {"status": "missing_evidence", "required_queries": [
            {**query, "group_by": group} for group, observed in (("month", monthly), ("segment", segments))
            if observed is None]}

    row, month_call = monthly
    rows, segment_call = segments
    if any(sum(Decimal(str(segment[key])) for segment in rows) != Decimal(str(row[key])) for key in ADDITIVE_FIELDS):
        return {"status": "inconsistent_evidence", "error": "全盘与分组汇总不一致"}
    top = min(rows, key=lambda segment: (Decimal(str(segment["net_gap_wan"])), segment["region"], segment["channel"]))
    return report(evidence_id, row, top, scope, budget_version,
                  {"whole_month": source(month_call, row), "top_segment": source(segment_call, top)})


def source(call, row):
    evidence = call["result"]["evidence"]
    return {"tool_call_id": call["id"], "query": call["arguments"],
            "source_budget_version": evidence.get("source_budget_version", row["budget_version"]),
            "source_tool_call_id": evidence.get("reused_from_tool_call_id", call["id"])}


def report(evidence_id, row, top, scope, budget_version, sources):
    facts = {key: row[key] for key in REPORT_FIELDS}
    facts.update(budget_version=budget_version, top_region=top["region"], top_channel=top["channel"], evidence_id=evidence_id)
    return {"status": "ready", "scope": "whole_month" if scope is None else "scoped_segment",
            "facts": facts, "sources": sources,
            **({"top_segment": {key: top[key] for key in ("region", "channel", "net_gap_wan", "attainment_pct")}}
               if scope is None else {})}


def check_evidence_binding(tool_calls, facts):
    assemblies = [call for call in tool_calls if call["name"] == ASSEMBLE_EVIDENCE]
    bundles = {call["id"]: call["result"]["facts"] for call in assemblies if call["result"].get("status") == "ready"}
    citation = facts.get("evidence_id")
    if not bundles and citation is None:
        return {"status": "no_ready_evidence"} if assemblies else None
    if not isinstance(citation, str) or citation not in bundles:
        return {"status": "missing_current_evidence_id", "ready_ids": list(bundles)}
    mismatched = [key for key, value in bundles[citation].items()
                  if facts.get(key) != value or isinstance(facts.get(key), bool)]
    return {"status": "facts_mismatch" if mismatched else "verified", "evidence_id": citation, "mismatched_fields": mismatched}


def fill_evidence_fields(tool_calls, reply):
    """Attach evidence fields only when model-provided values agree with the chosen bundle."""
    if reply.get("format_error"):
        return {}
    facts = reply["facts"]
    ready = {call["id"]: call["result"]["facts"] for call in tool_calls
             if call["name"] == ASSEMBLE_EVIDENCE and call["result"].get("status") == "ready"}
    citation = facts.get("evidence_id")
    if "evidence_id" not in facts and len(ready) == 1:
        citation = next(iter(ready))
    bundle = ready.get(citation) if isinstance(citation, str) else None
    if not bundle or any(key in facts and (facts[key] != value or isinstance(facts[key], bool)) for key, value in bundle.items()):
        return {}
    return {key: value for key, value in bundle.items() if key not in facts}


def grade_required_evidence(turns, events):
    expected = sum(bool(event.get("require_report_evidence")) for event in events)
    if not expected:
        return {}
    required = [turn for turn in turns if turn.get("requires_report_evidence")]
    return {"required_report_evidence": len(required) == expected and all(
        turn.get("evidence_binding", {}).get("status") == "verified" for turn in required)}
