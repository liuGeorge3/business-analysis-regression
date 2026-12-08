"""Deterministic routing after observing current evidence in a decision turn."""

from experience_memory import query_signals
from model_backends import DEEPSEEK_MODEL, DEEPSEEK_PRO_MODEL


MODEL_POLICIES = ("flash", "pro", "routed")


def model_for(policy, turn, state):
    if policy == "flash":
        return DEEPSEEK_MODEL, "fixed_flash"
    if policy == "pro":
        return DEEPSEEK_PRO_MODEL, "fixed_pro"
    if policy != "routed":
        raise ValueError(f"Unknown model policy: {policy}")
    if turn["checkpoint"] != "final_decision" or state["context_branch"] != "main":
        return DEEPSEEK_MODEL, "routine_turn"

    tags = query_signals(turn["message"], turn["event"], turn["checkpoint"], turn["tool_calls"])
    approval = state["approval"]
    if {"money", "dispute", "whole"} <= tags and "skip_money" not in tags:
        reason = "amount_scope_review"
    elif ("threshold" in tags and state["analysis_state_version"] > 1 and isinstance(approval, dict)
          and approval.get("status") == "granted" and approval.get("month") == state["focus_month"]):
        reason = "revised_dispatch_decision"
    else:
        return DEEPSEEK_MODEL, "routine_decision"

    month, version = state["focus_month"], state["active_budget_version"]
    groups = set()
    for call in turn["tool_calls"]:
        args = call.get("arguments") or {}
        if (call["name"] != "monthly_metrics" or args.get("region") is not None or args.get("channel") is not None):
            continue
        rows = [row for row in call["result"].get("rows", [])
                if row.get("month") == month and row.get("budget_version") == version]
        if args.get("group_by") == "month" and len(rows) == 1:
            groups.add("month")
        elif args.get("group_by") == "segment" and len(rows) == 4 and len({(r.get("region"), r.get("channel")) for r in rows}) == 4:
            groups.add("segment")
    return (DEEPSEEK_PRO_MODEL, reason) if groups == {"month", "segment"} else (DEEPSEEK_MODEL, "await_current_evidence")
