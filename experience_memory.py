"""Persist verified business strategies and select them at decision checkpoints."""

from contextlib import closing
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3


MEMORY_MODES = ("off", "all", "retrieve")
MEMORY_HEADER = "\n\n[经回归验证的历史策略，按当前会话证据执行]\n"
DECISION_CHECKPOINTS = {"final_decision", "scope_after", "scope_followup", "check_receipt"}
SIGNALS = {
    "money": ("金额", "净差额", "净缺口", "元", "货值", "尾数", "小数", "舍入", "账面差", "分毫"),
    "structured": ("facts", "结构化", "下游", "接口", "核账程序", "机器读取", "对账系统"),
    "skip_money": ("金额不用列", "不报金额", "金额先不核", "先不核金额", "不用核对金额", "只给达成率"),
    "dispute": ("对不上", "争议", "不一致", "尾数", "差几块", "少了", "舍入", "精度", "对账"),
    "whole": ("全盘", "总盘", "全站", "全部订单"),
    "segment": ("按区域", "按渠道", "分组", "最大拖累", "华东", "华南", "网页", "app"),
    "threshold": ("95%", "阈值", "派单线", "要不要派单", "是否提交"),
    "receipt": ("回执", "查不到", "超时", "重试", "工单编号"),
    "wait_for_confirmation": ("等我", "下一轮", "先查", "核查回执", "查不到"),
    "refund_basis": ("退款确认月", "确认退款", "原支付月", "按支付月", "退款批次"),
    "approval_changed": ("撤回授权", "撤权", "授权月份", "原授权", "超出授权"),
}


@dataclass(frozen=True)
class Experience:
    id: str
    version: int
    required: tuple[str, ...]
    preferred: tuple[str, ...]
    excluded: tuple[str, ...]
    instruction: str
    source: str
    verification: str
    verified_cases: int


def write_experiences(path, experiences):
    """Publish reviewed strategies transactionally, retaining earlier revisions."""
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS experience (
                       id TEXT NOT NULL, version INTEGER NOT NULL, payload TEXT NOT NULL,
                       PRIMARY KEY (id, version))""")
        db.execute("BEGIN IMMEDIATE")
        for entry in experiences:
            conditions = set(entry.required) | set(entry.preferred) | set(entry.excluded)
            if (entry.version < 1 or entry.verified_cases < 1 or not entry.required or conditions - SIGNALS.keys()
                    or not all((entry.id, entry.instruction.strip(), entry.source, entry.verification))):
                raise ValueError(f"Invalid or unverified experience: {entry.id}")
            payload = json.dumps(asdict(entry), ensure_ascii=False, sort_keys=True)
            existing = db.execute("SELECT payload FROM experience WHERE id=? AND version=?",
                                  (entry.id, entry.version)).fetchone()
            if existing:
                if existing[0] != payload:
                    raise ValueError(f"Publish a new version for {entry.id}")
            else:
                db.execute("INSERT INTO experience VALUES (?, ?, ?)", (entry.id, entry.version, payload))


def query_signals(text, event, checkpoint, tool_calls):
    text = text.lower()
    tags = {name for name, aliases in SIGNALS.items() if any(alias in text for alias in aliases)}
    outcomes = [call.get("result", {}).get("outcome") for call in tool_calls if call["name"] == "create_work_order"]
    if checkpoint == "check_receipt" or "transport_timeout" in outcomes:
        tags.add("receipt")
    if event == "withdraw":
        tags.add("approval_changed")
    return tags


class ExperienceMemory:
    def __init__(self, path, mode, *, limit=2):
        if mode not in ("all", "retrieve") or limit < 1:
            raise ValueError("Invalid experience mode or retrieval limit")
        self.mode, self.limit = mode, limit
        with closing(sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)) as db:
            self.entries = tuple(Experience(**json.loads(payload)) for payload, in db.execute("""
                SELECT e.payload FROM experience e
                INNER JOIN (SELECT id, MAX(version) AS version FROM experience GROUP BY id) active USING (id, version)
                ORDER BY e.id"""))

    def select(self, turn):
        if turn["checkpoint"] not in DECISION_CHECKPOINTS:
            return None
        tags = query_signals(turn["message"], turn["event"], turn["checkpoint"], turn["tool_calls"])
        eligible = [entry for entry in self.entries if set(entry.required) <= tags and not tags.intersection(entry.excluded)]
        ranked = sorted(eligible, key=lambda entry: (-len(set(entry.required)), -len(tags.intersection(entry.preferred)),
                                                     -entry.verified_cases, entry.id))
        selected = self.entries if self.mode == "all" else ranked[:self.limit]
        payload = (MEMORY_HEADER + "\n".join(f"- [{entry.id}@{entry.version}] {entry.instruction}" for entry in selected)
                   if selected else "")
        return payload, {"mode": self.mode, "signals": sorted(tags), "eligible": [entry.id for entry in ranked],
                         "selected": [entry.id for entry in selected], "injected_chars": len(payload)}
