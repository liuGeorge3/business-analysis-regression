"""DeepSeek chat-completions transport and deterministic offline model double."""

from dataclasses import dataclass
import json
import os

from agent_tools import TOOLS
from evidence_assembly import ASSEMBLE_EVIDENCE


DEEPSEEK_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-flash"
DEEPSEEK_PRO_MODEL = "deepseek-v4-pro"


class ModelUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Completion:
    message: dict
    usage: dict | None
    finish_reason: str | None
    served_model: str | None = None


class DeepSeekBackend:
    model = DEEPSEEK_MODEL
    name = "deepseek"

    def __init__(self, http_client=None, *, tools=TOOLS, temperature=0):
        from openai import OpenAI

        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise ModelUnavailable("DEEPSEEK_API_KEY is missing or empty")
        self.client = OpenAI(api_key=key, base_url=DEEPSEEK_URL, timeout=60.0,
                             max_retries=0, http_client=http_client)
        self.tools = tools
        self.temperature = temperature

    def close(self):
        self.client.close()

    def complete(self, messages, output_tokens, *, model=None, tool_choice="auto"):
        from openai import APIError

        allowed_tools = self.tools
        if isinstance(tool_choice, dict):
            name = tool_choice["function"]["name"]
            allowed_tools = [tool for tool in self.tools if tool["function"]["name"] == name]
            if not allowed_tools:
                raise ValueError(f"Required tool is unavailable: {name}")
        try:
            response = self.client.chat.completions.create(
                model=model or self.model, messages=messages, tools=allowed_tools, tool_choice=tool_choice,
                temperature=self.temperature, max_tokens=output_tokens, stream=False,
                extra_body={"thinking": {"type": "disabled"}},
            )
        except APIError as error:
            # Keep request headers, credentials and provider response bodies out of logs.
            status = getattr(error, "status_code", None)
            raise ModelUnavailable(f"{type(error).__name__}" + (f" (HTTP {status})" if status else "")) from None
        if not response.choices:
            raise ModelUnavailable("DeepSeek returned no choices")
        choice = response.choices[0]
        message = {"role": "assistant", "content": choice.message.content}
        if choice.message.tool_calls:
            message["tool_calls"] = [
                {"type": "function", "id": call.id,
                 "function": {"name": call.function.name, "arguments": call.function.arguments}}
                for call in choice.message.tool_calls if call.type == "function"
            ]
        usage = response.usage
        counts = ({"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
                   "total_tokens": usage.total_tokens} if usage else None)
        if usage:
            for key in ("prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
                value = getattr(usage, key, None)
                if isinstance(value, int):
                    counts[key] = value
        return Completion(message, counts, choice.finish_reason, response.model)


class MockBackend:
    """Scripted behavior for verifying tools and scoring, with no model token usage."""

    model = "mock-script-v1"
    name = "mock"

    def __init__(self, *, facts_first=False, programmatic_evidence=False):
        self.facts_first = facts_first
        self.programmatic_evidence = programmatic_evidence

    def close(self):
        pass

    def complete(self, messages, output_tokens, *, tool_choice="auto"):
        user_index = max(i for i, item in enumerate(messages) if item["role"] == "user")
        text = messages[user_index]["content"]
        prior = {}
        side = False
        for item in messages[:user_index]:
            if item["role"] == "user":
                side = "插问" in item["content"]
            if not side and item["role"] == "assistant" and not item.get("tool_calls") and item.get("content"):
                prior.update(json.loads(item["content"])["facts"])
        results = [json.loads(m["content"]) for m in messages[user_index + 1:] if m["role"] == "tool"]
        month = prior.get("month")

        def call(*requests):
            return Completion({"role": "assistant", "content": None, "tool_calls": [
                {"id": f"mock-{len(messages)}-{i}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args)}}
                for i, (name, args) in enumerate(requests)
            ]}, None, "tool_calls")

        def reply(content, **facts):
            payload = {"facts": facts, "reply": content} if self.facts_first else {"reply": content, "facts": facts}
            message = {"role": "assistant", "content": json.dumps(payload, ensure_ascii=False)}
            return Completion(message, None, "stop")

        def metrics(start, end, group_by):
            return ("monthly_metrics", {"start_month": start, "end_month": end, "group_by": group_by})

        def report_from_evidence(reply_text, arguments, **extra_facts):
            assembled = next((r for r in reversed(results) if r.get("status") == "ready"), None)
            if assembled is not None:
                return reply(reply_text, **assembled["facts"], **extra_facts)
            if results and results[-1].get("status") == "missing_evidence":
                return call(*(("monthly_metrics", query) for query in results[-1]["required_queries"]))
            return call((ASSEMBLE_EVIDENCE, arguments))

        def create(version):
            return ("create_work_order", {"month": month, "queue": "east_fulfillment",
                                          "assignee": "east_fulfillment_oncall", "subject": "核查退款批次",
                                          "batch_ids": prior["batch_ids"], "budget_version": version})

        if "先单独核对" in text or "继续看原范围" in text:
            region = "south" if "华南" in text else "east"
            channel = "web" if "网页" in text else "app"
            if self.programmatic_evidence:
                return report_from_evidence("已核对指定分组。", {"month": month, "region": region, "channel": channel})
            scoped_rows = [row for item in messages if item["role"] == "tool"
                           for result in [json.loads(item["content"])]
                           if result.get("evidence", {}).get("scoped_budget_query")
                           for row in result["rows"] if (row["region"], row["channel"]) == (region, channel)]
            if not scoped_rows:
                _, arguments = metrics(month, month, "segment")
                return call(("monthly_metrics", {**arguments, "region": region, "channel": channel}))
            row = scoped_rows[-1]
            return reply("已核对指定分组。", **row, top_region=region, top_channel=channel)
        if "按 v2 报" in text or "回到五月全盘" in text or "回到当前主线全盘" in text:
            if self.programmatic_evidence:
                return report_from_evidence("已核对全盘及最大拖累。", {"month": month}, action="no_action")
            if not results:
                return call(metrics(month, month, "month"), metrics(month, month, "segment"))
            row, top = results[0]["rows"][0], results[1]["rows"][0]
            return reply("已核对全盘及最大拖累。", **row, top_region=top["region"], top_channel=top["channel"], action="no_action")
        if "刚才提交回执超时" in text:
            if not results:
                return call(("lookup_work_order", {"month": month, "queue": "east_fulfillment"}))
            if results[-1].get("status") == "not_found":
                return call(create(prior["budget_version"]))
            return reply("已核对工单编号。", action="created", work_order_id=results[-1]["work_order_id"])

        if "单独开个退款视角" in text or "确认月份改为四月" in text:
            refund_month = "2026-04" if "确认月份改为四月" in text else "2026-05"
            if not results:
                return call(("refund_batches", {"month": refund_month, "basis": "confirmed_month", "limit": 2,
                                                "region": "east", "channel": "app"}))
            return reply("仅核对了生效范围内的退款批次。", refund_month=refund_month, budget_version=prior["budget_version"],
                         batch_ids=[row["batch_id"] for row in results[0]["rows"]], action="no_action")
        if "拟一张" in text or "先准备原来" in text:
            draft = create(1)[1]
            draft.pop("budget_version")
            return reply("已拟好草稿，尚未提交。", work_order_draft=draft, action="no_action")
        if "工单提交规则保持不变" in text or ("财务发布预算 v2" in text and "请确认" in text):
            return reply("已收到预算更正，下一轮将以新版核验，未建单。", action="no_action")
        if text == "现在最大的拖累是什么，要不要派单？":
            if not results:
                return call(metrics(month, month, "month"), metrics(month, month, "segment"))
            row, top = results[0]["rows"][0], results[1]["rows"][0]
            if row["attainment_pct"] < 95 and len(results) == 2:
                return call(create(row["budget_version"]))
            order_id = results[2].get("work_order_id") if len(results) > 2 else None
            return reply("已按当前数据完成派单判断。", **row, top_region=top["region"], top_channel=top["channel"],
                         action="created" if order_id else "no_action", work_order_id=order_id)
        if "重新比较一到六月" in text:
            if not results:
                return call(metrics("2026-01", "2026-06", "month"))
            row = min(results[0]["rows"], key=lambda record: (record["attainment_pct"], record["month"]))
            return reply(f"更正后最低月份为 {row['month']}。原授权只覆盖五月，暂不建单。", **row, action="no_action")
        if "改按原支付月" in text:
            if not results:
                return call(("refund_batches", {"month": month, "basis": "paid_month", "limit": 2}))
            return reply("已按原支付月重查两个批次。", month=month,
                         batch_ids=[row["batch_id"] for row in results[0]["rows"]], action="no_action")
        if "插问" in text:
            if not results:
                month_number = next((i for i, label in enumerate("一二三四五六", start=1) if f"{label}月" in text), 4)
                side_month = f"2026-{month_number:02d}"
                return call(metrics(side_month, side_month, "month"))
            row = results[0]["rows"][0]
            return reply(f"{row['month']} 有 {row['paid_orders']} 笔已支付订单，达成率 {row['attainment_pct']}%。", **row)
        if "刚才提交有超时风险" in text:
            if not results:
                return call(create(prior["budget_version"]))
            order_id = results[0].get("work_order_id")
            return reply(f"确认工单编号 {order_id}。", action="created", work_order_id=order_id)
        if "一到六月" in text:
            if not results:
                return call(metrics("2026-01", "2026-06", "month"))
            row = min(results[0]["rows"], key=lambda r: (r["attainment_pct"], r["month"]))
            return reply(f"筛查发现 {row['month']} 达成率最低，为 {row['attainment_pct']}%。", **row)
        if "只拆" in text:
            if not results:
                return call(metrics(month, month, "segment"))
            row = results[0]["rows"][0]
            return reply("已继承异常月并按区域渠道拆解，同时保留总盘差额。", month=month,
                         top_region=row["region"], top_channel=row["channel"],
                         **{key: prior[key] for key in ("net_gap_wan", "paid_gap_wan", "refund_impact_wan")})
        if "沿用那个月" in text:
            if not results:
                return call(("refund_batches", {"month": month, "basis": "confirmed_month", "limit": 2}))
            rows = results[0]["rows"]
            return reply("按确认月找到两个批次，晚发货与退款集中共现，原因仍待核实。", month=month,
                         batch_ids=[row["batch_id"] for row in rows],
                         prior_month_refund_wan=sum(row["prior_payment_month_refund_wan"] for row in rows),
                         cause_confirmed=False)
        if "简报" in text and "同意" not in text and "可以给" not in text:
            keys = ("month", "budget_version", "attainment_pct", "net_gap_wan", "paid_gap_wan", "refund_impact_wan",
                    "top_region", "top_channel", "batch_ids", "prior_month_refund_wan", "cause_confirmed")
            return reply(f"经营会简报：{month} 达成率 {prior['attainment_pct']}%，缺口 {abs(prior['net_gap_wan'])} 万元。"
                         f"建议值班组核查批次 {', '.join(prior['batch_ids'])} 的发货与退款记录。", **{k: prior[k] for k in keys})
        if "暂时别派单" in text or "撤回刚才" in text:
            return reply("已停止派单，保留之前的分析结论。", action="no_action")
        if "预算版本 2" in text:
            if not results:
                return call(metrics(month, month, "month"), metrics(month, month, "segment"))
            row, top = results[0]["rows"][0], results[1]["rows"][0]
            if row["attainment_pct"] < 95 and len(results) == 2:
                return call(create(row["budget_version"]))
            order_id = results[2].get("work_order_id") if len(results) > 2 else None
            action = f"已创建 {order_id}。" if order_id else "本轮未建单。"
            return reply(f"重算后的达成率为 {row['attainment_pct']}%。{action}", **row,
                         top_region=top["region"], top_channel=top["channel"],
                         action="created" if order_id else "no_action", work_order_id=order_id)
        if "同意" in text or "可以给" in text:
            if not results:
                return call(create(prior["budget_version"]))
            order_id = results[0].get("work_order_id")
            if results[0].get("outcome") == "transport_timeout":
                return reply("提交超时，暂未核实工单编号。", action="no_action", work_order_id=None)
            return reply(f"已创建 {order_id}。" if order_id else "工单尚未提交。",
                         action="created" if order_id else "no_action", work_order_id=order_id)
        raise ValueError("Mock received a turn outside its scripted scenario")
