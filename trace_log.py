"""轨迹日志：把一轮问答的每一步，写成一行 JSON。

为什么需要它：
    现在 `run_agent` 里的 `[第N步] ...` 打印是给人眼看的，窗口一关就没了。
    结果是：用户说「昨天那道题答错了」，你只能重跑一遍 —— 而 agent 不走同一条路，
    重跑看到的是另一次检索。**不能复现的问题，约等于不能修。**

    日志和 print 的区别不是格式，是读者：
        print  给眼睛看，一次一屏，过期作废；
        日志   给程序读，能 grep、能聚合、能对比两次改动。

为什么文件名不叫 trace.py：
    `trace` 是 Python 标准库的模块名，同名会让 import 拿到标准库那个。

设计上的两条硬规矩：
    1. 记录失败绝不能让主流程挂掉。磁盘满、权限错，问答照样要能答完。
    2. 答什么都要有 turn 号，一轮的几行靠它串起来。

一行长这样：
    {"ts": "...", "turn": "8f3a1c2b", "session": "cli", "mode": "agent",
     "step": 2, "act": "tool_blocked", "query": "办公场所配套设施 公司福利",
     "reason": "dup_fp", "ms": 8}
"""

import json
import os
import time
import uuid
from datetime import datetime

# 日志目录。相对路径，跟项目一起走。
TRACE_DIR = "logs"

# 总开关。关掉之后所有记录变成空操作 —— 压测或者不想留痕时用。
TRACE_ENABLED = True

# 答案只存开头这么多字。
# 为什么不全存：轨迹文件是拿来排查和统计的，不是拿来备份对话的。
# 全文既占地方，也可能把不该留的内容留在磁盘上。
ANSWER_HEAD = 200


class TurnTrace:
    """一轮问答的轨迹。用 with 或者手动 save() 结束。"""

    def __init__(self, question, mode, session="cli"):
        self.turn_id = uuid.uuid4().hex[:8]
        self.session = session
        self.mode = mode
        self.question = question
        self.rows = []
        self._t0 = time.perf_counter()

    # ---- 内部 ----
    def _ms(self):
        """从这一轮开始到现在的毫秒数。

        用它而不是每步单独计时，是因为排查问题时更关心
        「第 2 步是在第 1200 毫秒发生的」，而不是「第 2 步花了 8 毫秒」。
        两个都要：累计时间在这里，单步耗时的差可以事后算。
        """
        return int((time.perf_counter() - self._t0) * 1000)

    def add(self, act, step=0, **fields):
        if not TRACE_ENABLED:
            return None
        row = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "turn": self.turn_id,
            "session": self.session,
            "mode": self.mode,
            "step": step,
            "act": act,
            "ms": self._ms(),
        }
        row.update(fields)
        self.rows.append(row)
        return row

    # ---- 各动作 ----
    def start(self):
        """第一行：这一轮从哪来、问的是什么。

        问题只留前 120 字。它是排查的索引，不是内容归档。
        """
        return self.add("start", question=self.question[:120])

    def retrieve(self, query, hits, gate, step=0, **extra):
        """一次检索的结果。hits 是块数，gate 是最高相似度。"""
        return self.add(
            "retrieve", step=step, query=query,
            hits=len(hits) if hits else 0,
            gate=round(float(gate), 3) if gate is not None else None,
            **extra,
        )

    def tool_call(self, step, query, fp, hits, chars, ms, gate=None):
        """模型递了一次单子，并且真的执行了。"""
        return self.add(
            "tool_call", step=step, query=query,
            hits=hits, chars=chars, cost_ms=ms, gate=gate,
            fp=(fp or "")[:80],
        )

    def tool_blocked(self, step, query, reason, cost_ms=0):
        """模型递了单子，但被代码拦下没执行。

        reason 用固定短词，方便统计：
            dup_query   问法重复
            dup_fp      结果指纹重复
            budget      次数或 token 到顶
            bad_args    参数不是合法 JSON
        """
        return self.add(
            "tool_blocked", step=step, query=query,
            reason=reason, cost_ms=cost_ms,
        )

    def model_call(self, step, tokens=0, **extra):
        return self.add("model_call", step=step, tokens=tokens, **extra)

    def route(self, name, **extra):
        """这一轮走了哪条路：agent / rag / reject。"""
        return self.add("route", route=name, **extra)

    def final(self, answer, tokens=0, steps=0):
        self.add(
            "final",
            chars=len(answer or ""),
            tokens=tokens,
            steps=steps,
            answer_head=(answer or "")[:ANSWER_HEAD],
        )
        return self.save()

    # ---- 落盘 ----
    def save(self):
        """写进 logs/trace-YYYY-MM-DD.jsonl，追加模式。

        返回文件路径；关掉或失败返回 None。
        **任何异常都吞掉**：日志是旁路，不能因为写不进去就让问答失败。
        这是第一次做日志最常见的坑 —— 磁盘满了，整个服务停了。
        """
        if not TRACE_ENABLED or not self.rows:
            return None
        try:
            os.makedirs(TRACE_DIR, exist_ok=True)
            path = os.path.join(
                TRACE_DIR, f"trace-{datetime.now():%Y-%m-%d}.jsonl"
            )
            with open(path, "a", encoding="utf-8") as f:
                for row in self.rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return path
        except Exception:                          # noqa: BLE001
            return None
