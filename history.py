# -*- coding: utf-8 -*-
"""
history.py —— 多轮对话的上下文管理（v5）

============================================================
它解决什么问题
============================================================
v4 及以前，main.py 里只有一个 messages 列表：

    messages.append(用户问题)
    messages.append(模型回答)

只增不减。于是有两个后果：

    一、钱。第 30 轮时，每问一句都要把前 29 轮重发一遍。
    二、质量（更严重）。历史里堆着几十条不相关对话，
        模型分不清哪条是这轮该用的，会从历史里"捡"一句凑答案，
        还说得像是查到的。

============================================================
它做了什么（三件事，按重要性）
============================================================
1. 滑动窗口   只把最近 WINDOW_TURNS 轮原文发给模型。
              更早的移出上下文 —— 这里有个关键词：「移出」，不是「删掉」。

2. 压缩       被挤出窗口的轮次，交给模型压成两样东西：
                  summary  一段叙述（保住来龙去脉）
                  facts    键值对（保住精确值：单号、金额、日期、人名）
              这两样必须都能存在，因为它们解决的不是同一件事 ——
              摘要会让"5 万"漂移成"5 千"，而事实不会，它只是搬运。

3. 分级       事实带 scope：user（跨话题永远有效，比如过敏史）
                           topic（只跟当前话题有关，换话题就作废）
              这条对应面试里的"用户级事实永不清空，话题级事实可归档"。

============================================================
三个刻意的设计决定，面试时能讲
============================================================
① 摘要和事实是**一次调用出两个输出**，不是两次调用。
   理由：两者都读同一段原文，互不依赖。有依赖才必须串，
   没依赖就可以合并 —— 省一次往返（几百毫秒）。

② 摘要**增量重写**，事实**只追加不重写**。
   摘要是"摘要的摘要"，反复压缩会漂移，这是它必须付的代价；
   事实库从不被重写，所以精确值不受漂移影响。
   这是分工，不是重复：摘要承载可能失真的叙述，事实承载一个字都不能错的值。

③ 压缩失败时**不丢历史**，退回规则压缩（截断原文拼接）。
   压缩是一次额外的模型调用，它就是个新的故障点。
   一个"为了省 token 而丢历史"的优化，是负收益。

============================================================
没做的部分（诚实说明，别在面试里说做了）
============================================================
- 记忆检索：把全部历史建向量库、按相关性捞回。没做，因为要多养一套索引，
  而且本项目历史量小，滑动窗口够用。
- 自动话题重置：靠语义漂移检测触发。没做，因为要每轮多算一次相似度，
  而且误判代价大（用户只是"顺便插一句"，你一重置就把上下文搞丢了）。
  现在只提供 /reset 手动重置。
"""

import json
import re

# ============================================================
# 配置
# ============================================================

# 窗口保留几轮原文。一轮 = 一问 + 一答。
#
# 为什么是 3：多轮对话里的追问，指代几乎全部指向最近一轮
# （"那它的缺点呢"、"再具体点"、"为什么"）。
# 距离越远，指代关系越弱。3 轮 ≈ 900 字，够覆盖指代链，
# 又不至于让历史盖过当轮的检索资料。
WINDOW_TURNS = 3

# 攒够几轮被挤出的对话，才做一次压缩调用。
#
# =1 表示一挤出就压（延迟均摊最好，但调用次数多）。
# 设大一点可以把几次压缩合并成一次，省往返，代价是这段时间里
# 那段历史处于"未压缩"状态（不丢，但也不在上下文里）。
COMPRESS_BATCH = 1

# 压缩时 summary 的字数上限（写进 prompt，模型不一定严格守）
SUMMARY_MAX_CHARS = 150

# 压缩用的 temperature。抽取任务要的是稳定复现，不是文采。
COMPRESS_TEMPERATURE = 0.0

# 事实库上限。超了先丢最旧的 topic 级，user 级尽量保 ——
# 事实不能无限长，否则等于换了个地方堆历史。
# 这个上限是"二次筛选"的最简版本：不判断重要性，只按 scope 和到达顺序。
MAX_FACTS = 12

_COMPRESS_SYSTEM = (
    "你负责压缩一段对话历史。严格只读输入，不许补充、推断、评价。\n"
    "只输出一个 JSON 对象，不要 markdown 代码块，不要任何解释文字：\n"
    '{"summary": "叙述性压缩，最多 %d 字",\n'
    ' "facts": [{"k": "字段名", "v": "值", "scope": "user 或 topic"}]}\n'
    "规则：\n"
    "1. summary 只记两件事：用户说了什么（诉求、补充的信息）、这一轮确定了什么结论。\n"
    "   不要复述助手是怎么查的（查到了几块、哪块没有、建议去找谁确认），\n"
    "   这些过程信息对后续对话没有价值，写进去反而会误导。\n"
    "2. facts 只从【用户】说的话里提取，**绝对不要从【助手】的回答里提取**。\n"
    "   助手说的内容来自知识库，下一轮重新检索就有，存下来只会变成二手转述\n"
    "   （而二手转述会失真，还会被误当成用户的诉求）。\n"
    "3. 数字、编号、金额、日期、人名，原样搬进 facts，不要改写、不要换算、不要四舍五入。\n"
    "4. scope=user：换个话题仍然有效（姓名、工号、部门、偏好、硬性约束）。\n"
    "   scope=topic：只跟当前讨论有关（在聊什么、排除了哪个方案）。\n"
    "5. 不要记录否定性信息（「资料里没有」「未提及」）和助手的建议（「建议咨询某部门」）。\n"
    "6. 没有可提取的事实时，facts 返回空数组 []，不要编。\n"
    "7. 输入里可能已有旧摘要，把旧摘要和新对话合起来重写，不要丢掉旧摘要里的用户信息。"
) % SUMMARY_MAX_CHARS

# 模型偶尔会包一层 ```json ... ```，解析前先撕掉
_FENCE = re.compile(r"```(?:json)?", re.I)


def _parse_json(text):
    """从模型输出里抠出 JSON。

    为什么不能直接 json.loads：
        模型常常在前后加一句话（"好的，压缩结果如下："）或者包个代码块。
        这不是模型不听话，是生成式输出的常态。生产代码必须容错，
        否则换个模型版本就全崩。
    """
    t = _FENCE.sub("", text or "").strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        raise ValueError("输出里找不到 JSON 对象")
    return json.loads(t[i:j + 1])


class HistoryManager:
    """管理一个会话的历史：窗口、摘要、事实。

    用法（三段式）：

        hm = HistoryManager(client, MODEL, SYSTEM_RULES[mode])
        req = hm.build_request(当前这条带资料的用户消息)   # 组装
        ...请求...
        hm.add_turn(question, reply)                     # 记账（可能在后台触发压缩）

    为什么把「记账」放在请求成功之后：
        请求失败的那一轮不该进历史。v4 里用 messages.pop() 事后撤回，
        那是补救；现在把顺序换过来，压根不存在"需要撤回"的状态。
    """

    def __init__(self, client, model, system_prompt, window_turns=WINDOW_TURNS):
        self.client = client
        self.model = model
        self.system_prompt = system_prompt
        self.window_turns = window_turns

        self.turns = []      # 全部轮次 [{"q":..., "a":...}]，含已出窗口的（供调试查看）
        self.summary = ""    # 累积摘要，只覆盖「已被挤出窗口」的部分
        self.facts = []      # [{"k","v","scope"}]，只追加，去重
        self.pending = []    # 已挤出窗口、还没压缩的轮次

        # 已经压到 turns 的哪个位置（下标，不含）。
        #
        # 为什么要这个游标：窗口是「最近 3 轮」，它会滑动，
        # 所以「窗口外的部分」每轮都在变长。如果每轮都拿 turns[:-3] 去压，
        # 第 1 轮会被反复压 N 次 —— 白花钱，还让摘要被同一段内容反复重写。
        # 用游标记住「压过哪了」，每次只压增量那一段。
        self.compressed_upto = 0

        # 统计：压缩花了多少 token。这个必须记 ——
        # 压缩本身要花钱，如果它省下的比花掉的多，这个优化才是正的。
        self.compress_calls = 0
        self.compress_tokens = 0

    # --------------------------------------------------------
    # 组装
    # --------------------------------------------------------

    def build_request(self, current_content):
        """拼出这一轮真正发给模型的消息列表。

        结构（顺序不能乱）：

            system          固定规则，每轮一字不变 ← 缓存前缀的起点
            窗口内问答      最近 N 轮的干净问题 + 回答
            当前这条        【会话背景】+【参考资料】+ 用户问题

        为什么背景放在**最后一条**，而不是塞进 system：
            prompt caching 要求这次请求的前缀和上次逐字相同。
            system 一旦每轮都变（摘要、事实每轮都在长），
            缓存从第一个 token 就失效，后面全部按全价重算。
            动态内容一律往后放，这是省钱的第一原则。

        为什么窗口里存的是「干净问题」：
            资料只在当轮有效。如果连资料一起存进历史，
            第 5 轮光历史就有 5 份资料（约 4500 字）反复重发。
        """
        msgs = [{"role": "system", "content": self.system_prompt}]

        for t in self.turns[-self.window_turns:]:
            msgs.append({"role": "user", "content": t["q"]})
            if t.get("a"):
                msgs.append({"role": "assistant", "content": t["a"]})

        msgs.append({"role": "user", "content": current_content})
        return msgs

    def background_text(self):
        """把摘要和事实拼成一段「会话背景」。

        一段都没有时返回空字符串，调用方就什么都不拼 ——
        不要输出一个空的【会话背景】标题，那只会浪费 token 并干扰模型。
        """
        blocks = []

        if self.summary:
            blocks.append(f"【更早的对话摘要】\n{self.summary}")

        # 事实分级：user 级永远带，topic 级也带（本项目不自动切换话题，
        # 换话题靠 /reset，所以这里全部带上；分级信息留在数据里，
        # 将来做话题重置时可以直接按 scope 过滤）。
        if self.facts:
            lines = []
            for sc in ("user", "topic"):
                group = [f for f in self.facts if f.get("scope") == sc]
                if not group:
                    continue
                tag = "用户级（跨话题有效）" if sc == "user" else "本话题内"
                lines.append(f"（{tag}）")
                lines.extend(f"- {f['k']}：{f['v']}" for f in group)
            blocks.append(
                "【已知事实】以下是用户本人陈述的信息，用于理解他的情况。\n"
                "注意：这些是用户说的，不是知识库内容，不要当作公司制度依据引用。\n"
                + "\n".join(lines)
            )

        return "\n\n".join(blocks)

    # --------------------------------------------------------
    # 记账
    # --------------------------------------------------------

    def add_turn(self, question, answer):
        """记一轮对话，必要时触发压缩。

        压缩放在这里（回答已经打印完之后），是为了不让用户等 ——
        压缩是额外一次模型调用，快则几百毫秒，慢则几秒。
        """
        self.turns.append({"q": question, "a": answer or ""})

        # 窗口会滑动，所以「窗口外的部分」每轮都在变长。
        # 这里只取「窗口外」且「还没压过」的那一段（compressed_upto 之后的），
        # 否则同一轮会被反复压缩。
        #
        # 注意：这只是「移出上下文」，不是删除 —— self.turns 里全都还在，随时可查。
        cutoff = max(0, len(self.turns) - self.window_turns)
        self.pending = self.turns[self.compressed_upto:cutoff]

        if self.pending and len(self.pending) >= COMPRESS_BATCH:
            self.compress()

    def compress(self):
        """把 pending 里的对话压成摘要 + 事实。

        返回 True 表示成功（或者走了兜底），False 表示这次没压（没东西压）。
        """
        if not self.pending:
            return False

        payload_parts = []
        if self.summary:
            payload_parts.append(f"【已有摘要】\n{self.summary}")
        payload_parts.append("【待压缩的对话】")
        for t in self.pending:
            payload_parts.append(f"用户：{t['q']}\n助手：{t['a'] or '（无回答）'}")
        payload = "\n\n".join(payload_parts)

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _COMPRESS_SYSTEM},
                    {"role": "user", "content": payload},
                ],
                temperature=COMPRESS_TEMPERATURE,
            )
            self.compress_calls += 1
            if getattr(resp, "usage", None):
                self.compress_tokens += resp.usage.total_tokens

            data = _parse_json(resp.choices[0].message.content)
            new_summary = (data.get("summary") or "").strip()
            new_facts = data.get("facts") or []

            # 摘要：整体替换（增量重写）。这是漂移的来源，接受它 ——
            # 解药在下面：精确值已经进了 facts，摘要写错一个数也不致命。
            if new_summary:
                self.summary = new_summary

            self._merge_facts(new_facts)
            self.compressed_upto += len(self.pending)   # 游标前进，这几轮以后不再压
            self.pending = []                           # 只有成功才清空
            return True

        except Exception as exc:
            # 压缩是额外引入的故障点，它挂了不能连累主流程，更不能丢历史。
            # 退回规则压缩：把原文截断拼起来，难看但信息不丢。
            print(f"\n[提示] 摘要压缩失败（{type(exc).__name__}: {exc}），改用截断兜底")
            rough = "；".join(
                f"用户问「{t['q']}」，助手答「{(t['a'] or '')[:40]}…」"
                for t in self.pending
            )
            self.summary = (self.summary + " " + rough).strip()[:SUMMARY_MAX_CHARS * 3]
            # 兜底也算「压过了」，否则下一轮会拿同一段再压一遍，无限重试。
            self.compressed_upto += len(self.pending)
            self.pending = []
            return False

    def _merge_facts(self, new_facts):
        """事实只追加、去重、不重写。

        为什么不重写：重写就要让模型"看着旧事实产出新事实"，
        那就是让模型去复制那几个数字 —— 而复制正是摘要会出错的地方。
        追加式的好处是：一条事实进来之后，它的值再也不会被模型碰第二次。

        去重为什么要用「包含」而不是「相等」：
            模型每次压缩都会换个说法，「年假天数：满一年5天，满三年10天」
            和「年假天数分档：满一年5天、满三年10天、满五年15天」
            是同一件事，但 k 不同、v 差几个字符，相等判断挡不住。
            实测一轮就攒出 10 条事实，其中一半是这种近重复。
            代价是可能误杀（真的不同但互为子串），概率很低，可以接受。
        """
        for f in new_facts:
            if not isinstance(f, dict):
                continue
            k = str(f.get("k", "")).strip()
            v = str(f.get("v", "")).strip()
            if not k or not v:
                continue

            # 值级别的近重复检查。
            # 太短的值（少于 3 个字）不参与「包含」判断 ——
            # 「5天」这种值会命中几乎所有带数字的旧事实，一律误杀。
            # 短值只做完全相等判断。
            if len(v) >= 3:
                dup = any(v in old["v"] or old["v"] in v for old in self.facts)
            else:
                dup = any(v == old["v"] for old in self.facts)
            if dup:
                continue

            sc = f.get("scope")
            self.facts.append({
                "k": k,
                "v": v,
                "scope": sc if sc in ("user", "topic") else "topic",
            })

        self._trim_facts()

    def _trim_facts(self):
        """超出上限时，从未尾开始丢 topic 级的最旧条目。"""
        if len(self.facts) <= MAX_FACTS:
            return
        # 从最旧（下标小）往后找 topic 级删，user 级尽量保留
        i = 0
        while len(self.facts) > MAX_FACTS and i < len(self.facts):
            if self.facts[i]["scope"] == "topic":
                self.facts.pop(i)
            else:
                i += 1
        # 实在全是 user 级，就只能从头丢
        while len(self.facts) > MAX_FACTS:
            self.facts.pop(0)

    # --------------------------------------------------------
    # 调试 / 展示
    # --------------------------------------------------------

    def reset(self):
        """手动清空（/reset 用）。

        注意这和「话题重置」不是一回事：这里是真的清空，因为用户明确要求。
        自动话题重置应该「先压缩归档、再清窗口」，不能这么干。
        """
        self.turns.clear()
        self.pending.clear()
        self.summary = ""
        self.facts.clear()
        self.compressed_upto = 0

    def stats(self):
        return {
            "总轮数": len(self.turns),
            "窗口内轮数": min(len(self.turns), self.window_turns),
            "窗口外轮数": max(0, len(self.turns) - self.window_turns),
            "待压缩": len(self.pending),
            "摘要字数": len(self.summary),
            "事实条数": len(self.facts),
            "压缩次数": self.compress_calls,
            "压缩消耗token": self.compress_tokens,
        }

    def describe(self):
        """给 /history 用的可读视图。"""
        lines = ["当前上下文状态："]
        for k, v in self.stats().items():
            lines.append(f"  {k}：{v}")

        if self.summary:
            lines.append(f"\n【摘要】\n  {self.summary}")

        if self.facts:
            lines.append("\n【事实】")
            for f in self.facts:
                lines.append(f"  [{f['scope']}] {f['k']}：{f['v']}")

        if self.turns:
            lines.append("\n【窗口内原文】")
            for i, t in enumerate(self.turns[-self.window_turns:], start=1):
                lines.append(f"  {i}. 问：{t['q']}")
                lines.append(f"     答：{t['a'][:60]}{'…' if len(t['a']) > 60 else ''}")
        return "\n".join(lines)
