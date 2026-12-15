# -*- coding: utf-8 -*-
"""
eval.py —— 检索效果评测（Retrieval Evaluation）

============================================================
这个文件回答一个问题：
    「我的检索，到底有多准？」
============================================================

之前所有验证都是「我挑几个问题试一下，看起来挺准」。
这不是评测，这是抽样感觉。它的致命问题有两个：
    1. 挑的都是自己觉得会成功的题 —— 你心里已经在筛题了
    2. 说得出「感觉不错」，说不出「准确率 87%」

面试官问「你怎么衡量检索效果」，答「我试了几个都挺准」，
和答「98 道题，recall@3 = xx%，误拒率 xx%，阈值取 0.35 的理由是
负样本最高分 0.366」，是两个量级的回答。

============================================================
四个概念，先说清楚再写代码
============================================================

【1】评测集（eval_set.json）
    一批「问题 + 答案在哪」的配对。这里的「答案在哪」存的是原文片段
    （snippet），不是块号。

    为什么不用块号：
        块号是切块参数的产物。你把 chunk_size 从 300 改成 250，
        所有块的编号全变，评测集当场报废。
        存原文片段，只要那句话还在文档里，评测集永远有效。
        这是把「评测数据」和「实现细节」解耦。

【2】recall@k（召回率）
    正确答案出现在前 k 个结果里，就算这次召回成功。
    recall@3 = 召回成功的题数 / 总题数。

    为什么不只看 top1：
        检索给模型的是 3 块，不是 1 块。答案排第 2 但确实在第 2 块里，
        模型就能答对 —— 这种也算成功，不该算失败。
        top1 率单独报，因为它是「检索体感」的主要来源。

【3】误拒率（false reject）
    本该答的题，因为 top1 分数低于阈值被拒绝回答。
    这是阈值定太高造成的伤害，用户体感是「明明文档里有，它说没有」。
    这个指标比 recall 更影响体验 —— 召回失败模型还可能蒙对，
    误拒是直接不答。

【4】拒答准确率（refusal accuracy）
    本来就不该答的题，有多少被阈值挡住了。
    这一项和误拒率是一对矛盾：阈值调高，拒答率上升、误拒率也上升。
    评测的价值就是让你看到这条此消彼长的曲线，而不是拍一个数。

============================================================
只花向量模型的额度，不花对话模型的额度
============================================================
整个过程只调 embedding 接口（每个问题编码一次），
一次评测的消耗约等于几十个问题 × 几十个 token。
对话模型一次都不调 —— 这正是把「检索」和「生成」分开写的好处。

用法：
    python eval.py                 跑全部
    python eval.py semantic        只跑某一类（semantic / exact / far / near）
    python eval.py --verbose       打印每道题命中的原文前 60 字
"""

import json
import os
import sys
import time

import vector_store as vs

# ============================================================
# 1. 配置
# ============================================================

_HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_PATH = os.path.join(_HERE, "eval_set.json")
RESULT_PATH = os.path.join(_HERE, "eval_result.json")

# 关键：TOP_K 和 SCORE_FLOOR 不在这里重新写一遍，而是从 main.py 里 import。
#
# 为什么这点很重要：
#     如果这里写 TOP_K = 3、main.py 里写 TOP_K = 5，那么评测算的是「前 3 块」，
#     线上实际给模型的是「前 5 块」，评测结论和线上行为就对不上了。
#     这种错不会报错，只会让你拿着一份漂亮的评测报告，线上效果却很差。
#
#     main.py 有 if __name__ == "__main__" 保护，import 它不会启动聊天循环，
#     只会拿到两个常量。这就是写入口保护的实际收益之一。
from main import TOP_K, SCORE_FLOOR, RERANK_REJECT_FLOOR, evidence_low

TYPES = ("semantic", "exact", "pdf", "far", "near")

# 类型的显示名，报告里用
TYPE_CN = {
    "semantic": "语义改写",
    "exact": "精确字符串",
    "pdf": "新语料(PDF)",
    "far": "无关话题(应拒答)",
    "near": "相关但无答案(应拒答)",
}


# ============================================================
# 2. 读评测集
# ============================================================

def load_eval_set(path=EVAL_PATH):
    """读评测集，做基本校验。

    校验看着啰嗦，但它是评测可信度的前提：
        一道题 gold 写错了，评测结果就是错的，而且你不会发现 ——
        你只会以为自己检索不行，然后去乱调参数。
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    items = data["items"]

    seen = set()
    for it in items:
        if it["id"] in seen:
            raise ValueError(f"题号重复：{it['id']}")
        seen.add(it["id"])

        if it["type"] not in TYPES:
            raise ValueError(f"{it['id']} 的 type 不认识：{it['type']}")

        # 该答的题必须有 gold；该拒答的题必须没有 gold
        if it["type"] in ("semantic", "exact", "pdf"):
            if not it.get("gold"):
                raise ValueError(f"{it['id']} 是应答题，但没写 gold")
        else:
            if it.get("gold"):
                raise ValueError(f"{it['id']} 是应拒答题，不该有 gold")

    return items


# ============================================================
# 3. 预检（离线，不花额度）
# ============================================================

def gold_snippets(item):
    """取出这道题的全部可接受答案片段，统一成列表。

    为什么一条题可能有多条标答：

        用户问「服务没装完时来了请求有哪些处理办法」，文档第 4 章列了
        四种策略（直接转发/排队等待/邻站协同/宏站兜底），第 1 章又引述了
        别人做过的「请求转发、延迟命中」——这两处都真的回答了问题，
        只是落在不同的块里。

        如果只标一处，另一处被召回时会判成失败。这叫「标注不完整」：
        它会把正确的检索记成错误，让 recall 偏低，然后你拿着偏低的数
        去优化一个根本没坏的东西。

        所以 gold 允许写多个片段：
            "gold": {"source": "...", "snippet": "...", "alt": ["...", "..."]}
        命中任意一条就算召回成功。

        注意这没有放宽标准 —— 判定仍然是「这句话是否原文出现」，
        只是承认一个问题可能有不止一处答案。

    大小写不敏感（_contains 里做的）：

        实测踩过 E13 —— 标答写的是 "Integrated Sensing, Communication,
        and Computing"，而正文块里是小写 "Integrated sensing, ..."，
        区分大小写的字符串比对直接判它没命中。可英文缩写的全称大小写
        不携带语义，不该决定一道题的对错。
    """
    g = item.get("gold")
    if not g:
        return []
    out = [g["snippet"]] if g.get("snippet") else []
    out.extend(g.get("alt") or [])
    return out


def _contains(text, snippet):
    """一块文字里是否包含答案片段（大小写不敏感）。"""
    return snippet.casefold() in text.casefold()


def check_gold_coverage(items):
    """检查每条 gold 片段是否完整地落在某一块里。

    这一步为什么必须做，而且必须在调用任何接口之前做：

        切块是按句子断的，一块最多 300 字。如果某条 gold 片段正好
        横跨两块边界（前半句在上一块、后半句在下一块），那么无论
        检索多准，都不可能有任何一块「完整包含」这个片段 ——
        这道题从设计上就是必错的。

        这种错非常隐蔽：报告上只会显示「这道题没召回」，
        你会以为检索有问题，然后去调 chunk_size、换模型、加 rerank，
        全都没有用，因为病根在评测集里。

        所以：先用零成本的方式把「题出错了」和「检索不行」分开，
        再去花额度跑检索。

    返回问题列表，空列表表示全部正常。
    """
    with open(vs.META_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)["chunks"]

    problems = []
    for it in items:
        g = it.get("gold")
        if not g:
            continue   # 应拒答题没有 gold，跳过

        # 一条题可能标了多处可接受答案，每一处都必须自己能落进某一块里
        for snippet in gold_snippets(it):
            hits = sum(1 for c in chunks
                       if c["source"] == g["source"] and _contains(c["text"], snippet))

            if hits == 0:
                problems.append(f"{it['id']}  gold 片段没有被任何一块完整包含：{snippet[:30]}")
            elif hits > 1:
                # 命中多块不是错，反而是好事：说明这块内容在多个重叠块里都有，
                # 召回机会更大。只提示一下，不算问题。
                print(f"  [提示] {it['id']} 的 gold 片段出现在 {hits} 块里（重叠区），正常")

    return problems


# ============================================================
# 4. 跑一道题
# ============================================================

def run_one(item, mode="vec", mix=None, verbose=False):
    """对一道题做检索，判定结果，返回一条结果记录。

    mode:
        "vec"     纯向量（v3 基线）
        "hybrid"  向量 + BM25，RRF 融合（v4）

    mix:
        传给 hybrid_search 的融合参数，比如 {"w_vec": 2.0, "w_bm": 1.0}。
        纯向量模式忽略它。

    注意阈值判定：走 vs.gate_score()，和 main.py 是同一个函数。
    纯向量模式下它就是全库最高分；混合模式下它是「全库向量最高分」，
    而不是融合头名自己的分 —— 融合只改名次，不该改「库里最像的有多像」。
    这一点实测撞到过：E19 融合后名次从 2 升到 1，分数却是 0.349，被误拒。

    返回的 dict 里同时装了「结果」和「证据」：
        rank      正确片段排第几（None = 前 k 里没找到）
        top1      top1 是不是就是正确片段
        top_score top1 的相似度分数（阈值判定就看这个）
        rejected  按生产逻辑，这道题会不会被拒答
    """
    if mode == "hybrid":
        hits = vs.hybrid_search(item["question"], k=TOP_K, **(mix or {}))
    else:
        hits = vs.search(item["question"], k=TOP_K)

    # 阈值分数。混合模式下它取的是「全库向量最高分」而不是融合头名的分，
    # 原因见 vector_store.hybrid_search 的说明（融合只改名次，不改「库里最像多像」）
    top_score = vs.gate_score(hits)

    # 生产代码走的是 main.evidence_low()（v7.7 起精排优先、向量兜底），
    # 评测必须调同一个函数，不能在这儿再手写一遍判据 ——
    # 手写的那一版永远是「上次的判据」，跑出来的拒答率和线上对不上。
    rejected, judge_score, judge_basis = evidence_low(hits)

    rank = None      # 正确片段在结果里排第几（1 起）
    hit_source = None

    if item["gold"]:
        src = item["gold"]["source"]
        snippets = gold_snippets(item)
        for i, h in enumerate(hits, start=1):
            # 两个条件都要满足：来源文件对得上，且那块文字里真的包含答案。
            # 只比来源不比内容是不行的 —— 同一篇文档里可能有好几块都在
            # 讨论这个话题，但其中只有一块真正写了这个答案。
            # 多处可接受答案里命中任意一处都算，取名次最好的那一次。
            if h["source"] == src and any(_contains(h["text"], s) for s in snippets):
                rank = i
                hit_source = h["text"]
                break

    if verbose:
        mark = "✅" if rank else ("🚫" if rejected else "❌")
        print(f"  {mark} {item['id']:<4} top1={top_score:.3f}  {item['question'][:34]}")
        if rank:
            # 打印命中块的前 60 字，用来人眼确认「真的命中了，不是我写错片段」
            print(f"        命中块: {hit_source[:60]}...")

    return {
        "id": item["id"],
        "type": item["type"],
        "question": item["question"],
        "rank": rank,
        # 应答题命中 = True；应拒答题这里是 False，我们不关心
        "hit": rank is not None,
        "top1": rank == 1,
        "top_score": round(top_score, 4),
        # 真正用来判拒答的那个分，以及它来自哪把尺子（rerank / vector）。
        # 两个分数分开记：只看 top_score 会以为「0.62 为什么被拒」，
        # 其实那是精排分在 0.70 那道闸上被拦的。
        "judge_score": round(judge_score, 4),
        "judge_basis": judge_basis,
        "rejected": rejected,
        "top_source": hits[0]["source"] if hits else None,
    }


def run_suite(items, mode="vec", mix=None, verbose=False):
    """跑一组完整实验，返回 (results, 耗时秒)。

    单题异常不中断整轮：网络抖动、接口限流都可能发生，
    一道题失败不该让整轮评测全都白跑。
    失败记成「没命中 + 被拒答」，宁可让分数难看，也不要悄悄跳过。
    """
    t0 = time.time()
    results = []

    for n, item in enumerate(items, start=1):
        try:
            results.append(run_one(item, mode=mode, mix=mix, verbose=verbose))
        except Exception as exc:
            print(f"  [跳过] {item['id']} 检索异常：{type(exc).__name__}: {exc}")
            results.append({
                "id": item["id"], "type": item["type"], "question": item["question"],
                "rank": None, "hit": False, "top1": False,
                "top_score": 0.0, "judge_score": 0.0, "judge_basis": "empty",
                "rejected": True, "top_source": None,
            })
        if not verbose:
            print(f"\r  进度 {n}/{len(items)}", end="", flush=True)

    if not verbose:
        print("\r" + " " * 20 + "\r", end="")
    return results, time.time() - t0


# ============================================================
# 5. 统计
# ============================================================

def summarize(results):
    """把逐题结果汇成指标。

    按类型分组算，因为四种题的「成功」定义完全不同：
        semantic / exact → 成功 = 命中
        far / near      → 成功 = 被拒答
    混在一起算平均值没有意义，会得出一个谁也说不出所以然的数。
    """
    stats = {}

    answerable = [r for r in results if r["type"] in ("semantic", "exact")]
    far = [r for r in results if r["type"] == "far"]
    near = [r for r in results if r["type"] == "near"]

    for t in ("semantic", "exact"):
        group = [r for r in results if r["type"] == t]
        if not group:
            continue
        n = len(group)
        stats[t] = {
            "n": n,
            "recall@k": sum(r["hit"] for r in group) / n,
            "top1": sum(r["top1"] for r in group) / n,
            "误拒率": sum(r["rejected"] for r in group) / n,
            "平均分": sum(r["top_score"] for r in group) / n,
        }

    if answerable:
        n = len(answerable)
        stats["answerable"] = {
            "n": n,
            "recall@k": sum(r["hit"] for r in answerable) / n,
            "top1": sum(r["top1"] for r in answerable) / n,
            "误拒率": sum(r["rejected"] for r in answerable) / n,
            "平均分": sum(r["top_score"] for r in answerable) / n,
        }

    # 新语料单独一组，不并进「应答题合计」。
    # 理由：加了 229 块 PDF 之后，如果把它混进原来那 80 道里算，
    # 整体 recall 会被拉高到看不出「原来的题有没有退化」——
    # 那正是加新语料时最该盯的东西。
    pdf = [r for r in results if r["type"] == "pdf"]
    if pdf:
        n = len(pdf)
        stats["pdf"] = {
            "n": n,
            "recall@k": sum(r["hit"] for r in pdf) / n,
            "top1": sum(r["top1"] for r in pdf) / n,
            "误拒率": sum(r["rejected"] for r in pdf) / n,
            "平均分": sum(r["top_score"] for r in pdf) / n,
        }

    if far:
        n = len(far)
        stats["far"] = {
            "n": n,
            "拒答率": sum(r["rejected"] for r in far) / n,
            "平均分": sum(r["top_score"] for r in far) / n,
        }

    if near:
        n = len(near)
        stats["near"] = {
            "n": n,
            "拒答率": sum(r["rejected"] for r in near) / n,
            "平均分": sum(r["top_score"] for r in near) / n,
        }

    # 阈值的「安全边界」：应答题的最低分 和 无关题的最高分 之间有多少空间。
    #
    # v7.7 起生产判的是精排分（judge_score），不再是向量分（top_score）。
    # 这两套数必须分开算，否则会得出完全相反的结论：
    #   向量分：应答题最低 0.392、无关题最高 0.428 —— 重叠，无解；
    #   精排分：应答题最低 0.739、无关题最高 0.347 —— 空档 0.39，很好判。
    # 拿 top_score 算安全区，会让人以为「阈值这条路走不通」而放弃，
    # 其实只是拿错了尺子。
    if answerable and far:
        bases = {r["judge_basis"] for r in answerable + far}
        use_rerank = bases == {"rerank"}
        if use_rerank:
            lo = min(r["judge_score"] for r in answerable)
            hi = max(r["judge_score"] for r in far)
            floor, label = RERANK_REJECT_FLOOR, "精排分"
        else:
            lo = min(r["top_score"] for r in answerable)
            hi = max(r["top_score"] for r in far)
            floor, label = SCORE_FLOOR, "向量分"
        stats["threshold"] = {
            "应答题最低分": round(lo, 4),
            "无关题最高分": round(hi, 4),
            "当前阈值": floor,
            "判据": label,
        }

    return stats


def _index_count():
    """库里有多少块。写进报告里，因为「87%」脱离了库规模就没有意义 ——
    3 块的库拿 87% 和 300 块的库拿 87%，完全不是一件事。"""
    with open(vs.META_PATH, "r", encoding="utf-8") as f:
        return len(json.load(f)["chunks"])


# ============================================================
# 6. 打印报告
# ============================================================

def _bar(ratio, width=24):
    """把比例画成字符条，一眼能看出好坏。"""
    filled = int(round(ratio * width))
    return "█" * filled + "·" * (width - filled)


def print_report(stats, results, elapsed):
    k = TOP_K

    print("\n" + "=" * 62)
    print(f"检索评测报告   TOP_K={k}   拒答线 {RERANK_REJECT_FLOOR}（精排）/ {SCORE_FLOOR}（向量兜底）")
    print("=" * 62)

    print(f"\n{'类别':<20}{'题数':>5}{'recall@'+str(k):>12}{'top1':>9}{'误拒率':>9}{'平均分':>9}")
    print("-" * 62)

    for t in ("semantic", "exact"):
        s = stats.get(t)
        if not s:
            continue
        print(f"{TYPE_CN[t]:<18}{s['n']:>7}{s['recall@k']:>11.0%}{s['top1']:>9.0%}"
              f"{s['误拒率']:>9.0%}{s['平均分']:>9.3f}")

    s = stats.get("answerable")
    if s:
        print("-" * 62)
        print(f"{'应答题合计':<18}{s['n']:>7}{s['recall@k']:>11.0%}{s['top1']:>9.0%}"
              f"{s['误拒率']:>9.0%}{s['平均分']:>9.3f}")

    s = stats.get("pdf")
    if s:
        print(f"{'新语料(PDF)':<18}{s['n']:>7}{s['recall@k']:>11.0%}{s['top1']:>9.0%}"
              f"{s['误拒率']:>9.0%}{s['平均分']:>9.3f}")

    print()
    for t in ("far", "near"):
        s = stats.get(t)
        if not s:
            continue
        print(f"{TYPE_CN[t]:<18}{s['n']:>7}{'':>11}{'':>9}"
              f"{s['拒答率']:>9.0%}{s['平均分']:>9.3f}")

    th = stats.get("threshold")
    if th:
        print("\n" + "-" * 62)
        print(f"阈值安全区（{th['判据']}）：应答题最低分 {th['应答题最低分']:.3f} ｜ "
              f"无关题最高分 {th['无关题最高分']:.3f} ｜ 当前阈值 {th['当前阈值']:.3f}")
        gap = th["应答题最低分"] - th["无关题最高分"]
        print(f"两者间距：{gap:+.3f}", end="  ")

        # 分档的口径，以及为什么门槛是 0.03 / 0.08 而不是 0.05：
        #
        #   实测发现，同一个问题、同一个索引，隔一段时间重跑，
        #   top1 分数会漂 0.002~0.005（服务端不同副本的浮点差异，控制不了）。
        #   如果判断门槛也取 0.05，那么间距 0.047 和 0.055 会落在门槛两边，
        #   同一份代码跑两次，一次说「很窄」一次说「可靠」—— 结论自己打架。
        #
        #   所以门槛必须显著大于漂移量级：0.03 约等于漂移的 6 倍以上，
        #   这样同一个库在一段时间内的多次评测会落在同一档，结论稳定。
        #
        #   另外，这里只给「档」不给「是/否」。因为间距够不够，
        #   本质上取决于你能否接受误拒 —— 那是产品判断，不是这个脚本能替你做的。
        if gap <= 0:
            print("← 重叠，单靠分数阈值无法区分")
        elif gap < 0.03:
            print("← 危险，与运行漂移同量级，结论不可信")
        elif gap < 0.08:
            print("← 勉强够用，一次重跑可能就换档")
        else:
            print("← 有足够间距，阈值可靠")

    # 失败清单。只有列出失败，才能去查原因。
    fails = [r for r in results
             if (r["type"] in ("semantic", "exact", "pdf") and not r["hit"])
             or (r["type"] in ("far", "near") and not r["rejected"])]
    if fails:
        print("\n" + "-" * 62)
        print(f"未达预期的题（{len(fails)} 道）：")
        for r in fails:
            if r["type"] in ("semantic", "exact", "pdf"):
                why = "被误拒" if r["rejected"] else (f"排第{r['rank']}" if r["rank"] else f"前{k}没有")
            else:
                why = f"未被拒，分数{r['top_score']:.3f}"
            print(f"  {r['id']:<4} {TYPE_CN[r['type']]:<14} {why:<16} {r['question'][:30]}")

    total = len(results)
    print("\n" + "=" * 62)
    print(f"共 {total} 题，耗时 {elapsed:.1f} 秒（只消耗向量模型额度）")
    print("分数存在约 ±0.005 的运行漂移，看结论看量级，别看小数点后第三位")
    print("=" * 62)


def print_compare(rows):
    """多组实验并排对比。

    为什么用「命中题数/总题数」而不是只给百分比：
        分母只有 23 道应答题，1 道就是 4.3 个百分点。
        说「涨到 91%」听着像有提升，说「多对 1 道」立刻暴露它还在噪声里。
        分母小的时候，绝对数比百分比诚实。
    """
    k = TOP_K
    print("\n" + "=" * 80)
    print(f"实验对比   TOP_K={k}   拒答线 {RERANK_REJECT_FLOOR}（精排）/ {SCORE_FLOOR}（向量兜底）")
    print("=" * 80)
    print(f"{'配置':<24}{'命中':>10}{'recall@'+str(k):>11}{'top1':>8}"
          f"{'误拒率':>8}{'无关拒答':>10}{'安全间距':>10}")
    print("-" * 80)

    base_hit = None
    for name, st in rows:
        a = st.get("answerable") or {}
        f = st.get("far") or {}
        th = st.get("threshold") or {}
        n = a.get("n", 0)
        hit_n = round(a.get("recall@k", 0) * n) if n else 0
        gap = th.get("应答题最低分", 0) - th.get("无关题最高分", 0)

        line = (f"{name:<24}{f'{hit_n}/{n}':>10}{a.get('recall@k', 0):>11.0%}"
                f"{a.get('top1', 0):>8.0%}{a.get('误拒率', 0):>8.0%}"
                f"{f.get('拒答率', 0):>10.0%}{gap:>+10.3f}")

        if base_hit is None:
            base_hit = hit_n
            print(line)
        else:
            d = hit_n - base_hit
            tag = "持平" if d == 0 else (f"多对 {d} 道" if d > 0 else f"少对 {-d} 道")
            print(line + f"   ← {tag}")

    print("-" * 80)
    print("命中 = gold 块进了前 3；无关拒答只看 far 类")
    print("1 道题 = 4.3 个百分点。差值在 1 道以内，属于噪声，不要当成结论")


# ============================================================
# 7. 主流程
# ============================================================

def main():
    verbose = "--verbose" in sys.argv
    only = [a for a in sys.argv[1:] if a in TYPES]

    items = load_eval_set()
    if only:
        items = [i for i in items if i["type"] in only]
        print(f"只跑：{'、'.join(TYPE_CN[t] for t in only)}")
    if not items:
        print("没有可跑的题")
        return

    # ---- 预检：先确认题本身没出错，再花额度 ----
    problems = check_gold_coverage(items)
    if problems:
        print("\n评测集有问题，先修好再跑（这些题不可能通过，跑出来的数是假的）：")
        for p in problems:
            print("  " + p)
        return

    if "--check" in sys.argv:
        print(f"\n预检通过：{len(items)} 道题，gold 片段全部落在块内。")
        return

    # ---- 实验组 ----
    # 为什么一次跑四组：问题向量在进程内有缓存，四组只编码一轮，
    # 边际成本接近零。而「一次只改一个变量、跑一次、记一个数」
    # 是实验的基本纪律 —— 同时改两个，数字变了你不知道是谁的功劳。
    exps = [
        ("① 纯向量（v3 基线）", "vec", {}),
        ("② 混合 pool=20 1:1", "hybrid", {"w_vec": 1.0, "w_bm": 1.0, "pool": 20,
                                          "use_rerank": False}),
        ("③ 混合 pool=10 1:1", "hybrid", {"w_vec": 1.0, "w_bm": 1.0, "pool": 10,
                                          "use_rerank": False}),
        ("④ 混合 pool=5  1:1", "hybrid", {"w_vec": 1.0, "w_bm": 1.0, "pool": 5,
                                          "use_rerank": False}),
        ("⑤ 混合 pool=5  2:1", "hybrid", {"w_vec": 2.0, "w_bm": 1.0, "pool": 5,
                                          "use_rerank": False}),
        # ⑥ 唯一变量：在②的基础上打开精排。其余参数一个字没动 ——
        # 一次只改一个变量，数字变了才知道是谁的功劳。
        ("⑥ 混合 pool=20 + 精排", "hybrid", {"w_vec": 1.0, "w_bm": 1.0, "pool": 20,
                                              "use_rerank": True}),
    ]
    if "--baseline" in sys.argv:
        exps = exps[:1]

    print(f"共 {len(items)} 道题，跑 {len(exps)} 组配置（问题向量有缓存，只编码一轮）")

    rows, detail = [], {}
    t_all = time.time()

    for name, mode, mix in exps:
        print(f"\n>>> {name}")
        results, elapsed = run_suite(items, mode=mode, mix=mix, verbose=verbose)
        rows.append((name, summarize(results)))
        detail[name] = (rows[-1][1], results, elapsed)

    print_compare(rows)

    # ---- 详细报告：基线 + 成绩最好的那一组 ----
    base_name = rows[0][0]
    best_name = max(rows, key=lambda kv: kv[1].get("answerable", {}).get("recall@k", 0))[0]
    for name in dict.fromkeys([base_name, best_name]):
        stats, results, elapsed = detail[name]
        print(f"\n\n{'#' * 62}\n# 详细：{name}\n{'#' * 62}")
        print_report(stats, results, elapsed)

    # ---- 落盘 ----
    # 结构从「单组结果」改成「多组实验」，因为一次跑四组才看得出差别。
    # 每次跑都会覆盖，想要历史对比就把文件改名存档，或者看 README 里那张实验表。
    out = {
        "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "top_k": TOP_K,
        "score_floor": SCORE_FLOOR,
        "embed_model": vs.EMBED_MODEL,
        "chunk_size": vs.CHUNK_SIZE,
        "overlap": vs.OVERLAP,
        "index_count": _index_count(),
        "total_seconds": round(time.time() - t_all, 1),
        "experiments": [
            {
                "name": name,
                "mode": mode,
                "mix": mix,
                "stats": detail[name][0],
                "seconds": round(detail[name][2], 1),
                "details": detail[name][1],
            }
            for name, mode, mix in exps
        ],
    }
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n详细结果：{RESULT_PATH}")


if __name__ == "__main__":
    main()
