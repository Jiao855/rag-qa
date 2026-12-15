"""多轮追问专项评测：量化「查询改写」这一层的有无。

为什么单独一个文件，不塞进 eval.py：
    eval.py 那 98 道题是单轮的，回答的是「检索器本身准不准」。
    这 5 道题是多轮的，回答的是「检索器看得懂追问吗」。
    两件事混在一起算总分，会让「改写有没有用」被 98 道单轮题稀释掉
    —— 5 道题的变化摊到 98 道里，只剩个位数百分点，看不出来。

三种策略（每一轮都用同一套索引、同一个阈值、同一个判定逻辑）：
    orig     直接用追问原句检索          ← 现状（v5）
    join     上一轮问题 + 当前追问拼接    ← 零成本方案
    rewrite  模型改写成独立问句再检索     ← 正统方案（v6）

判定口径与 eval.py 完全一致：
    hybrid_search(k=3) + gate_score 判阈值 + gold.snippet 子串匹配。
    不许在这里换一套算法，否则两边的数不可比。

用法：
    python eval_followup.py              只跑 orig + join，不花对话额度
    python eval_followup.py --rewrite    额外跑改写（要调对话模型，5 次）
    python eval_followup.py --verbose    打印每题 top3 的片段
"""
import json
import sys
import time

import vector_store as vs
from eval import TOP_K, SCORE_FLOOR, gold_snippets, _contains

PATH = "eval_followup.json"


def load_items():
    with open(PATH, encoding="utf-8") as f:
        return json.load(f)["items"]


def judge(item, query):
    """对一条 query 做检索并判定，返回一条记录。

    注意 rank 的判定和 eval.py 一样：来源文件对得上，且块内真的包含标答片段。
    只比来源不比内容是不行的 —— 同一篇文档里可能有好几块都在讨论这个话题，
    但只有一块真正写了这个答案。
    """
    hits = vs.hybrid_search(query, k=TOP_K)
    top = vs.gate_score(hits)

    # 生产代码里就是这个判据（main.py 的 low 变量）
    rejected = (not hits) or top < SCORE_FLOOR

    rank = None
    src = item["gold"]["source"]
    snips = gold_snippets(item)
    for i, h in enumerate(hits, start=1):
        if h["source"] == src and any(_contains(h["text"], s) for s in snips):
            rank = i
            break

    return {
        "query": query,
        "score": top,
        "rejected": rejected,
        "rank": rank,
        "hit": rank is not None,
        "hits": hits,
    }


def make_rewriter():
    """拿到 main.condense_query。拿不到就返回 None，由调用方决定跳过。

    用「延迟导入 + 缺函数就跳过」而不是「import 失败就崩」：
    这个脚本要在 v6 代码写出来之前就能跑，先量基线。
    """
    try:
        import main
    except Exception as exc:                      # noqa: BLE001
        print(f"[跳过改写] 导入 main 失败：{type(exc).__name__}: {exc}")
        return None
    fn = getattr(main, "condense_query", None)
    if fn is None:
        print("[跳过改写] main.py 里还没有 condense_query()，先量 orig / join 的基线")
        return None
    return fn, main.get_client()


def report(rows, strategy, verbose):
    """打印一种策略的结果。"""
    print(f"\n{'=' * 74}")
    print(f"策略：{strategy}")
    print(f"{'=' * 74}")
    print(f"{'题':4} {'分数':>6} {'阈值':>5} {'名次':>5}  查询")

    hit = rejected = pass_wrong = 0
    for item, r in rows:
        if r["rejected"]:
            verdict = "拒"
            rejected += 1
        elif r["hit"]:
            verdict = "过"
            hit += 1
        else:
            verdict = "过"
            pass_wrong += 1
        rank = "-" if r["rank"] is None else str(r["rank"])
        how = r.get("how", "")
        tag = f"[{how}]" if how else ""
        print(f"{item['id']:4} {r['score']:>6.4f} {verdict:>5} {rank:>5} {tag:8} {r['query'][:38]}")
        if verbose:
            for i, h in enumerate(r["hits"], 1):
                snip = h["text"].replace("\n", " ")[:52]
                print(f"       [{i}] {h['score']:.3f} {h['source'][:12]:12} {snip}…")

    n = len(rows)
    print(f"\n  命中 {hit}/{n}   被拒 {rejected}/{n}   放行但搜错 {pass_wrong}/{n}")
    return {"hit": hit, "rejected": rejected, "pass_wrong": pass_wrong, "n": n}


def main():
    verbose = "--verbose" in sys.argv
    do_rewrite = "--rewrite" in sys.argv
    items = load_items()

    print(f"追问评测集：{len(items)} 道    TOP_K={TOP_K}  阈值={SCORE_FLOOR}")

    summary = []

    # ---- 策略一：原句 ----
    t0 = time.time()
    rows = [(it, judge(it, it["question"])) for it in items]
    summary.append(("orig 原句检索", report(rows, "orig 原句检索（现状）", verbose), time.time() - t0))

    # ---- 策略二：拼接上一轮 ----
    t0 = time.time()
    rows = [(it, judge(it, f"{it['prev_question']} {it['question']}")) for it in items]
    summary.append(("join 拼接", report(rows, "join 拼接上一轮问题（零成本）", verbose), time.time() - t0))

    # ---- 策略三：模型改写 ----
    if do_rewrite:
        got = make_rewriter()
        if got:
            fn, client = got
            t0 = time.time()
            rows = []
            for it in items:
                try:
                    res = fn(it["prev_question"], it["question"], client)
                except Exception as exc:            # noqa: BLE001
                    print(f"[改写失败] {it['id']}: {type(exc).__name__}: {exc}")
                    res = (f"{it['prev_question']} {it['question']}", "join")

                # condense_query 返回 (检索用句子, 来源)。
                # 来源是 rewrite / join / original —— 必须一起打出来，
                # 否则「命中」了也分不清是改写起了作用，还是降级到拼接救的。
                if isinstance(res, tuple):
                    q2, how = res
                else:
                    q2, how = res, "rewrite"

                r = judge(it, q2)
                r["how"] = how
                rows.append((it, r))
            summary.append(("rewrite 改写", report(rows, "rewrite 模型改写（v6）", verbose), time.time() - t0))

    # ---- 汇总 ----
    print(f"\n{'=' * 74}")
    print("汇总")
    print(f"{'=' * 74}")
    print(f"{'策略':22} {'命中':>8} {'被拒':>8} {'放行但错':>9} {'耗时':>8}")
    for name, s, dt in summary:
        print(f"{name:22} {s['hit']:>5}/{s['n']:<2} {s['rejected']:>6}/{s['n']:<2} "
              f"{s['pass_wrong']:>7}/{s['n']:<2} {dt:>7.1f}s")

    print("\n看两件事：① 命中涨了几分 ② 被拒和放行但错分别降了几个。")
    print("只报命中、不报「放行但错」是耍流氓 —— 改写可能把原本对的题改坏。")


if __name__ == "__main__":
    main()
