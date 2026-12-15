"""工具选择评测 —— 只判「第一次伸手拿了什么」，不跑完整轮。

为什么只判第一次：
    第二步以后路径不可复现（同一个问题可能查 1 轮也可能查 3 轮），
    把「最终答案对不对」混进来，就分不清是选错工具还是选对工具但没答好。
    工具选择是一个独立能力，就单独量它。

为什么只发一次请求：
    判第一次决策只需要模型发出第一帧 tool_calls，之后执行、回填、再调
    全都不影响这个判决。停在这里，12 道题的花费约等于 1 道完整 agent 题。

用法：
    python eval_tools.py                 # 全部
    python eval_tools.py L01 R03         # 只跑指定 id
    python eval_tools.py --model X       # 临时换模型（默认跟 main.MODEL）
"""
import argparse
import io
import json
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import main
import history as hist


def first_choice(question, client, model):
    """发一次请求，返回 (第一次调用的工具名 or None, tokens, 参数)。

    组装方式和 main.run_agent 的第一步完全一致：同样的 system prompt、
    同样的背景块、同样只给工具清单不给资料。
    如果这里和 run_agent 拼得不一样，评测量的就不是生产行为。
    """
    hm = hist.HistoryManager(client, model, main.SYSTEM_RULES["agent"])
    bg = hm.background_text().strip()
    first = (bg + "\n\n" if bg else "") + f"用户问题：{question}"
    messages = hm.build_request(first)

    resp = client.chat.completions.create(
        model=model, messages=messages, tools=main.TOOLS, max_tokens=256
    )
    tokens = resp.usage.total_tokens if getattr(resp, "usage", None) else 0
    msg = resp.choices[0].message
    if not msg.tool_calls:
        return None, tokens, ""
    call = msg.tool_calls[0]
    return call.function.name, tokens, (call.function.arguments or "")


def main_run():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", help="只跑这些 id")
    ap.add_argument("--model", default=os.environ.get("QA_MODEL", main.MODEL))
    args = ap.parse_args()

    data = json.load(open("eval_tools.json", encoding="utf-8"))
    items = data["items"]
    if args.ids:
        want = {i.upper() for i in args.ids}
        items = [i for i in items if i["id"].upper() in want]

    client = main.get_client()
    print(f"模型 {args.model} | 题数 {len(items)} | 只判第一次工具选择\n")

    ok = 0
    total_tokens = 0
    rows = []
    for it in items:
        want = it["expect"]
        try:
            got, tk, argtext = first_choice(it["question"], client, args.model)
        except Exception as exc:                       # noqa: BLE001
            print(f"[{it['id']}] 请求失败 {type(exc).__name__}: {str(exc)[:100]}")
            rows.append((it["id"], want, "ERROR", False))
            continue
        total_tokens += tk
        hit = (got == want) or (want == "none" and got is None)
        ok += hit
        mark = "OK " if hit else "MISS"
        shown_got = got if got is not None else "(没调工具)"
        arg_note = f" 参数 {argtext[:60]}" if argtext else ""
        print(f"[{it['id']}] {mark} 期望 {want:<12} 实得 {shown_got:<12} {tk}t{arg_note}")
        if not hit:
            print(f"      问：{it['question']}")
            print(f"      为什么：{it.get('why', '')}")
        rows.append((it["id"], want, shown_got, hit))

    n = len(rows)
    print(f"\n第一次工具选择正确率 {ok}/{n} = {ok / n * 100:.0f}%" if n else "\n没有题")
    print(f"合计 tokens {total_tokens}")
    by_tool = {}
    for _, want, _, hit in rows:
        a, b = by_tool.get(want, (0, 0))
        by_tool[want] = (a + hit, b + 1)
    print("按工具拆分：" + "  ".join(
        f"{k} {v[0]}/{v[1]}" for k, v in sorted(by_tool.items())))


if __name__ == "__main__":
    main_run()
