"""用 Python 调用本地问答服务的客户端示例。

先说清楚这一层和 FastAPI 没关系：
    对客户端来说，对面是 FastAPI、Django 还是一个 Go 程序，
    代码完全一样 —— 都是「发一个 HTTP 请求，等一段 JSON 回来」。
    FastAPI 的价值在于它自动给了 /docs 和字段校验，不在调用方式上。

用之前必须先启动服务（这一步最容易被漏掉）：
    双击 api.bat
    或者在本目录执行
    D:\\Anaconda3\\envs\\ai\\python.exe -m uvicorn api:app --port 8000

然后用 ai 环境跑这个文件：
    python call_api.py                    # 跑一遍演示
    python call_api.py 年假有几天          # 只问这一句
"""

import os
import sys
import time

import requests

# 换成别的端口就改这里，或者设环境变量 QA_BASE_URL。
BASE_URL = os.getenv("QA_BASE_URL", "http://127.0.0.1:8000")

# 超时必须给。agent 模式要跑好几步（每步一次模型调用），
# 不设的话 requests 会一直挂着，看起来像服务卡死。
TIMEOUT = 90


def ask(question, session_id="demo", mode="assistant"):
    """问一句，返回接口给的整个字典。

    为什么用 json= 而不是 data=：
        json= 会自动序列化并设好 Content-Type: application/json，
        data= 要自己拼字符串、自己设 header，中文还容易编错。
    """
    resp = requests.post(
        f"{BASE_URL}/ask",
        json={"question": question, "session_id": session_id, "mode": mode},
        timeout=TIMEOUT,
    )
    # 必须检查状态码。不检查的话，500 的响应体也会被当成正常答案读出来，
    # 然后你拿着一个 {"detail": "..."} 去找为什么 answer 是空的。
    resp.raise_for_status()
    return resp.json()


def show(question, data):
    print(f"问：{question}")
    print(f"答：{data['answer'] or '（空 —— 这一轮拒答了，没调模型）'}")
    print(
        f"    route={data['route']}　tokens={data['tokens']}"
        f"　命中={data['hits']} 块　耗时={data['elapsed_ms']}ms"
        f"　turn={data['turn_id']}"
    )
    print()


def _guide_if_down():
    print(f"连不上 {BASE_URL}")
    print("先把服务启动起来，二选一：")
    print("  1) 双击 api.bat")
    print("  2) 在本目录执行：")
    print("     D:\\Anaconda3\\envs\\ai\\python.exe -m uvicorn api:app --port 8000")
    return 1


def main():
    # 带参数 = 只问一句，方便自己随手试
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        try:
            show(question, ask(question))
        except requests.exceptions.ConnectionError:
            return _guide_if_down()
        except requests.exceptions.HTTPError as exc:
            print(f"服务返回 {exc.response.status_code}：{exc.response.text[:300]}")
        return 0

    # 不带参数 = 跑一遍演示，三步看出三个机制
    # 会话 id 带时间戳：避免上一次运行留下的历史干扰这次演示。
    session = f"demo-{int(time.time())}"
    print(f"会话 id：{session}\n")

    try:
        # 1) 库外问题 —— 看 route 变成 reject、tokens 是 0
        print("── 1. 库里没有的问题：应该拒答，且不花对话 token " + "─" * 12)
        show("明天重庆会不会下雨", ask("明天重庆会不会下雨", session, mode="strict"))

        # 2) 库内问题 —— route 是 rag，答案里有 [1][2] 引用
        print("── 2. 库里有答案的问题：正常检索并带引用 " + "─" * 16)
        show("年假有几天", ask("年假有几天", session))

        # 3) 追问 —— 句子里没有「年假」两个字，靠的是 session 里的历史
        print("── 3. 同一会话追问：这句话本身没提年假 " + "─" * 18)
        show("那大促期间批吗", ask("那大促期间批吗", session))

        print("── 说明 " + "─" * 50)
        print("第 3 步能答对，是因为 session_id 和前面一样，服务端记着上下文。")
        print("把 session_id 换成别的值，同一句就会答得莫名其妙 —— ")
        print("这就是会话隔离：id 是「哪一段对话」的钥匙，不是用户身份。")

    except requests.exceptions.ConnectionError:
        return _guide_if_down()
    except requests.exceptions.HTTPError as exc:
        print(f"服务返回 {exc.response.status_code}：{exc.response.text[:300]}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
