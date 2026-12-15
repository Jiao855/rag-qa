"""HTTP 服务层：把命令行程序变成一个能被调用的服务。

启动（必须在项目目录下，因为索引和日志用的是相对路径）：
    uvicorn api:app --port 8000
    # 或者开发时自动重载
    uvicorn api:app --reload --port 8000

起来之后打开 http://127.0.0.1:8000/ 是中文试用页（/docs 是英文参数文档）。
这个页面是 FastAPI 自动生成的，不用手写接口文档。

这个文件只做三件事，业务逻辑一行都没复制：
    1. 把 question 收进来，把 answer 吐出去
    2. 按 session_id 维持各自的对话历史
    3. 给每一轮记轨迹

为什么业务逻辑不复制：
    一旦服务层自己抄一份检索和拼装，以后调阈值、改改写策略就要改两处，
    早晚漂移成两个行为不同的系统 —— 而且线上线下不一致时最难查。
"""

import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import history as hist
import main as core
import trace_log as tl

# 会话上限。超过就淘汰最早建的那个。
# 为什么要有上限：这是内存里的字典，没有任何回收机制，
# 不设限的话跑一天就会一直涨 —— 服务化之后这类问题会突然变得明显。
MAX_SESSIONS = 200

_SESSIONS = {}
_LOCK = threading.Lock()
_CLIENT = None


@asynccontextmanager
async def lifespan(_app):
    """启动时建一次客户端，关掉时清空会话。

    用 lifespan 而不是 @app.on_event("startup")：后者在 FastAPI 新版里已弃用。
    """
    global _CLIENT
    _CLIENT = core.get_client()

    # 这三行是给「在启动服务的那个窗口里直接打字」的人看的。
    # 实测发生过：启动服务后在同一个 cmd 里输入问题，字不回显、回车没反应，
    # 退出后 cmd 才把它当命令执行（报「不是内部或外部命令」）——
    # 因为 uvicorn 压根不读键盘，输入全堆在 cmd 的缓冲区里。
    # 这不是 bug，是「服务端」和「命令行程序」被当成了同一个东西。
    # 与其等人踩一次再解释，不如启动时就说清楚。
    #
    # flush=True 不能省：stdout 接管道（或日志重定向）时是全缓冲，
    # 这一行会一直卡在缓冲区里，等到进程退出才吐出来 —— 那时候人早走了。
    print(
        "=" * 64 + "\n"
        "  这是 HTTP 服务，不接受键盘输入。\n"
        "  · 浏览器打开  http://127.0.0.1:8000/       ← 中文试用页，在这里输入问题\n"
        "  · 参数文档    http://127.0.0.1:8000/docs   ← 英文 Swagger，给开发看字段用\n"
        "  · 想直接打字聊天：另开一个窗口，跑  python main.py\n"
        + "=" * 64,
        flush=True,
    )

    yield
    _SESSIONS.clear()


app = FastAPI(
    title="智能问答 API",
    version="0.1.0",
    description=(
        "企业内部文档问答服务。\n\n"
        "**第一次用，请打开中文试用页 → "
        "[http://127.0.0.1:8000/](http://127.0.0.1:8000/)**\n\n"
        "本页（Swagger）是接口参数文档，界面英文，给开发时看字段用。\n\n"
        "- 业务逻辑来自 main.py，本层只负责收发"
    ),
    lifespan=lifespan,
)


# 中文试用页的文件路径（web/index.html，和本文件同目录）
_WEB_INDEX = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "web", "index.html"
)


@app.get("/", include_in_schema=False)
def index():
    """中文试用页。只调 /ask 一个接口；/docs 留着看参数。"""
    return FileResponse(_WEB_INDEX, media_type="text/html; charset=utf-8")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="用户问题")
    session_id: str = Field(
        "default", max_length=64,
        description="会话标识。同一个 id 共享对话历史，换一个就是新会话。",
    )
    mode: str = Field(
        "assistant",
        description="strict（查不到就拒答）/ assistant（可用常识但要声明）/ agent（模型决定查不查）",
    )


class AskResponse(BaseModel):
    answer: str
    route: str = Field(..., description="rag / reject / agent / error")
    tokens: int
    steps: int = Field(0, description="只有 agent 模式有意义")
    hits: int = Field(0, description="检索命中的块数")
    turn_id: str = Field(..., description="轨迹号，去 logs/trace-*.jsonl 里搜它")
    elapsed_ms: int


def _get_hm(session_id, mode):
    """取会话，没有就建一个。

    注意 mode 是在**建会话时**定死的：HistoryManager 的 system prompt
    只在构造时传入。同一个 session 换 mode 不会生效 —— 想换就换个 session_id。
    这个取舍是有意的：一个会话前后用两套规则，模型行为会更难解释。
    """
    hm = _SESSIONS.get(session_id)
    if hm is not None:
        return hm

    if len(_SESSIONS) >= MAX_SESSIONS:
        oldest = next(iter(_SESSIONS))
        _SESSIONS.pop(oldest, None)

    hm = hist.HistoryManager(_CLIENT, core.MODEL, core.SYSTEM_RULES[mode])
    _SESSIONS[session_id] = hm
    return hm


@app.get("/health")
def health():
    """探活。生产环境里负载均衡靠它判断这个实例还能不能接流量。"""
    return {
        "ok": True,
        "model": core.MODEL,
        "sessions": len(_SESSIONS),
        "max_sessions": MAX_SESSIONS,
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """问一句，答一句。"""
    mode = req.mode if req.mode in core.SYSTEM_RULES else "assistant"
    t0 = time.perf_counter()

    trace = tl.TurnTrace(req.question, mode, session=req.session_id)
    trace.start()

    # 整段处理都在锁里。
    # 为什么锁这么粗：HistoryManager 不是线程安全的，同一会话两个请求并发进来
    # 会把历史写乱。代价是不同会话之间也串行 —— 这是「先正确，再谈吞吐」的取舍。
    # 真要提并发，下一步是把会话存储换成带锁的容器，或者干脆放到 Redis。
    with _LOCK:
        hm = _get_hm(req.session_id, mode)
        try:
            if mode == "agent":
                answer, tokens, steps = core.run_agent(
                    req.question, hm, _CLIENT, trace=trace
                )
                route, hits = "agent", 0
            else:
                res = core.answer_rag_core(
                    req.question, hm, _CLIENT, mode=mode, echo=False, trace=trace
                )
                answer = res["answer"]
                tokens = res["tokens"]
                steps = 0
                route = res["route"]
                hits = len(res["hits"])
        except Exception as exc:                   # noqa: BLE001
            trace.route("error", reason=type(exc).__name__)
            trace.final("", 0, 0)
            # 对外不吐堆栈：堆栈里可能有内部路径和 key 的碎片。
            raise HTTPException(
                status_code=500, detail=f"处理失败：{type(exc).__name__}"
            ) from exc

    trace.route(route)
    trace.final(answer, tokens, steps)

    return AskResponse(
        answer=answer,
        route=route,
        tokens=tokens,
        steps=steps,
        hits=hits,
        turn_id=trace.turn_id,
        elapsed_ms=int((time.perf_counter() - t0) * 1000),
    )


@app.delete("/session/{session_id}")
def reset_session(session_id: str):
    """清空一个会话的历史，等价于命令行的 /reset。"""
    with _LOCK:
        existed = _SESSIONS.pop(session_id, None) is not None
    return {"reset": existed, "session_id": session_id}
