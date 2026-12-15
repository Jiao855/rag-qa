# -*- coding: utf-8 -*-
"""
vector_store.py —— 向量库：切块 + 编码 + 入库 + 检索

============================================================
这个文件是 RAG 里那个「R」（Retrieval）的全部实现
============================================================

一条铁律，先记住再往下看：
    这个文件里没有任何一行代码调用对话模型。
    它只负责「找」，不负责「说」。

    找 = 从文档库里挑出最相关的几块（本文件）
    说 = 看着这几块组织成人话（main.py）

分开的好处非常实际：
    1. 它可以单独跑、单独测，不花一分钱对话额度
    2. 检索错了就是检索错了，不会和「模型答错」混在一起，排查有方向
    3. 面试官问「你的检索怎么做的」，你能拿出一个独立的东西给他看

============================================================
两个阶段
============================================================
入库（build_index，只做一次，文档变了才重做）：
    文档 → 切块 → 每块编码成 1024 维向量 → 存成两个文件

查询（search，每次提问都做）：
    问题 → 编码成向量 → 和库里每个向量算余弦相似度 → 取前 k 个

两个文件分工：
    index.npz   纯数字，存所有向量（float32 矩阵，n 行 × 1024 列）
    index.json  块文本 + 元数据（来源、块号、在原文的位置）

为什么向量单独存 npz 不存 json：
    1024 个浮点数写成 json 文本会膨胀将近十倍，读取还要重新解析。
    npz 是 numpy 的二进制格式，一次矩阵乘法就能读进来，快几十倍。
"""

import json
import math
import os
import re
import time
from collections import Counter, defaultdict

import httpx
import numpy as np
from openai import OpenAI
from urllib.parse import urlsplit

# ============================================================
# 1. 配置
# ============================================================

# 网关地址（阿里云百炼专属网关，OpenAI 兼容模式）
BASE_URL = "https://ws-o7q1j9lmyundnteu.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"

# 向量模型。必须和查询时用的是同一个，否则库里的老向量全部作废。
EMBED_MODEL = "qwen3.7-text-embedding-flash"

# 切块参数。为什么是这两个数：
#   chunk_size=300：中文约等于 300 字。一个自然段通常 150~250 字，
#                   300 能装下一个完整论点，又不至于混进三个不同主题。
#   overlap=60：    相邻块重叠 60 字。防止答案正好被切在边界上，
#                   两边各有一半，检索到哪一块都不完整。
# 这两个数不是定论，你改了会看到效果变化 —— 那才是你自己的参数。
CHUNK_SIZE = 300
OVERLAP = 60

# ---- 结构解析（v7.6）----
#
# 参考文献区要不要入库。默认 False，这个默认值是实测推出来的：
#   原本的设想是「参考文献是纯噪声，直接不入库」。
#   量完 eval_set 才发现有 4 条 gold 就落在参考区 ——
#     E02 本综述共 42 篇参考文献 / E03 近三年 18 篇
#     E06 Jain 公平指数出自 DEC TR-301 / E07 LSTM 原论文 Neural Computation 1997
#   也就是说：对制度类问题它是噪声，对「哪篇论文、哪一年、哪个期刊」这类
#   文献计量问题是唯一的答案来源。删掉 40 块，这几道题的召回直接归零。
# 所以这里只打标签（doc_type="reference"）不删除；
# 真要「只在制度类里搜」，那是查询时用 doc_types 过滤，不是入库时删。
DROP_REFERENCE = False

# 块的最短长度。作用是拦「只有标题、没有正文」的块 ——
# 比如「5 小结」这一行单独成块，只有 4 个字，占 top-k 名额却答不了任何问题。
# 只当门限用，不做通用去噪（通用去噪要动语料，得先量再动）。
MIN_CHUNK_CHARS = 12

# PDF 全文少于这个字数，认为是扫描件（没有文字层），跳过不入库。
MIN_PDF_CHARS = 20

# 一次请求编码多少块。批量传比循环单条快得多，也不容易触发限流。
# 10 是个保守值，块多的时候可以调到 25。
BATCH_SIZE = 10

# 索引文件放在本文件同目录下，这样不管从哪个目录启动程序都能找到
_HERE = os.path.dirname(os.path.abspath(__file__))
VEC_PATH = os.path.join(_HERE, "index.npz")
META_PATH = os.path.join(_HERE, "index.json")


# ============================================================
# 2. 读 Key 与建客户端
# ============================================================

def get_api_key():
    """按优先级取 API Key：同目录 .env 文件 → 系统环境变量。

    优先读 .env 是为了让这个项目可以整个拷走给别人跑，
    不依赖对方有没有配过 Windows 环境变量。
    """
    try:
        # python-dotenv 不在也不影响，下面还有环境变量兜底
        from dotenv import load_dotenv
        load_dotenv(os.path.join(_HERE, ".env"))
    except Exception:
        pass

    key = os.getenv("DASHSCOPE_API_KEY")
    if not key:
        raise RuntimeError(
            "没有读到 DASHSCOPE_API_KEY。\n"
            "请在 智能问答应用 目录下建一个 .env，写一行：\n"
            "DASHSCOPE_API_KEY=你的key"
        )
    return key


def _client():
    """建一个 OpenAI 兼容客户端。只用于调 embedding 接口。

    注意：这个客户端也能调对话模型，但本文件里一次都没有调。
    """
    return OpenAI(api_key=get_api_key(), base_url=BASE_URL)


# ============================================================
# 3. 切块
# ============================================================

# 句子结束符。中文句号问号感叹号分号，加英文的 ! ? ; 和换行。
#
# 英文句点单独处理：只在「点 + 空白」时才当作句子结束。
#   因为英文句号后面必然跟空格，而「3.2 节」「v1.0」「1.5 倍」里的点后面
#   紧跟数字，不会被误切。这样一箭双雕：
#     中文数值不被切碎（原来的顾虑）
#     英文长段落能被切开（不加这条的话，一段英文摘要 2000 字一个句子，
#     会变成一个巨型块，检索时它永远只能整体命中或整体落选）
_SENT_END = re.compile(r"[。！？；!?;\n]|\.(?=\s)")


def _sentence_spans(text):
    """把文本切成一句一段，返回每一句的 (起始位置, 结束位置)。

    为什么要返回位置而不只是句子本身：
        后面做「引用溯源」时要告诉用户「这句话来自原文第 800 个字符」，
        现在不留位置，到时候就得返工重切。
    """
    spans = []
    start = 0
    for m in _SENT_END.finditer(text):
        end = m.end()
        # 全是空白或纯标点的片段不要（比如连续两个换行）
        if text[start:end].strip():
            spans.append((start, end))
        start = end
    # 最后一句可能没有结束符，也要收进来
    if start < len(text) and text[start:].strip():
        spans.append((start, len(text)))
    return spans


def split_text(text, source, chunk_size=CHUNK_SIZE, overlap=OVERLAP,
               base_offset=0, section="", doc_type="other", page=None):
    """把一整篇文本切成若干块，每块带元数据返回。

    切法：按句子累加，累到接近 chunk_size 就断开。
    不用「每 300 个字符硬切一刀」，是因为那样会把「张启明负责华东区三」和
    「个仓库」切成两半，两边都读不懂。

    重叠的实现：新块的开头，往前回退几句，回退的总字数不超过 overlap。

    ★ v7.6 起这个函数只负责「在一段连续文本内切」。
      它不知道这段文本是从哪一章来的，也不知道是不是参考文献 ——
      那件事交给 parse_document 做，切完再把 section / page / doc_type
      盖到每一块上（参数就在这里，base_offset 保证 start 仍是全文坐标）。
      为什么要分两层：切分算法不该关心文档结构，结构解析不该关心句子边界。
      混在一起写，改一个参数两件事一起变，出问题分不清是哪个的错。
    """
    spans = _sentence_spans(text)
    chunks = []
    i = 0

    while i < len(spans):
        start = spans[i][0]
        end = spans[i][1]

        # 从这一句开始，能塞多少整句塞多少
        j = i
        while j + 1 < len(spans) and (spans[j + 1][1] - start) <= chunk_size:
            j += 1
            end = spans[j][1]

        seg = text[start:end].strip()
        if seg:
            chunks.append({
                "text": seg,
                "source": source,       # 来自哪个文件
                "index": len(chunks),   # 第几块（parse_document 会按整篇重编号）
                "start": base_offset + start,   # 在全文中的字符位置（引用溯源用）
                "page": page,           # 第几页（PDF 才有，其他格式是 None）
                "section": section,     # 所属章节标题路径
                "doc_type": doc_type,   # policy / manual / paper / reference / other
            })

        # 已经到最后一句了，收工
        if j + 1 >= len(spans):
            break

        # 回退找重叠起点：从块尾往前退，退到快超过 overlap 就停
        k = j
        while k > i and (spans[j][1] - spans[k][0]) <= overlap:
            k -= 1

        # k+1 一定大于 i，保证每轮至少往前走一句，不会死循环
        i = k + 1
        if i > j:
            i = j + 1

    return chunks


# ============================================================
# 3.5 解析：把「一坨文本」变成「带结构的段」（v7.6）
# ============================================================
#
# 为什么要在切块之外再加一层：
#   旧的链路是「文件 → 一坨文本 → 按字数切 → 入库」。
#   这里面有个看不见的损失 —— 文本是从哪一章来的、是不是参考文献、
#   在第几页，全在「变成一坨」那一步丢掉了。丢掉之后三件事都做不了：
#     · 切块只能按字数切，会把「3.1 节」的标题和上一节的尾巴缝在一块
#     · 回答末尾打不出「依据：员工手册 第 3 章 第 2 页」
#     · 想问「只在制度类里搜」时，库里没有类型字段可用
#   一句话：结构不是排版细节，它是检索和溯源的坐标系。丢一次，三处返工。
#
# 这层的产物只有一个：带 section / page / doc_type 的块列表。
# 切分（split_text）和检索（search）都只是它的下游。

# 文档类型。名字用英文是为了将来能直接当过滤参数写进接口，
# 显示的时候再查这张表 —— 中文字段名在 URL 和 json 里很容易出编码问题。
DOC_TYPE_CN = {
    "policy": "制度",      # 制度、规定、办法、说明类（排班说明、产品 FAQ）
    "manual": "手册",      # 员工手册这类成册的规范
    "paper": "文献",       # 综述、论文、研究报告
    "reference": "参考文献",  # 参考文献区里的条目
    "other": "其他",       # 认不出来的（比如测试用的人事样例）
}

# 按文件名判类型的规则表。顺序即优先级，先命中先用。
#
# 为什么用文件名而不是分类模型：
#   这一步的错法很贵 —— 判错类型，后续「只在制度里搜」就会搜错范围。
#   而文件名是人写给自己看的，信息量比正文开头两百字还高。
#   真实项目到这里通常是「人工标 + 规则兜底」，模型打标要等标了足够样本才划算。
_DOC_TYPE_RULES = [
    ("manual", ("手册",)),
    ("paper", ("综述", "论文", "文献", "研究", "报告", "abstract")),
    ("policy", ("制度", "规定", "办法", "规范", "流程", "说明", "faq", "公告", "通知")),
]

# ---- 标题识别 ----
#
# 五类写法，按可靠性排序。真要把这层做扎实是几十条规则 + 字号/加粗信息，
# 这里只覆盖中文文档里最常见的五种，够用且每条都能解释。
_HEAD_MD = re.compile(r"^(#{1,6})\s+(\S.*?)\s*#*$")
# 第X章 / 第X节 / 第X篇（含阿拉伯数字）
_HEAD_CN = re.compile(
    r"^第\s*([一二三四五六七八九十百零〇0-9]{1,4})\s*(章|节|篇)\s*[、.．:：]?\s*(.{0,40})$")
# 一、二、三、这种中文序号
_HEAD_ENUM = re.compile(r"^([一二三四五六七八九十]{1,3})\s*[、.．]\s*(\S.{0,38})$")
# 1 / 2.2 / 2.2.1 这种数字编号（后面必须有空白，避免把 1.5倍 当标题）
_HEAD_NUM = re.compile(r"^(\d+(?:\.\d+){0,3})\s+(\S.{0,38})$")
# 摘要 / Abstract / 参考文献 这类固定标题
_HEAD_SPECIAL = re.compile(
    r"^(摘要|Abstract|ABSTRACT|关键词|关键字|Keywords|KEYWORDS|"
    r"参考文献|References|REFERENCES|Bibliography|目录|附录|致谢)\s*[：:]?\s*$")

# 标题行里不该出现的字符。出现任何一个，说明这是一句话，不是标题。
_BAD_HEAD_CHARS = "，。；！？"

# 参考文献区的标题（用来给整段打 doc_type）
_REF_HEAD = re.compile(r"^(参考文献|References|REFERENCES|Bibliography)$")

# 参考文献条目的行首特征：[12] 开头。
# 为什么只认 [n]、不认 DOI / IEEE / et al.：
#   正文里提到「IEEE 802.11」「et al.」太常见，按词判会误杀正文段落。
#   [n] 开头是引文条目独有的排法，准确率高得多。
_CITE_LINE = re.compile(r"^\s*\[\d{1,3}\]\s*\S")


def _heading_of(line):
    """判断一行是不是标题。是则返回 (层级, 标题)，否则 None。

    三层把关，缺一不可：
        1. 长度 ≤ 46 —— 标题不会长到两三行
        2. 不含句号逗号分号问号 —— 含说明是句子
        3. 数字开头时，标题不能以「年/月/日/个/次/元/%」起头
           —— 「2023 年 4 月加入公司」这种行文会骗过第 1、2 条
    """
    s = line.strip()
    if not s or len(s) > 46:
        return None
    if any(c in s for c in _BAD_HEAD_CHARS):
        return None
    if s.endswith(("、", "：", ":")):
        return None

    if _HEAD_SPECIAL.match(s):
        return (1, s)

    m = _HEAD_MD.match(s)
    if m:
        return (len(m.group(1)), m.group(2).strip())

    m = _HEAD_CN.match(s)
    if m:
        # 章/篇 当一级，节当二级
        return (1 if m.group(2) in ("章", "篇") else 2, s)

    m = _HEAD_ENUM.match(s)
    if m:
        return (2, s)

    m = _HEAD_NUM.match(s)
    if m:
        title = m.group(2)
        if title.startswith(("年", "月", "日", "个", "次", "元", "%")):
            return None
        # 1 → 一级，2.2 → 二级，2.2.1 → 三级
        return (min(m.group(1).count(".") + 1, 4), s)

    return None


def _split_sections(text):
    """按标题把全文切成若干节，返回

        [{"section": "请假 / 年假", "level": 2, "start": 12, "end": 157, "is_ref": False}, ...]

    section 是**标题路径**而不是单个标题：
        「请假 / 年假」这种写法在引用时能直接读出来（员工手册 · 请假 / 年假），
        也不会因为两个文件都有「概述」而混淆。

    层级用栈维护：遇到三级标题，就丢掉栈里 ≥3 级的，压入自己。
    这样「1 引言 → 1.1 范围 → 1.1.1 xxx」会得到三级路径，
    而遇到新的「2 国内外研究现状」时，1.x 的内容不会串到 2 下面。
    """
    secs = []
    stack = []                      # [(level, title), ...]
    cur = {"section": "", "level": 0, "start": 0, "is_ref": False}
    offset = 0

    for line in text.splitlines(keepends=True):
        h = _heading_of(line)
        if h:
            # 收掉上一节（只有标题没有正文的，也要收，交给 parse_document 判）
            if text[cur["start"]:offset].strip():
                cur["end"] = offset
                secs.append(cur)
            lvl, title = h
            stack = [x for x in stack if x[0] < lvl] + [(lvl, title)]
            cur = {
                "section": " / ".join(t for _, t in stack),
                "level": lvl,
                "start": offset,
                "is_ref": bool(_REF_HEAD.match(title.strip())),
            }
        offset += len(line)

    if text[cur["start"]:].strip():
        cur["end"] = len(text)
        secs.append(cur)
    return secs


def _classify(name):
    """按文件名判 doc_type。只有政策/手册/文献三类，其余记 other。"""
    low = os.path.basename(name).lower()
    for dtype, keys in _DOC_TYPE_RULES:
        if any(k in low for k in keys):
            return dtype
    return "other"


def _is_citation_block(text):
    """一块内容是不是参考文献条目。

    判据：多数非空行以 [n] 开头。一段引文列表通常是 2~3 条挤成一块，
    所以「≥2 行」就够判了；单行块要求整块就是一条。
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    n = sum(1 for ln in lines if _CITE_LINE.match(ln))
    return n >= 2 or (n == 1 and len(lines) == 1)


def _page_of(pos, page_spans):
    """字符位置 → 页码。page_spans 是 [(起, 止, 页码), ...]。

    线性扫（页数很少，不值得为它引 bisect）。
    落在页间空白（我们插入的换行）时，返回最近的前一页。
    """
    if not page_spans:
        return None
    last = page_spans[0][2]
    for start, end, page in page_spans:
        if pos < start:
            return last
        if pos <= end:
            return page
        last = page
    return last


def parse_document(name, content, page_spans=None,
                   chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """一篇文档 → 带结构的块列表。返回 (chunks, stats)。

    和旧链路的区别只有一条：**在章节内切，跨章节不合并**。
        旧：整篇当一个文本流按字数切，第 2.2 节的尾巴和第 2.3 节的标题缝在一块
        新：每节各自切，块永远不会横跨两个章节

    为什么这条重要：
        块是检索的最小单位。一块里混了两个主题，向量就是两个主题的平均，
        问哪个都不够像。这和「把上一轮问题和当前问题拼成一句去检索」是同一个错，
        只不过一个发生在对话层，一个发生在入库层。
    """
    stats = {"sections": 0, "title_only": 0, "too_short": 0,
             "ref_chunks": 0, "dropped_ref": 0}

    secs = _split_sections(content)
    stats["sections"] = len(secs)

    out = []
    for s in secs:
        body = content[s["start"]:s["end"]]

        # 只有标题行、没有正文 —— 不单独成块。
        # 这种情况在新结构里很常见（「2 国内外研究现状」下面直接是 2.1），
        # 旧链路里它会被并进下一节，看不出问题；现在分节切就会冒出一个
        # 十几字的孤立块。这类块几乎不可能答对任何问题，只会占 top-k 名额。
        first_nl = body.find("\n")
        rest = body[first_nl + 1:] if first_nl >= 0 else ""
        if not rest.strip():
            stats["title_only"] += 1
            continue

        dtype = "reference" if s["is_ref"] else _classify(name)

        for c in split_text(body, name, chunk_size, overlap,
                            base_offset=s["start"],
                            section=s["section"],
                            doc_type=dtype):
            if len(c["text"].strip()) < MIN_CHUNK_CHARS:
                stats["too_short"] += 1
                continue
            # 页码按块首字符算。一块跨两页时记起始页 ——
            # 精确到「行」要存每行偏移，成本远超收益；
            # 「第 3 页起」已经够人翻回去了。
            if page_spans:
                c["page"] = _page_of(c["start"], page_spans)
            # 正文里夹着的引文列表（没有「参考文献」标题的那种文档）
            if c["doc_type"] != "reference" and _is_citation_block(c["text"]):
                c["doc_type"] = "reference"
            out.append(c)

    # 参考文献块要不要丢。默认不丢，理由见 DROP_REFERENCE 注释。
    if DROP_REFERENCE:
        kept = [c for c in out if c["doc_type"] != "reference"]
        stats["dropped_ref"] = len(out) - len(kept)
        out = kept

    stats["ref_chunks"] = sum(1 for c in out if c["doc_type"] == "reference")

    # 块号按整篇重编号：split_text 是按「这一节」编的，跨节会重号。
    # 块号在 main.py 里被用来拼判重指纹（source#index），重号会让两道
    # 不同的判断（agent 判重、双路融合）对同一批块得出不同结论。
    for i, c in enumerate(out):
        c["index"] = i
    return out, stats


# 支持的文件类型。
#   docx：真实企业知识库里的文档基本都是 Word，只认 txt/md 的话，
#         用户每加一份都得先手工另存一遍，这个环节早晚会出错。
#   pdf：合同、论文、扫描件的主力格式。用 PyMuPDF 逐页抽，因为它是
#         唯一一个能把「第几页」无损带出来的入口 —— 换 pypdf 也行，
#         但分栏和表格的抽取质量差一截。
_SUPPORTED = (".txt", ".md", ".docx", ".pdf")


def _read_pdf(path):
    """从 PDF 抽文字，返回 (全文, 页码表)。页码表是 [(起, 止, 页码), ...]。

    为什么逐页抽、而不是整本一次抽：
        整本抽完就只剩一坨字，页码信息没了 —— 而页码正是 PDF 相对于
        txt/md 唯一多出来的东西。丢了它，「依据：xxx 第 3 页」就编不出来。
        所以按页抽、按页记偏移，合成全文时把每页的字符区间存下来。

    抽不出文字怎么办（扫描件）：
        打印警告并返回空，让上层跳过 —— **不静默入库空块**。
        空块不会报错，它只是永远检索不到，还会让「文档数 10 个、块数 30 个」
        这种统计看着正常。降级必须可见，这是 README 第 11 条的同一条原则。
        OCR 和表格还原不在这里做，真需要就接 minerU 或 docling。
    """
    try:
        import pymupdf as fitz       # 新版本的正名（import fitz 会打弃用警告）
    except ImportError:
        try:
            import fitz             # 老版本只有这个名字
        except ImportError:
            raise RuntimeError(
                "读 PDF 需要 PyMuPDF。装一下：pip install pymupdf\n"
                "（不想装也有替代：pypdf 纯 Python，但分栏/表格抽取质量差一些）")

    doc = fitz.open(path)
    parts = []
    spans = []
    cursor = 0
    empty_pages = 0

    for page_no, page in enumerate(doc, start=1):
        t = page.get_text() or ""
        if not t.strip():
            empty_pages += 1
            continue
        if parts:
            parts.append("\n\n")
            cursor += 2
        spans.append((cursor, cursor + len(t), page_no))
        parts.append(t)
        cursor += len(t)

    full = "".join(parts)

    if len(full.strip()) < MIN_PDF_CHARS:
        print(f"  [跳过] {os.path.basename(path)}："
              f"{len(doc)} 页都抽不出文字（多半是扫描件，没有文字层）。"
              f"需要 OCR 请接 minerU / docling，本项目不处理。")
        return "", []

    if empty_pages:
        print(f"  [警告] {os.path.basename(path)}：{empty_pages} 页没有文字层，"
              f"这些页的内容不会入库（其余 {len(spans)} 页正常）")

    return full, spans


def _read_docx(path):
    """从 .docx 里抽出纯文本。

    为什么不用 python-docx：
        它要额外装包。而 docx 本质就是一个 zip 包，正文全在
        word/document.xml 里，用标准库 zipfile + 正则就能抠出来。
        少一个依赖，别人拿到这个项目就能直接跑。

    怎么抠（顺序很重要）：
        1) 打开 zip，读 word/document.xml
        2) 按段落切开 —— Word 里一段就是一个 <w:p> ... </w:p>
        3) 每段内部只留 <w:t> 标签之间的文字，其余全是排版信息，丢掉
        4) XML 里的 &amp; &lt; &gt; 还原成字符，再去掉首尾空白
        5) 段落之间用 \n\n 拼回去

    为什么第 2 步必须在第 3 步之前：
        如果先把全文的 <w:t> 抠出来拼成一个字符串，段落边界就没了，
        整篇 2 万多字会粘成一坨，切块时找不到句子边界，
        结果就是被切成几个巨型块 —— 这种错不会报错，只会让检索变差。

    已知局限：图片、页眉页脚、脚注里的文字抽不出来。
    对本项目不影响 —— 要检索的是正文论述，不是页眉。
    """
    import zipfile
    from xml.sax.saxutils import unescape

    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8")

    # <w:p> 有带属性的写法（<w:p w14:paraId="...">），所以不能只匹配 "<w:p>"
    para_blocks = re.findall(r"<w:p[ >].*?</w:p>", xml, re.S)

    lines = []
    for block in para_blocks:
        # 一段之内可能被拆成多个 run（Word 为了记格式会这么干），全部拼起来
        runs = re.findall(r"<w:t[^>]*>(.*?)</w:t>", block, re.S)
        line = unescape("".join(runs)).strip()
        if line:
            lines.append(line)

    # 段落之间是天然的语义边界，用空行隔开
    return "\n\n".join(lines)


def load_documents(docs_dir):
    """读入目录下所有 .txt / .md / .docx / .pdf。

    返回 [{"name": 文件名, "text": 全文, "page_spans": 页码表或 None}, ...]

    为什么不再返回 (文件名, 全文) 这种元组：
        PDF 多带一样东西 —— 页码表。用元组就得再加一个位置，
        调用的地方按位置取值，加字段时谁都不会发现自己漏改。
        改字典之后，缺字段是 KeyError，加字段是 .get()，错法立刻可见。
    """
    if not os.path.isdir(docs_dir):
        raise FileNotFoundError(f"文档目录不存在：{docs_dir}")

    docs = []
    for name in sorted(os.listdir(docs_dir)):
        if not name.lower().endswith(_SUPPORTED):
            continue

        path = os.path.join(docs_dir, name)
        page_spans = None

        if name.lower().endswith(".docx"):
            content = _read_docx(path)
        elif name.lower().endswith(".pdf"):
            content, page_spans = _read_pdf(path)
        else:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
            except UnicodeDecodeError:
                # 中文 txt 有相当一部分是 GBK，直接用 utf-8 读会整个程序崩掉
                with open(path, "r", encoding="gbk", errors="ignore") as f:
                    content = f.read()

        if content.strip():
            docs.append({"name": name, "text": content, "page_spans": page_spans})
        elif name.lower().endswith(".pdf"):
            # 空 PDF 在 _read_pdf 里已经打过警告了，这里不再重复；
            # 走到这说明是扫描件，跳过是对的，但要在统计里体现出来。
            continue
    return docs


# ============================================================
# 4. 编码（把文字变成向量）
# ============================================================

def _normalize(mat):
    """把每一行向量除以其长度，变成单位向量。

    这一步不是为了好看，是为了把「余弦相似度」简化成「点积」：
        cos(a,b) = a·b / (|a|·|b|)
        当 |a|=|b|=1 时，cos(a,b) 就等于 a·b

    变成纯点积之后，整个库的检索可以用一次矩阵乘法算完，
    不需要 for 循环 600 次。
    """
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    # 防止出现全零向量导致除零
    norms[norms == 0] = 1.0
    return mat / norms


def embed_texts(texts, verbose=False):
    """把一批文本编码成向量矩阵，形状 (n, 1024)，已归一化。

    批量传（一次 10 条）而不是循环单条请求：
        一样的总 token，但请求数从 n 次降到 n/10 次，
        网络往返时间省下来，也更不容易触发限流。
    """
    client = _client()
    vecs = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)

        # 按 index 排序再取。
        # 接口文档说返回顺序和输入一致，但那是「通常」。
        # 排一次序的代价是零，不排的代价是整个库的向量和文本错位 —— 而这种错
        # 不会报错，只会让检索结果莫名其妙。这种便宜必须占。
        items = sorted(resp.data, key=lambda d: d.index)
        vecs.extend([d.embedding for d in items])

        if verbose:
            done = min(i + BATCH_SIZE, len(texts))
            print(f"    已编码 {done}/{len(texts)} 块")

    mat = np.asarray(vecs, dtype=np.float32)
    return _normalize(mat)


# ============================================================
# 5. 入库（离线，一次性）
# ============================================================

def build_index(docs_dir, vec_path=VEC_PATH, meta_path=META_PATH,
                chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """读文档 → 切块 → 编码 → 落盘。返回统计信息。

    文档没变就不用重跑。文档变了要重跑，因为块变了，向量也就变了。
    """
    t0 = time.time()

    docs = load_documents(docs_dir)
    if not docs:
        raise RuntimeError(
            f"{docs_dir} 里没有可读的文档（.txt / .md / .docx / .pdf）")

    # 逐篇解析切块，全部汇总到一个列表里
    chunks = []
    for d in docs:
        got, st = parse_document(d["name"], d["text"], d["page_spans"],
                                 chunk_size, overlap)
        chunks.extend(got)
        extra = f"，{st['sections']} 节"
        if st["title_only"]:
            extra += f"，跳过无正文标题 {st['title_only']} 处"
        if st["too_short"]:
            extra += f"，跳过过短块 {st['too_short']} 块"
        if st["ref_chunks"]:
            extra += f"（参考类 {st['ref_chunks']} 块）"
        if st["dropped_ref"]:
            extra += f"，已丢弃参考类 {st['dropped_ref']} 块"
        print(f"  {d['name']}：{len(d['text'])} 字 → {len(got)} 块{extra}")

    types = Counter(c["doc_type"] for c in chunks)
    print("  类型分布：" + "  ".join(
        f"{DOC_TYPE_CN.get(t, t)} {n}" for t, n in types.most_common()))

    texts = [c["text"] for c in chunks]
    print(f"  合计 {len(chunks)} 块，开始编码（模型 {EMBED_MODEL}）")

    mat = embed_texts(texts, verbose=True)

    # 存向量：二进制，n×1024
    np.savez_compressed(vec_path, vectors=mat)

    # 存文本和元数据：json 方便人眼检查，出问题能直接打开看
    meta = {
        "embed_model": EMBED_MODEL,      # 记下来，查询时校验，防止换了模型还在用老库
        "dim": int(mat.shape[1]),
        "chunk_size": chunk_size,
        "overlap": overlap,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(chunks),
        "drop_reference": DROP_REFERENCE,
        "doc_types": dict(types),
        "chunks": chunks,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return {
        "docs": len(docs),
        "chunks": len(chunks),
        "dim": int(mat.shape[1]),
        "seconds": round(time.time() - t0, 1),
    }


# ============================================================
# 6. 检索（在线，每次提问）
# ============================================================

# 「索引比代码旧」的提示只打一次，避免每次检索刷屏
_WARNED_OLD_INDEX = False


def load_index(vec_path=VEC_PATH, meta_path=META_PATH):
    """把索引读进内存。同时校验模型是否一致。"""
    if not os.path.exists(vec_path) or not os.path.exists(meta_path):
        raise FileNotFoundError(
            "索引不存在。先运行一次：python build_index.py"
        )

    mat = np.load(vec_path)["vectors"]
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # 两个文件必须说同一件事：向量第 k 行 ↔ chunks 第 k 块。
    # 只写成功一个（磁盘满、进程被杀、两次 os.replace 之间断电）就会错位，
    # 而错位**不会在任何地方报错**，只会让检索结果莫名其妙。
    # 所以这里把它变成一句明确的失败，而不是继续用。
    n_chunks = len(meta.get("chunks") or [])
    if n_chunks and int(mat.shape[0]) != n_chunks:
        raise RuntimeError(
            f"索引文件不一致：向量 {int(mat.shape[0])} 行，文本 {n_chunks} 块。"
            "\n多半是上次写盘只成功了一半。重跑一次 python ingest.py --rebuild"
            " 即可修好（会消耗 embedding 额度）。")

    # 换过模型就必须重建索引，否则向量不在同一个坐标系里，
    # 算出来的相似度毫无意义 —— 但也不会报错，只是结果全错。
    if meta.get("embed_model") != EMBED_MODEL:
        raise RuntimeError(
            f"索引是用 {meta.get('embed_model')} 建的，"
            f"当前代码用的是 {EMBED_MODEL}。请重新运行 build_index.py"
        )

    # 代码更新了、索引没重建，是这套流程里最容易出现的一种「不一致」：
    # 程序照常能跑，只是出处里没有章节、--policy 过滤永远搜不到东西。
    # 这种错不会报错，所以必须自己说出来。只提示一次，避免每轮刷屏。
    global _WARNED_OLD_INDEX
    chunks = meta.get("chunks") or []
    if chunks and "doc_type" not in chunks[0] and not _WARNED_OLD_INDEX:
        _WARNED_OLD_INDEX = True
        print("[提示] 当前索引是 v7.5 或更早建的：没有 section / page / doc_type，"
              "出处只能显示到文件名。\n"
              "       重新运行 python build_index.py 可以补上（会消耗 embedding 额度）。")

    return mat, meta


def cite(hit, sep=" · "):
    """把一块的元数据压成一行出处，给屏幕和 prompt 共用。

        "员工手册.md · 请假 / 年假 · 第 2 页"
        "项目排班说明.md · 排班规则"        （非 PDF 没有页码，自动省掉）

    为什么单独抽一个函数：
        出处这一行要在三个地方出现（prompt 里的参考资料头、/find 的屏幕输出、
        agent 工具回填的文本）。抄三遍的下场是改一次漏一处，
        然后模型看到的和屏幕上显示的对不上 —— 这种不一致最难查，因为两边都「看着对」。
    """
    parts = [hit.get("source") or "未知文件"]
    sec = (hit.get("section") or "").strip()
    if sec:
        segs = [x for x in sec.split(" / ") if x]
        # 路径第一段常常就是文档标题（md 的 H1、docx 的首行大标题），
        # 和文件名是同一件事，读出来是「员工手册.md · 员工手册（节选） / 请假」。
        # 重复的那段去掉，只留真正有信息量的层级。
        stem = os.path.splitext(parts[0])[0]
        if len(segs) > 1 and stem and (stem in segs[0] or segs[0] in stem):
            segs = segs[1:]
        if segs:
            parts.append(" / ".join(segs))
    page = hit.get("page")
    if page:
        parts.append(f"第 {page} 页")
    return sep.join(parts)


# ============================================================
# 3.5 只读查询（v7.8）—— 给 agent 的 list_docs / read_section 用
# ============================================================

def read_meta(meta_path=META_PATH):
    """只读文本元数据，不碰向量。

    为什么单独开一个、不复用 load_index()：
        load_index() 会连 index.npz 一起 np.load —— 那是检索要用的。
        「有哪些文档」「这一节在哪块」只需要 index.json 就够，
        没必要为了看一眼目录把 1.2MB 向量搬进内存；
        也顺手避开了「向量文件坏了，连看目录都失败」这种没必要的耦合。
    """
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def doc_catalog(meta_path=META_PATH):
    """文档目录：每份文档的章节顺序、块数、字数。

    章节按**首次出现的顺序**去重，不排序：
        排序后的顺序和原文对不上，模型据此判断「这章在哪」就会错，
        而它错的时候不会说「我猜错了」，会直接编一个位置。
    """
    meta = read_meta(meta_path)
    seen, order = {}, []

    for c in meta.get("chunks") or []:
        src = c.get("source") or "未知文件"
        if src not in seen:
            seen[src] = {
                "source": src,
                "doc_type": c.get("doc_type") or "",
                "chunks": 0,
                "chars": 0,
                "sections": [],
            }
            order.append(src)
        d = seen[src]
        d["chunks"] += 1
        d["chars"] += len(c.get("text") or "")
        sec = (c.get("section") or "").strip()
        if sec and sec not in d["sections"]:
            d["sections"].append(sec)

    return [seen[s] for s in order]


def read_section(source, section, meta_path=META_PATH, max_chars=4000):
    """按「文件名 + 章节名」取该节正文，按原文位置拼接。

    返回 (text, 真实文件名, 真实章节名, 块数)；找不到时 text 是 None。

    为什么匹配要分两级：
        模型手里的文件名可能只说了个大概（「员工手册」而库里有「员工手册.md」），
        章节名更不可能一字不差（它说「请假」，库里写的是「请假 / 年假」）。
        如果要求严格相等，结果就是它调一次失败、换个说法再调一次，
        白烧两轮。先精确后包含，命中之后把**真实**名字回给它，
        下一轮它就知道了。
    """
    meta = read_meta(meta_path)
    chunks = meta.get("chunks") or []
    if not chunks:
        return None, "", "", 0

    src = (source or "").strip()
    sec = (section or "").strip()

    # 文件名：先精确，再包含（"员工手册" → "员工手册.md"）
    cands = [c for c in chunks if (c.get("source") or "") == src]
    if not cands and src:
        cands = [c for c in chunks if src in (c.get("source") or "")]
    if not cands:
        return None, "", "", 0

    # 章节：先整串包含，再按 "/" 拆开逐段命中
    if sec:
        hit = [c for c in cands if sec in (c.get("section") or "")]
        if not hit:
            segs = [x.strip() for x in sec.replace("／", "/").split("/") if x.strip()]
            hit = [c for c in cands
                   if any(x in (c.get("section") or "") for x in segs)]
    else:
        hit = cands                       # 不给章节 = 整篇

    if not hit:
        return None, "", "", 0

    hit.sort(key=lambda c: c.get("start") or 0)
    body = "\n".join((c.get("text") or "").strip() for c in hit)
    total = len(body)
    if total > max_chars:
        body = body[:max_chars] + f"\n…（本节共 {total} 字，已截断）"

    return (body, hit[0].get("source") or src,
            hit[0].get("section") or "", len(hit))


def _allow_mask(chunks, doc_types):
    """按 doc_type 生成布尔掩码。doc_types 为空时返回 None（不过滤）。

    元数据过滤和「把不该要的块删掉」不是一回事：
        删块要重建索引，改一次语料成本一次；
        过滤是查询时的事，同一份索引能同时服务「只在制度里搜」和「全库搜」。
        所以清洗（入库时）和过滤（查询时）要分开，别混成一个开关。
    """
    if not doc_types:
        return None
    want = set(doc_types)
    return np.array([c.get("doc_type", "other") in want for c in chunks])


def search(question, k=5, vec_path=VEC_PATH, meta_path=META_PATH,
           doc_types=None):
    """检索：返回最相关的 k 个块，每块带相似度分数。

    流程就是你理解的四步：
        问题编码 → 和库中每个向量算相似度 → 排序 → 取前 k
    其中「算相似度」因为都归一化过了，退化成一次矩阵乘向量。

    doc_types：只在这些类型里搜，比如 ("policy", "manual")。
        不在范围内的块分数打成 -1，保证不会被选进 top-k ——
        注意这也包括「阈值判定」：过滤后最高分只算合规块里的最高分，
        否则「只在制度里搜」还是会被论文的高分拖着不下判。
    """
    mat, meta = load_index(vec_path, meta_path)

    # 问题也要用同一个模型编码，并用同样的方式归一化
    # 走 _embed_query 是为了复用缓存：评测里同一道题会被两种模式各问一次
    q = _embed_query(question)

    # mat 形状 (n, 1024)，q 形状 (1024,)，乘完得到 (n,) 的分数数组
    # 这就是 600 次余弦相似度，一次算完
    scores = mat @ q

    mask = _allow_mask(meta["chunks"], doc_types)
    if mask is not None:
        if not mask.any():
            return []
        scores = np.where(mask, scores, -1.0)

    # argsort 是升序，加负号变降序（分数越高越相关）
    top = np.argsort(-scores)[:k]

    results = []
    for idx in top:
        if scores[idx] < 0:      # 过滤后不够凑满 k，剩下的就是「没有」
            break
        chunk = dict(meta["chunks"][int(idx)])   # 复制一份，不改原数据
        chunk["score"] = float(scores[idx])
        results.append(chunk)
    return results


# ============================================================
# 7. 混合检索：BM25 + 向量，用 RRF 融合（v4）
# ============================================================
#
# 为什么要加第二路：
#   向量检索擅长「换个说法也能找到」（问「装载时间」能命中「加载时延」），
#   但它把整块文字压成 1024 个数字，压缩过程必然丢东西，最容易丢的就是
#   「精确字符串」—— 参考文献区几十条格式雷同的条目，压出来的坐标几乎重叠，
#   问「某某哪年发表」很难定位到正确那一条。
#
#   BM25 走的是另一条路：它不看语义，只数字面。
#   你查询里的词在这块出现过几次、这个词在全库有多罕见、这块有多长。
#   它救不了「换个说法」（字面不撞就一分不得），但你把术语 / 编号 / 人名
#   直接打进查询时，它比向量准得多。
#
# 两路怎么合 —— 这是最容易错的地方：
#   不能把分数相加。向量分是 0~1 的余弦，BM25 分是 0~30 且无上界，
#   直接加等于把米和斤相加，BM25 会把向量彻底盖住。
#   所以用 RRF：不看分数，只看名次，按 1/(60+名次) 累加。
#   它奖励「两路都排得不错」，而不是「单路冠军」。

BM25_K1 = 1.5      # 词频饱和速度。越大越不容易饱和，常用 1.2~2.0
BM25_B = 0.75      # 长度归一化强度。0 = 不管长度，1 = 完全按长度罚
RRF_K = 60         # RRF 平滑常数，业界默认 60
RRF_POOL = 20      # 每路先各取多少候选，再融合

# ---------- 精排（rerank，v6.3） ----------
#
# 两阶段检索的第二段：
#     粗筛（向量 + BM25）从全库捞 20 个候选 —— 快，但只比「整体像不像」
#     精排（cross-encoder）逐个细读，重排后取前 k —— 慢，但看得出「能不能回答」
#
# 为什么粗筛不可省：
#     cross-encoder 的输入是「问题 + 块」拼在一起，必须现场算，
#     没法像 embedding 那样把块向量提前存好。117 块还行，上万块就是
#     上万次前向计算，几十秒起步。所以两阶段不是设计偏好，是成本逼出来的。
#
# 为什么它比向量准：
#     向量把 300 字压成一个点，细节全丢，只能比「整体语义氛围」；
#     cross-encoder 让问题和块在同一个模型里逐字交互，判的是「这段能不能答」。
#     实测：「休了 3 天还剩几天」，讲请假流程的块因为有「3 天」字面向量分虚高，
#     精排把它从第一压到 0.263，把讲年假天数的块提到 0.783。
#
# 它只提精度，不提召回：候选集里没有的块，精排永远救不回来。
USE_RERANK = True
RERANK_MODEL = "qwen3.7-text-rerank"
RERANK_POOL = 20        # 粗筛留多少候选交给精排（太少没得排，太多太慢）
RERANK_TIMEOUT = 8.0    # 超时降级回原序，绝不为了排序让用户干等

# 为什么不走 OpenAI SDK：
#     OpenAI 自己不做 rerank，没有标准可循，compatible-mode 下自然也没有这个端点
#     （实测 /compatible-mode/v1/rerank、/v1/rerank 全是 404）。
#     它只出现在 DashScope 原生接口上，格式也是阿里自己的 ——
#     {"input": {"query", "documents"}, "parameters": {...}}，
#     和 chat 那种扁平 body 不一样。各家（Cohere / Jina / 阿里）格式都不同，
#     所以真实项目里通常封装一层适配器，把三种能力收成统一的方法。

# 停用词：出现极频繁、几乎不携带区分信息的词。
#
# 严格说 BM25 不删停用词也能工作 —— 它们的 IDF 会自动被压到接近 0。
# 这里删掉只是省点计算量。原则是「宁可少删，不要误删专业词」。
#
# 第二行是实测补上的：跑精确题时发现「篇」「发表」这类通用词，
# 因为全库只出现一两次，IDF 反而高达 4.37，BM25 把高分给了
# 含「篇」的块而不是含答案的块。小语料上这种情况特别容易出现 ——
# 一个词稀有，不等于它重要。停用词表就是用来兜住这个错的。
_STOPWORDS = set("""
的 了 和 与 及 或 是 在 有 为 对 从 到 被 把 而 也 就 都 这 那 其 之 等 中
一个 一种 我们 他们 可以 需要 进行 通过 以及 但是 因为 所以 如果 就是 不是
篇 发表 提出 提到 什么 哪些 哪个 哪 多少 如何 为什么 请问 一下 一年
""".split())


def _tokenize(text):
    """把一段中文切成 BM25 能用的词。

    英文天然有空格分词，中文没有，必须交给分词器。
    jieba 的做法是「词典 + 统计模型」：先按词典找最长匹配，
    剩下词典里没有的片段，再用隐马尔可夫模型猜词边界。

    为什么不用「两字一切」凑合（很多简易实现这么干）：
        实测「通感算」会被切成「通感」「感算」，专业词直接碎掉。
        BM25 全靠词撞词，词切错了，后面算得再准也没用。
    """
    # 延迟 import：jieba 首次加载词典要 0.5 秒左右。
    # 放在函数里，只跑 build_index 的人就不用付这个成本。
    import jieba

    jieba.setLogLevel(20)   # 屏蔽首次加载词典时的 "Building prefix dict" 日志

    out = []
    for w in jieba.lcut(text.lower()):
        w = w.strip()
        if not w or w in _STOPWORDS:
            continue
        # 纯标点、纯符号丢掉；字母、数字、汉字都保留
        if not re.search(r"[\w\u4e00-\u9fff]", w):
            continue
        out.append(w)
    return out


class BM25Index:
    """BM25 倒排索引。

    倒排 = 从「词」查「哪些块含它」，而不是从「块」去扫「有哪些词」。
    查询时只遍历含这些词的块，不用把全库扫一遍。
    块数上万时，这是「毫秒」和「秒」的差别。
    """

    def __init__(self, chunks, k1=BM25_K1, b=BM25_B):
        self.k1 = k1
        self.b = b
        self.n = len(chunks)

        self.postings = defaultdict(dict)   # 词 -> {块下标: 该块出现次数}
        self.dls = []                       # 每块的词数（文档长度）
        self.df = Counter()                 # 词 -> 出现在多少个块里

        for i, c in enumerate(chunks):
            toks = _tokenize(c["text"])
            self.dls.append(len(toks))
            for t, f in Counter(toks).items():
                self.postings[t][i] = f
                self.df[t] += 1

        self.avgdl = (sum(self.dls) / self.n) if self.n else 1.0

    def idf(self, term):
        """逆文档频率：越罕见的词越值钱。

        公式：ln(1 + (N - df + 0.5) / (df + 0.5))
        直觉：只出现在 1 块里的词 ≈ 4.4 分，出现在一半块里的词 ≈ 0.35 分。
        那个 +0.5 是平滑，顺便防止 df=0 时除零。
        """
        df = self.df.get(term, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def search(self, query, k=20):
        """返回 [(块下标, BM25分), ...]，降序，只保留分数 > 0 的。"""
        # 去重但保持顺序，避免同一个词被重复计分
        terms = list(dict.fromkeys(_tokenize(query)))
        scores = np.zeros(self.n, dtype=np.float64)

        for t in terms:
            idf = self.idf(t)
            if idf <= 0:
                continue
            for i, f in self.postings.get(t, {}).items():
                # 分母里同时装了「词频饱和」和「长度归一化」两个机制：
                #   f 越大，分母被撑大 → 每个词的边际贡献递减（饱和）
                #   dls[i]/avgdl 越大（这块越长），分母越大 → 整体被压低（惩罚）
                denom = f + self.k1 * (1 - self.b + self.b * self.dls[i] / self.avgdl)
                scores[i] += idf * f * (self.k1 + 1) / denom

        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


# BM25 索引和「问题向量」都缓存在进程内存里。
#
# 为什么 BM25 不落盘：
#    117 块分词约 1 秒，落盘还要额外维护一个文件，
#    并且要处理「文档改了但词表忘了重建」的不同步问题。
#    规模到十万块再考虑持久化，现在不值得。
_BM25_CACHE = {"key": None, "index": None}
_QUERY_CACHE = {}


def _get_bm25(meta_path=META_PATH):
    """取 BM25 索引（带缓存）。

    缓存键里带上 meta 文件的修改时间：一旦重建索引，
    缓存自动失效，不会拿着旧词表算分。
    """
    key = (meta_path, os.path.getmtime(meta_path))
    if _BM25_CACHE["key"] != key:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        _BM25_CACHE["index"] = BM25Index(meta["chunks"])
        _BM25_CACHE["key"] = key
    return _BM25_CACHE["index"]


def _embed_query(question):
    """问题编码，带缓存。

    评测里同一道题会被「纯向量」和「混合」各问一次，
    有缓存就能省掉一半 embedding 调用。
    """
    if question not in _QUERY_CACHE:
        if len(_QUERY_CACHE) > 512:     # 简单上限，防止长时间运行内存一直涨
            _QUERY_CACHE.clear()
        _QUERY_CACHE[question] = embed_texts([question])[0]
    return _QUERY_CACHE[question]


# 对外别名。给 agent 的「语义判重」用：同一个问题换了说法，
# 字面不同但向量几乎重合。名字不带你下划线，调用方不必去碰内部实现。
query_vector = _embed_query


def _rerank_url():
    """原生接口地址：把 BASE_URL 里的 /compatible-mode/v1 换成原生路径。

    为什么推导而不写死：换网关时少改一处，也不会出现
    「chat 走了新网关、rerank 还指着老网关」这种分裂。
    """
    p = urlsplit(BASE_URL)
    return f"{p.scheme}://{p.netloc}/api/v1/services/rerank/text-rerank/text-rerank"


def rerank(question, chunks, top_n=None, timeout=RERANK_TIMEOUT):
    """给候选块重新打分排序。失败时**原序返回**，绝不抛异常给上层。

    question 必须是**粗筛用的那一句**（可能是改写后的），不能是别的句子 ——
    粗筛和精排看的若不是同一个问题，两段就在各答各的。

    返回的每块多一个 rerank_score（0~1，越高越能回答这个问题）。

    降级为什么打日志：
        v6 踩过的坑 —— max_tokens 把输出吃光，五道题静默降级，全程无报错，
        看结果才发现“改写从没生效”。任何降级都必须说出原因，否则排查只能靠猜。
    """
    if not chunks:
        return chunks

    body = {
        "model": RERANK_MODEL,
        "input": {"query": question, "documents": [c["text"] for c in chunks]},
        "parameters": {"top_n": top_n or len(chunks), "return_documents": False},
    }
    try:
        r = httpx.post(
            _rerank_url(),
            json=body,
            headers={"Authorization": f"Bearer {get_api_key()}"},
            timeout=timeout,
        )
        r.raise_for_status()
        items = r.json()["output"]["results"]
    except Exception as exc:                      # noqa: BLE001
        print(f"       [精排失败·降级为原序] {type(exc).__name__}: {str(exc)[:120]}")
        return chunks

    out = []
    for it in items:
        c = dict(chunks[it["index"]])
        c["rerank_score"] = float(it["relevance_score"])
        out.append(c)
    return out


def hybrid_search(question, k=3, pool=RRF_POOL, w_vec=1.0, w_bm=1.0,
                  vec_path=VEC_PATH, meta_path=META_PATH, use_rerank=None,
                  doc_types=None):
    """混合检索：向量 + BM25，用 RRF 融合，返回前 k 块。

    三步：
        1. 向量路取前 pool 个
        2. BM25 路取前 pool 个
        3. 两路按名次做 RRF，取融合后的前 k

    为什么两路各取 20 而不是各取 3：
        RRF 的价值在「一块在某一路靠前、另一路也不差」。
        池子只有 3 个的话，融合几乎没有操作空间。
        20 是经验值，足够容纳「一路第 15、另一路第 2」这种互补情况。

    w_vec / w_bm 是两路的权重（加权 RRF）：
        等权（1:1）的隐含假设是「两路质量相当」。
        实测你的语料上向量路明显更强（recall@3 87%），等权会让 BM25
        那些低分候选各拿一份 1/(60+名次)，把只有向量支持的正确答案稀释掉。
        所以留了这个口子，权重用评测集选，不要拍脑袋。

    返回的每块带四个额外字段：
        score       这一块自己的向量原始分（0~1）
        gate_score  全库向量路的最高分，**阈值判定只认它**（见下方说明）
        rrf         融合分，只用于排序
        vec_rank / bm25_rank   两路各自名次，None 表示该路没进池子。
                    调参时靠这两个数判断「这块是谁捞上来的」。

    为什么阈值不能再用 hits[0]["score"]：
        融合会改变名次。假设 gold 块向量排第 2（0.41），融合后升到第 1，
        但它自己的向量分只有 0.349 —— 于是「检索变准了，反而被拒答了」。
        实测就撞到过一次（E19，rank 从 2 升到 1，分数 0.3494 < 0.35 被拒）。
        阈值问的是「全库里最像的那一块有多像」，这是向量路的 max，
        与融合怎么排序无关。所以单独给一个 gate_score。

    use_rerank（v6.3）：
        None 跟随全局开关 USE_RERANK；False 用于评测做 A/B 对照。
        开了之后先在融合结果里取 RERANK_POOL 个候选，交给 rerank 重排，再切前 k。
        **阈值判定完全不受影响** —— 每块的 gate_score 仍是全库向量最高分，
        精排只改顺序，不改「库里最像的有多像」。所以那 10 道无关题
        该拒答还是拒答，不会被 rerank 的 0~1 分数量纲冲掉。

    doc_types（v7.6）：
        只在这些类型里搜。两路都要过滤 —— 只过滤向量路的话，BM25 会把
        参考文献块当候选捞回来，等于没限范围。
        gate_score 也只算合规块里的最高分。
    """
    mat, meta = load_index(vec_path, meta_path)
    q = _embed_query(question)

    mask = _allow_mask(meta["chunks"], doc_types)

    # ---- 第一路：向量 ----
    vec_scores = mat @ q
    if mask is not None:
        if not mask.any():
            return []
        vec_scores = np.where(mask, vec_scores, -1.0)
    vec_top = [int(i) for i in np.argsort(-vec_scores)[:pool]]
    vec_rank = {idx: r for r, idx in enumerate(vec_top, start=1)}

    # ---- 第二路：BM25 ----
    bm25 = _get_bm25(meta_path)
    bm_hits = bm25.search(question, k=pool)
    if mask is not None:
        # BM25 不知道 doc_type，只能事后筛。筛完可能不满 pool 个 —— 无所谓，
        # RRF 只要求「两路名次」，不求对齐。
        bm_hits = [(i, s) for i, s in bm_hits if mask[i]]
    bm_rank = {idx: r for r, (idx, _) in enumerate(bm_hits, start=1)}

    # ---- 融合：RRF ----
    # 分 = Σ w/(60 + 名次)。60 是平滑常数，让第 1 名和第 2 名的差距
    # 保持温和（1/61 vs 1/62），不至于一个头名就压倒其他所有证据。
    fused = defaultdict(float)
    for idx, rank in vec_rank.items():
        fused[idx] += w_vec / (RRF_K + rank)
    for idx, rank in bm_rank.items():
        fused[idx] += w_bm / (RRF_K + rank)

    results = []
    vec_max = float(vec_scores.max()) if len(vec_scores) else 0.0

    # 开了精排就多留一些候选 —— 只留 3 个的话，「重排」根本没有操作空间，
    # 精排的价值全在于「把排第 12 但真能回答的那块提上来」。
    use_rr = USE_RERANK if use_rerank is None else use_rerank
    take = max(k, RERANK_POOL) if use_rr else k

    for idx, rrf in sorted(fused.items(), key=lambda kv: -kv[1])[:take]:
        chunk = dict(meta["chunks"][idx])
        chunk["score"] = float(vec_scores[idx])   # 这一块自己的向量分
        chunk["gate_score"] = vec_max             # 阈值判定用这个
        chunk["rrf"] = round(rrf, 6)
        chunk["vec_rank"] = vec_rank.get(idx)
        chunk["bm25_rank"] = bm_rank.get(idx)
        results.append(chunk)

    # 精排：原序返回是降级路径，所以这里不需要 try
    if use_rr and len(results) > 1:
        results = rerank(question, results, top_n=len(results))[:k]

    return results


def gate_score(hits):
    """阈值判定该用哪个分数 —— 唯一入口，main.py 和 eval.py 都从这里取。

    纯向量检索时，hits[0]["score"] 本来就是全库最高分，直接用；
    混合检索时 hits[0] 是融合后的头名，它自己的向量分可能低于别的块，
    所以 hybrid_search 会额外塞一个 gate_score（全库向量最高分）。

    统一成一个函数，是为了避免「线上用一套、评测评另一套」——
    那种错不会报错，只会让评测数字和实际行为慢慢对不上。
    """
    if not hits:
        return 0.0
    return float(hits[0].get("gate_score", hits[0]["score"]))
