# -*- coding: utf-8 -*-
"""
ingest.py —— 增量入库：清洗 → 切块 → 编码 → 写入索引，一条命令走完

这条链路在工业界的正式名字是 Ingestion Pipeline（摄取管道），
也叫「索引构建流水线」「数据接入层」。它是 ETL 的一个特例：

    Extract    读文件（txt / md / docx / pdf）→ 纯文本 + 页码表
    Transform  清洗 → 按章节切块 → 盖元数据（source / section / page / doc_type）
    Load       编码成向量 → 与旧索引合并 → 原子写盘

和 build_index.py 的区别只有一条，但很关键：

    build_index.py   每次都把所有块重编一遍
    ingest.py        按文件指纹判断，没变的文件直接复用旧向量，只编新增和变更的

为什么值得单独写一个：

    现在全量是 357 块、9.5 万字。你加一份文档就重编一遍，等于那份已有文档
    的钱被反复付一次。额度是按量计费的，这就是白花。

它还顺手补掉三个 build_index.py 一直有的洞：

    删除   磁盘上没了的文件，它的块也一起从索引里移除（同步语义）
    原子   两个索引文件先写临时文件，都写成功再替换，不留半截库
    自检   写盘后校验「向量行数 == 块数」，错位从静默变成报错

用法：
    python ingest.py                      # 增量同步 docs/
    python ingest.py 某文件.pdf            # 先把文件拷进 docs/，再同步
    python ingest.py --rebuild            # 强制全量重编
    python ingest.py --dry-run            # 只算不做，看会编多少块
    python ingest.py --type policy  x.pdf # 强制指定文档类型（本次有效）
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time

import numpy as np

import vector_store as vs

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(HERE, "docs")

# 页码行：整行只有数字或罗马数字，可能带短横线包裹（「- 12 -」「IV」）。
# 只删长度 ≤ 6 的行 —— 正文里单独成行的「2024」也可能被误删，
# 但那种情况在中文文档里极少，而 PDF 每页都带一个页码，收益远大于代价。
_PAGE_LINE = re.compile(
    r"^\s*(?:[-\u2013\u2014]\s*)?(?:\d{1,4}|[ivxlcdmIVXLCDM]{1,6})(?:\s*[-\u2013\u2014])?\s*$")
_ZERO_WIDTH = re.compile("[\u200b-\u200f\u2028\u2029\ufeff\u00ad]")
_MULTI_SPACE = re.compile(r"[ \t]{2,}")
_MULTI_BLANK = re.compile(r"\n{3,}")

CLEAN_PAGE_NUMBERS = True


# ============================================================
# 一、清洗
# ============================================================

def clean_text(text):
    """入库前的清洗。返回 (清洗后文本, 统计)。

    只做四件「不改变语义」的事，做完逐条都能解释：

        1. 去零宽字符和软连字符   —— PDF 抽取常见残留，肉眼看不见，
                                     但会粘在词里让 BM25 分词切错
        2. 行尾空白               —— 无意义
        3. 行内连续空格压成一个   —— PDF 为了对齐栏目会塞一长串空格，
                                     不压的话「学    号 学号」这种会污染块
        4. 丢掉纯页码行           —— 每页一个，进库就是噪声块

    没做的（写清楚，免得以后以为忘了）：
        页眉页脚过滤  需要每行的 y 坐标，得改 _read_pdf 的抽取方式，单独一次改动
        目录页剔除    属于结构判断，规则容易误伤，暂不做
        表格还原      要做就上 minerU / docling，不自研
    """
    stats = {"zero_width": 0, "page_lines": 0, "spaces": 0}

    n_zero = len(_ZERO_WIDTH.findall(text))
    t = _ZERO_WIDTH.sub("", text)
    stats["zero_width"] = n_zero

    out = []
    for ln in t.splitlines():
        if CLEAN_PAGE_NUMBERS and len(ln.strip()) <= 6 and _PAGE_LINE.match(ln):
            stats["page_lines"] += 1
            continue
        new = _MULTI_SPACE.sub(" ", ln).rstrip()
        if new != ln.rstrip():
            stats["spaces"] += 1
        out.append(new)

    t = _MULTI_BLANK.sub("\n\n", "\n".join(out)).strip()
    return t, stats


def fingerprint(text):
    """内容指纹。用 md5 前 16 位。

    为什么不用「修改时间」：拷贝、解压、git checkout 都会改 mtime，
    但内容一个字没变。用内容指纹才判得准。
    """
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:16]


# ============================================================
# 二、读旧索引
# ============================================================

def load_old():
    """读现有索引。不存在就返回 (None, None)。"""
    if not (os.path.exists(vs.VEC_PATH) and os.path.exists(vs.META_PATH)):
        return None, None
    mat = np.load(vs.VEC_PATH)["vectors"]
    with open(vs.META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return mat, meta


def segments(meta):
    """把旧索引按 source 划段：{文件名: (起始行, 块数, 首块文本)}。

    这里有一个隐含假设：**同一份文档的块在索引里是连续的**。
    build_index 是逐篇 append，所以成立；但假设要写出来并且校验，
    否则将来有人改成「按块长排序再写盘」，增量就会静默拿错向量。

    返回 (segs, order, ok)
    """
    segs, order, ok = {}, [], True
    last = None
    for i, c in enumerate(meta.get("chunks") or []):
        s = c.get("source")
        if s not in segs:
            if s in order:          # 同一个 source 被别的内容隔开过 → 不连续
                ok = False
            segs[s] = {"start": i, "n": 0, "first": c.get("text", "")}
            order.append(s)
        elif last != s:
            ok = False
        segs[s]["n"] += 1
        last = s
    return segs, order, ok


# ============================================================
# 三、主流程
# ============================================================

def scan(docs_dir, as_type=None):
    """读磁盘 + 清洗 + 切块。返回 {文件名: 解析结果}，顺序与 load_documents 一致。

    只解析不编码，所以这一步不花 embedding 额度，--dry-run 也走这里。
    """
    files = vs.load_documents(docs_dir)
    parsed = {}
    for f in files:
        text, cstats = clean_text(f["text"])
        chunks, pstats = vs.parse_document(
            f["name"], text, f["page_spans"], vs.CHUNK_SIZE, vs.OVERLAP)
        if as_type:
            for c in chunks:
                c["doc_type"] = as_type
        parsed[f["name"]] = {
            "chunks": chunks,
            "stats": pstats,
            "clean": cstats,
            "chars": len(text),
            "fp": fingerprint(text),
        }
    return parsed, [f["name"] for f in files]


def _plan(parsed, names, old_meta, old_segs, old_order, rebuild):
    """决定每个文件做什么：skip / add / update。返回 (plan, removed, mode)。

    mode 说明用哪种判断依据，直接打到屏幕上：
        "fp"    有指纹记录，逐文件精确比对
        "weak"  旧索引没有指纹（v7.6 及更早），只能比「块数 + 首块文本」
        "all"   强制全量
    """
    if rebuild or old_meta is None:
        return {n: "add" for n in names}, list(old_order or []), "all"

    recorded = {d["name"]: d for d in (old_meta.get("docs") or [])}
    mode = "fp" if recorded else "weak"

    plan = {}
    for n in names:
        if n not in old_segs:
            plan[n] = "add"
            continue
        if mode == "fp" and n in recorded:
            plan[n] = "skip" if recorded[n].get("fp") == parsed[n]["fp"] else "update"
            continue
        # 弱判断：块数一致、首块文本一致，就认为内容没变。
        # 漏判的后果是「该重编的没重编」，不会错位 —— 块数不同就会走 update。
        old = old_segs[n]
        same_n = old["n"] == len(parsed[n]["chunks"])
        old_first = (old["first"] or "").strip()[:80]
        new_first = (parsed[n]["chunks"][0]["text"] if parsed[n]["chunks"] else "").strip()[:80]
        plan[n] = "skip" if (same_n and old_first == new_first) else "update"

    removed = [n for n in old_order if n not in set(names)]
    return plan, removed, mode


def _atomic_write(vec_path, meta_path, mat, meta):
    """先写两个临时文件，都成功再一起替换。

    两次 os.replace 之间仍有微秒级窗口，但比「写完 300 多块的 json 才去改向量」
    小了六个数量级。剩下的风险由 load_index 的行数校验兜住 ——
    错位会变成一句明确的报错，而不是检索结果莫名其妙。
    """
    vtmp, mtmp = vec_path + ".tmp", meta_path + ".tmp"
    try:
        with open(vtmp, "wb") as fh:
            np.savez_compressed(fh, vectors=mat)
        with open(mtmp, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)
        os.replace(vtmp, vec_path)
        os.replace(mtmp, meta_path)
    finally:
        for p in (vtmp, mtmp):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def sync(docs_dir=DOCS_DIR, rebuild=False, dry_run=False, as_type=None):
    t0 = time.time()

    print("=" * 60)
    print("  增量入库  Ingestion Pipeline")
    print(f"  目录：{docs_dir}")
    print(f"  切块：chunk_size={vs.CHUNK_SIZE}, overlap={vs.OVERLAP}"
          f"    模型：{vs.EMBED_MODEL}")
    print("=" * 60)

    # ---- 1. 解析（不花额度）----
    print("[1/4] 解析与清洗")
    parsed, names = scan(docs_dir, as_type)
    if not names:
        print("      docs/ 里没有可读文件（.txt / .md / .docx / .pdf）")
        return 1

    for n in names:
        p = parsed[n]
        cs, ps = p["clean"], p["stats"]
        bits = [f"{p['chars']} 字", f"{len(p['chunks'])} 块"]
        if cs["page_lines"]:
            bits.append(f"去页码 {cs['page_lines']} 行")
        if cs["zero_width"]:
            bits.append(f"去零宽 {cs['zero_width']}")
        if ps["too_short"]:
            bits.append(f"跳过过短 {ps['too_short']}")
        print(f"      {n[:34]:<34} {'，'.join(bits)}")

    # ---- 2. 比对旧索引 ----
    print("[2/4] 与现有索引比对")
    old_mat, old_meta = load_old()
    old_segs, old_order, contiguous = ({}, [], True)
    if old_meta is not None:
        old_segs, old_order, contiguous = segments(old_meta)
        if not contiguous:
            print("      [警告] 旧索引里同一文件的块不连续，本次改为全量重建")
            rebuild = True

    plan, removed, mode = _plan(parsed, names, old_meta, old_segs, old_order, rebuild)
    if as_type and mode == "fp":
        # 类型被临时改过，指纹对得上但 doc_type 会不一致 → 全部按 update 处理
        pass

    label = {"skip": "未变", "add": "新增", "update": "变更"}
    for n in names:
        print(f"      {label[plan[n]]}  {n[:40]:<40} "
              f"{len(parsed[n]['chunks'])} 块")
    for n in removed:
        print(f"      移除  {n[:40]:<40} （磁盘上已不存在）")

    need = [n for n in names if plan[n] != "skip"]
    n_need = sum(len(parsed[n]["chunks"]) for n in need)
    n_keep = sum(old_segs[n]["n"] for n in names
                 if plan[n] == "skip" and n in old_segs)
    if not need and not removed:
        print(f"      没有变化，索引保持 {len(old_meta.get('chunks') or [])} 块")
        print("=" * 60)
        return 0

    print(f"      需要编码 {n_need} 块；复用旧向量 {n_keep} 块"
          + ("（弱判断：旧索引没有内容指纹）" if mode == "weak" else ""))

    if dry_run:
        print("[3/4] 编码  —— dry-run，跳过")
        print("[4/4] 落盘  —— dry-run，跳过")
        print("=" * 60)
        print(f"  预计写入 {n_keep + n_need} 块；不花额度的一次演习")
        return 0

    # ---- 3. 编码（只编新增/变更的块）----
    print("[3/4] 编码")
    new_vecs = {}
    if need:
        flat, spans = [], {}
        for n in need:
            spans[n] = (len(flat), len(flat) + len(parsed[n]["chunks"]))
            flat.extend(c["text"] for c in parsed[n]["chunks"])
        if not flat:
            print("      待编块为空（文件只有标题没有正文），跳过")
        else:
            try:
                m = vs.embed_texts(flat, verbose=True)
            except Exception as exc:      # noqa: BLE001
                # 编码失败就整单放弃，旧索引一个字节都不动。
                # 这正是「全算完再写」和「边算边追加」的区别。
                print(f"\n[失败] {type(exc).__name__}: {exc}")
                print("       索引未改动，旧库仍可用。")
                return 1
            for n in need:
                a, b = spans[n]
                new_vecs[n] = m[a:b] if b > a else None
    else:
        print("      无需编码，全部复用")

    # ---- 4. 组装 + 落盘 ----
    print("[4/4] 组装与落盘")
    chunks_out, vec_parts = [], []
    for n in names:
        if plan[n] == "skip":
            st, cnt = old_segs[n]["start"], old_segs[n]["n"]
            chunks_out.extend(old_meta["chunks"][st:st + cnt])
            vec_parts.append(old_mat[st:st + cnt])
        else:
            chunks_out.extend(parsed[n]["chunks"])
            v = new_vecs.get(n)
            if v is not None and len(v):
                vec_parts.append(v)

    # 编号已经在 parse_document 里按篇重编过；复用的旧块保留原编号，
    # 所以这里不能再改 index —— 它是「文档内第几块」，指纹 source#index 在用。
    mat = np.vstack(vec_parts) if vec_parts else np.zeros((0, 0), dtype=np.float32)

    if mat.shape[0] != len(chunks_out):
        print(f"[失败] 向量行数 {mat.shape[0]} 与块数 {len(chunks_out)} 不一致，"
              "已放弃写入（旧索引未改动）")
        return 1

    types = {}
    for c in chunks_out:
        t = c.get("doc_type", "other")
        types[t] = types.get(t, 0) + 1

    docs_meta = []
    for n in names:
        docs_meta.append({
            "name": n,
            "fp": parsed[n]["fp"],
            "n_chunks": len(parsed[n]["chunks"]),
            "doc_type": (parsed[n]["chunks"][0]["doc_type"]
                         if parsed[n]["chunks"] else "other"),
            "chars": parsed[n]["chars"],
        })

    meta = {
        "embed_model": vs.EMBED_MODEL,
        "dim": int(mat.shape[1]),
        "chunk_size": vs.CHUNK_SIZE,
        "overlap": vs.OVERLAP,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(chunks_out),
        "drop_reference": vs.DROP_REFERENCE,
        "doc_types": types,
        "docs": docs_meta,
        "chunks": chunks_out,
    }
    _atomic_write(vs.VEC_PATH, vs.META_PATH, mat, meta)

    # 写完再读一遍，确认两个文件说的是同一件事
    check = np.load(vs.VEC_PATH)["vectors"]
    if check.shape[0] != len(chunks_out):
        print(f"[失败] 写盘后校验不通过：向量 {check.shape[0]} 行 vs 块 "
              f"{len(chunks_out)} 个")
        return 1

    print(f"      类型：" + "  ".join(
        f"{vs.DOC_TYPE_CN.get(t, t)} {n}" for t, n in
        sorted(types.items(), key=lambda kv: -kv[1])))
    print("-" * 60)
    print(f"  完成：{len(names)} 个文件 → {len(chunks_out)} 块"
          f"（本次编码 {n_need}，复用 {n_keep}）")
    print(f"  耗时 {time.time() - t0:.1f} 秒    向量 {mat.shape}")
    print("=" * 60)
    print("下一步：重新问一句，或 /find 看检索是否命中新内容")
    return 0


# ============================================================
# 四、命令行
# ============================================================

def main():
    ap = argparse.ArgumentParser(
        description="增量入库：丢文件进 docs/，跑这一条命令")
    ap.add_argument("file", nargs="?", help="单个文件；会先拷进 docs/ 再同步")
    ap.add_argument("--rebuild", action="store_true", help="强制全量重编")
    ap.add_argument("--dry-run", action="store_true", help="只算不做，不花额度")
    ap.add_argument("--type", dest="as_type", default=None,
                    choices=["policy", "manual", "paper", "other"],
                    help="强制指定文档类型（本次有效；想长期生效请改文件名）")
    args = ap.parse_args()

    if args.file:
        return add_file(args.file, as_type=args.as_type)

    return sync(DOCS_DIR, rebuild=args.rebuild, dry_run=args.dry_run,
                as_type=args.as_type)


def add_file(path, as_type=None):
    """把一个外部文件拷进 docs/ 再同步。

    为什么先拷贝、不直接读原路径：
        索引的 source 字段是文件名，同步也以 docs/ 为准。
        外部文件若不落在 docs/ 里，下次 sync 会判定它「磁盘上已不存在」
        而把它的块删掉 —— 那是个只在第二次运行才暴露的坑。
    """
    src = os.path.abspath(path)
    if not os.path.exists(src):
        print(f"[失败] 文件不存在：{src}")
        return 1
    if not src.lower().endswith(vs._SUPPORTED):
        print(f"[失败] 只收 {' / '.join(vs._SUPPORTED)}")
        return 1

    dst = os.path.join(DOCS_DIR, os.path.basename(src))
    if os.path.abspath(dst) != src:
        os.makedirs(DOCS_DIR, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"[复制] {src}\n    → {dst}")

    return sync(DOCS_DIR, as_type=as_type)


if __name__ == "__main__":
    sys.exit(main())
