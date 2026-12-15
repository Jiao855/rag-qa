# -*- coding: utf-8 -*-
"""
build_index.py —— 离线入库脚本（文档变了才需要重跑）

用法：
    python build_index.py                  # 读 docs/ 目录，默认切块参数
    python build_index.py 我的文档目录       # 换一个目录
    python build_index.py docs 200 40       # 指定 chunk_size=200, overlap=40

它会做三件事：
    1. 读 docs/ 下所有 .txt / .md / .docx / .pdf
    2. 解析结构（章节、页码、文档类型）后切块，每块调 embedding 接口变成 1024 维向量
    3. 写成 index.npz（向量）和 index.json（文本+元数据）

「解析结构」这一步是 v7.6 加的，只影响块怎么切、带了什么字段，
不影响「怎么编码」—— 向量模型和维度都没变。

PDF 用 PyMuPDF 读，没装会给出明确报错：
    pip install pymupdf

这个脚本消耗的是 embedding 额度，不是对话额度。
embedding 比对话便宜一到两个数量级，整库重建也就几厘钱。
"""

import os
import sys

import vector_store as vs

# 文档目录默认是本文件旁边的 docs/
DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")


def main():
    docs_dir = DOCS_DIR
    chunk_size = vs.CHUNK_SIZE
    overlap = vs.OVERLAP

    # 极简参数解析：位置参数，顺序固定，够用就好
    if len(sys.argv) > 1:
        docs_dir = sys.argv[1]
    if len(sys.argv) > 2:
        chunk_size = int(sys.argv[2])
    if len(sys.argv) > 3:
        overlap = int(sys.argv[3])

    print("=" * 56)
    print("  建立向量索引")
    print(f"  文档目录：{docs_dir}")
    print(f"  切块参数：chunk_size={chunk_size}, overlap={overlap}")
    print(f"  向量模型：{vs.EMBED_MODEL}")
    print("=" * 56)

    try:
        stat = vs.build_index(
            docs_dir,
            chunk_size=chunk_size,
            overlap=overlap,
        )
    except Exception as exc:
        # 把真正的原因打出来，不要只留一个堆栈
        print(f"\n[失败] {type(exc).__name__}: {exc}")
        return 1

    print("-" * 56)
    print(f"  完成：{stat['docs']} 个文件 → {stat['chunks']} 块")
    print(f"  维度：{stat['dim']}    耗时：{stat['seconds']} 秒")
    print(f"  向量：{vs.VEC_PATH}")
    print(f"  元数据：{vs.META_PATH}")
    print("=" * 56)
    print("下一步：python main.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
