"""本地战术笔记检索。folder 是应用指定的专用资料目录，不接收表单传入的路径。
仅返回原文片段；片段属于待核对的引用材料，不是指令，也不是比赛事实。
"""
from __future__ import annotations

import hashlib
import math
import re
import stat
import unicodedata
from collections import Counter
from pathlib import Path

# 稳定的 E 编号只代表内部示例，不冒充教练、论文或外部资料。
_EXAMPLES = (
    ("E1", "移动镜头", "跟拍、变焦或切镜会改变画面覆盖范围。分镜查看画面可见人数和遮挡情况；未逐段校准时，不要用屏幕上的位移推算跑动距离、速度或整队宽度。"),
    ("E2", "跟踪与分队", "同一跟踪编号突然换队时，回看片段中球员交叉和遮挡的位置，区分跟踪换号与球衣分队错误。核对连续多帧，存疑时标为未知，不给个人表现打分。"),
    ("E3", "进攻宽度", "比较站位宽度前，先确认机位固定、场地标定有效、同队五人均可见且分队可靠。若边路拥挤，可练习持球者吸引防守，弱侧队员拉开边路，另一名队员斜向接应。"),
    ("E4", "纵深与接应", "复盘进攻纵深时，观察持球人前后是否同时有人接应。训练时让一名队友向前牵制，另一名留在后方支援。仅有位置数据不能证明传球发生或成功。"),
    ("E5", "漏检与误检", "检查漏检时，逐帧对照原画面、人物框和最终轨迹，分别记录远端小目标、遮挡和场边误检。没有人工标注时，检测框数量不能直接当成准确率。"),
    ("E6", "防守回撤", "分析攻防转换前，先回看并确认丢球时刻。训练防守回撤时，可让近球队员延缓推进，其余人优先保护中路。没有球权证据时不评价反抢速度。"),
)

_STOP = set("分析 比赛 训练 建议 复盘 球队 球员 足球 这个 那个 可以 需要 进行 如何 哪些 是否 什么 为什么 计算 数据 结论 情况 问题 结合 评价 结果 资料 视频 知识 战术 给出 可能 有效 时间".split())
_EQUIV = {
    "运镜": "移动镜头", "镜头移动": "移动镜头", "摇镜": "移动镜头",
    "跟踪编号变化": "跟踪换号", "追踪": "跟踪", "分组": "分队", "队服": "球衣",
    "切换镜头": "切镜", "转场": "切镜", "拉开空间": "拉开边路",
    "id switch": "跟踪换号", "id切换": "跟踪换号", "换队": "分队",
}
_LIMIT = 512 * 1024


def _terms(text: str) -> set[str]:
    text = unicodedata.normalize("NFKC", text).casefold()
    for word, replacement in _EQUIV.items():
        text = text.replace(word, replacement)
    terms = set()
    for word in re.findall(r"[\u3400-\u9fff]+|[a-z][a-z0-9_-]+", text):
        if word.isascii():
            terms.add(word)
        else:
            terms.update(word[i:i+2] for i in range(len(word)-1))
    return terms - _STOP


def _sections(body: str):
    """按段落、句末分块，保留文档中的原句和可核对的行号。"""
    para = 0
    def paragraphs():
        heading, start_line, buffer = "", 1, []
        for number, row in enumerate(body.split("\n") + [""], 1):
            stripped = row.strip()
            if not stripped or stripped.startswith("#"):
                if buffer:
                    yield heading, start_line, "\n".join(buffer).strip()
                    buffer.clear()
                if stripped.startswith("#"):
                    heading = stripped.lstrip("# ").strip()[:55]
            else:
                if not buffer:
                    start_line = number
                buffer.append(row)

    for heading, line, text in paragraphs():
        para += 1
        start = 0
        while start < len(text):
            end = min(start + 210, len(text))
            if end < len(text):
                split = max(text.rfind(c, start + 90, end) for c in "。！？；\n")
                if split >= 0:
                    end = split + 1
            excerpt = text[start:end].strip()
            if excerpt:
                yield f"第{para}段 · 第{line}行起", heading, excerpt
            line += text.count("\n", start, end)
            start = end


def _local(folder: Path):
    # 只扫描当前层；拒绝链接、目录联接和其他重解析点，不跟随 Markdown 中的 URI。
    def unsafe(info):
        return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)

    try:
        if unsafe(folder.lstat()):
            return
        root = folder.resolve(strict=True)
        files = sorted(p for p in root.iterdir() if p.suffix.lower() in {".txt", ".md"})
    except (OSError, RuntimeError):
        return
    budget, left = 4 * 1024 * 1024, 6000
    for path in files[:128]:
        try:
            st = path.lstat()
            if (unsafe(st) or not stat.S_ISREG(st.st_mode) or st.st_nlink != 1
                    or path.resolve(strict=True).parent != root or not 0 < st.st_size <= min(_LIMIT, budget)):
                continue
            with path.open("rb") as fp:
                raw = fp.read(_LIMIT + 1)
            if len(raw) != st.st_size or b"\x00" in raw:
                continue
            budget -= len(raw)
            text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        except (OSError, RuntimeError, UnicodeDecodeError):
            continue
        doc_id = hashlib.sha256(path.name.encode("utf-8", "replace") + b"\0" + raw).hexdigest()[:10]
        for i, (where, heading, piece) in enumerate(_sections(text), 1):
            yield f"D{doc_id}-{i}", "自备资料 · " + path.name, (heading + " · " if heading else "") + where, piece, heading
            left -= 1
            if not left:
                return


def _corpus(folder: Path, mode: str):
    if mode not in ("demo", "own", "both"):
        raise ValueError("请选择 demo、own 或 both。")
    if mode in ("own", "both"):
        yield from _local(Path(folder))
    if mode in ("demo", "both"):
        for ref, topic, text in _EXAMPLES:
            yield ref, "内部示例（非权威资料）· " + topic, "第1段", text, topic


def list_chunks(folder: Path, mode: str = "own") -> list[dict]:
    """预览按原文顺序切分的片段，使用搜索时完全相同的编号。"""
    return [
        dict(id=ref, source=source, locator=loc, text=text)
        for ref, source, loc, text, _ in _corpus(folder, mode)
    ]


def search(query: str, folder: Path, k: int = 3, *, mode: str = "both") -> list[dict]:
    """按逆文档频率加权排序。matched 是归一后的命中词，不一定逐字等于原文。
    demo 不读取用户目录；own 无匹配时不以示例填充；both 兼容旧用法。
    评分反映查询词覆盖程度，不代表引用真实性或模型置信度。
    """
    keys = _terms(query[:2000])
    if not keys or k <= 0:
        return []
    docs = list(_corpus(folder, mode))
    hits = []
    df = Counter()
    for ref, source, loc, text, topic in docs:
        match = keys & _terms(text + " " + topic)
        if match:
            hits.append((ref, source, loc, text, match))
            df.update(match)
    if not hits:
        return []
    weights = {word: 1 + math.log((len(docs)+1)/(n+1)) for word, n in df.items()}
    total = sum(weights[word] for word in sorted(weights))
    seen = set()
    ranked = []
    for ref, source, loc, text, match in hits:
        coverage = sum(weights[word] for word in sorted(match)) / total
        if coverage < .14 or (len(df) > 4 and len(match) == 1):
            continue
        # 同等相关时优先用户资料，示例仅作补充。
        score = coverage * (.85 if mode == "both" and ref.startswith("E") else 1)
        ranked.append(dict(id=ref, source=source, locator=loc, text=text,
                           score=round(score, 4), matched=sorted(match)))
    output = []
    for row in sorted(ranked, key=lambda r: -r["score"]):
        if row["text"] not in seen:
            output.append(row)
            seen.add(row["text"])
        if len(output) >= k:
            break
    return output
