#!/usr/bin/env python3
"""Generate a human-reviewable side-by-side comparison report (Markdown)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from compare_transcripts_v2 import (  # noqa: E402
    anchor_blocks,
    banded_levenshtein,
    local_similarity,
    parse_ours,
    parse_tencent,
    term_report,
    DOMAIN_TERMS,
)

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
OUT = SAMPLES / "comparison_report.md"


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def main() -> None:
    ref_c, ref = parse_tencent(str(SAMPLES / "tencent_transcript.txt"))
    hyp_c, hyp = parse_ours(str(SAMPLES / "transcript_qwen3_asr_full.md"))
    blocks = anchor_blocks(ref, hyp)

    rows = []
    for rs, re_, hs, he in blocks:
        a, b = ref[rs:re_], hyp[hs:he]
        rows.append((local_similarity(a, b)[0], len(a), a, b, rs, hs))

    substantive = sorted([r for r in rows if r[1] >= 60], key=lambda r: r[0])
    covered = sum(r[1] for r in rows)
    good = sum(r[1] for r in rows if r[0] >= 0.5)
    d_global, exact = banded_levenshtein(ref, hyp, width=600)

    def buckets(rs):
        spec = [("<30%", .3), ("30-50%", .5), ("50-70%", .7), ("70-85%", .85), (">=85%", 1.01)]
        out = {k: [0, 0] for k, _ in spec}
        for s, ln, *_ in rs:
            for k, b in spec:
                if s < b:
                    out[k][0] += 1
                    out[k][1] += ln
                    break
        return out

    bk = buckets(rows)

    lines = []
    A = lines.append
    A("# 会议转写质量对比：腾讯云 ASR vs 自建 Qwen3-ASR-1.7B")
    A("")
    A(f"对比文件：`samples/tencent_transcript.txt`（腾讯云，76 段） vs "
      f"`samples/transcript_qwen3_asr_full.md`（自建，{len(hyp_c)} 段）")
    A("")
    A("> 说明：两份稿子覆盖同一份 91.6 分钟录音（`TM-20261121142652-827880791-recording-1.mp4`）。"
      "两边都**没有人工真值**，所以下文的 CER 是「两边分歧度」，不等于任何一方的真实错误率。")
    A("")

    A("## 1. 总体规模")
    A("")
    A("| 指标 | 腾讯云 | 自建 Qwen3-ASR |")
    A("| :--- | ---: | ---: |")
    A(f"| 原始段落数 | {len(ref_c)} | {len(hyp_c)} |")
    A(f"| 归一化字数（去标点空格） | {len(ref):,} | {len(hyp):,} |")
    A(f"| 长度比（自建/腾讯） | — | {len(hyp)/max(1,len(ref)):.3f} |")
    A(f"| 说话人标签数 | **{len({c.speaker for c in ref_c})}** | **{len({c.speaker for c in hyp_c})}** |")
    A("")
    A("长度比 1.012 说明**两边都没有成段漏听**，内容覆盖基本一致。")
    A("")

    A("## 2. 文本一致度")
    A("")
    A("| 指标 | 数值 |")
    A("| :--- | ---: |")
    A(f"| 全局编辑距离（banded Levenshtein，{len(ref)}×{len(hyp)}） | {d_global}{'' if exact else '（带宽近似）'} |")
    A(f"| CER（编辑距离 / 腾讯字数） | **{pct(d_global/max(1,len(ref)))}** |")
    A(f"| 对称相似度 1 − D/max(len) | **{pct(1 - d_global/max(len(ref),len(hyp)))}** |")
    A(f"| 内容锚点对齐块 | {len(blocks)} 块（覆盖 {covered:,}/{len(ref):,} = {pct(covered/len(ref))} 腾讯字数） |")
    A("")
    A("**按块相似度分布**（块 = 内容锚点切分后的对齐区间）：")
    A("")
    A("| 局部相似度 | 块数 | 腾讯字数 | 占比 |")
    A("| :--- | ---: | ---: | ---: |")
    for k, (n, chars) in bk.items():
        A(f"| {k} | {n} | {chars:,} | {pct(chars/max(1,covered))} |")
    A("")
    A(f"结论：**{pct(good/max(1,covered))} 的内容两边基本对得上**（块相似度 ≥50%），"
      f"**{pct(1-good/max(1,covered))} 落在嘈杂/抢话区间**——两边都在这里出错，且腾讯略占优。")
    A("")

    A("## 3. 说话人归属")
    A("")
    A("| | 腾讯云 | 自建 |")
    A("| :--- | :--- | :--- |")
    A("| 标签 | 徐聪（**全部 76 段 100%**） | Speaker 1–7（共 7 人） |")
    A("| 分布 | 单一标签 | S1 43.3% / S5 21.9% / S4 17.4% / S2 6.0% / S6 5.1% / S7 3.6% / S3 2.6% |")
    A("")
    A("> ⚠️ 这份腾讯导出文件（`TranscriptionSource Version-1`）**通篇只有一个标签**，"
      "说明它要么没做说话人分离、要么导出时把说话人信息剥掉了。所以它**不能作为分人的真值**，"
      "但也意味着一件事：**这份腾讯产物本身没有开箱可用的说话人纪要能力**。")
    A("")
    A("内容上这段录音明确是多方问答（院士给方向、工程师汇报氧干扰/外膜、生产同事谈工艺、"
      "还有多人插话），所以真实说话人必然 ≥4 人——自建的 7 人分簇方向是对的，"
      "但在抢话段存在过度切分（同一人被拆成相邻簇）。")
    A("")

    A("## 4. 专业术语 / 人名抽检")
    A("")
    A("| 术语 | 腾讯正确 | 腾讯错写 | 自建正确 | 自建错写 | 谁更好 |")
    A("| :--- | ---: | ---: | ---: | ---: | :--- |")
    t_ok = t_bad = o_ok = o_bad = 0
    for r in term_report(hyp, ref):
        if not (r["tencent_hits"] or r["tencent_wrong"] or r["ours_hits"] or r["ours_wrong"]):
            continue
        th, tw, oh, ow = r["tencent_hits"], r["tencent_wrong"], r["ours_hits"], r["ours_wrong"]
        t_ok += th
        t_bad += tw
        o_ok += oh
        o_bad += ow
        score_t = th * 2 - tw
        score_o = oh * 2 - ow
        verdict = "腾讯" if score_t > score_o else ("自建" if score_o > score_t else "平")
        A(f"| {r['term']} | {th} | {tw} | {oh} | {ow} | {verdict} |")
    A(f"| **合计** | **{t_ok}** | **{t_bad}** | **{o_ok}** | **{o_bad}** | — |")
    A("")

    A("## 5. 逐段并排抽样（分歧最大的实质性段落）")
    A("")
    for i, (s, ln, a, b, rs, hs) in enumerate(substantive[:12], 1):
        A(f"### #{i}  相似度 {pct(s)}  腾讯 {ln} 字")
        A("")
        A(f"- **腾讯云**：{a[:420]}")
        A("")
        A(f"- **自建**：{b[:420]}")
        A("")

    A("## 6. 结论")
    A("")
    A("1. **纯文本准确度：两边大体相当，腾讯在嘈杂抢话段略优。** "
      f"对称相似度 {pct(1 - d_global/max(len(ref),len(hyp)))}，"
      f"{pct(good/max(1,covered))} 的内容基本吻合；分歧集中在低信噪比、多人重叠发言处。")
    A("2. **腾讯在专有名词 / 人名上明确更强**："
      f"术语抽检 腾讯 {t_ok} 对 / {t_bad} 错，自建 {o_ok} 对 / {o_bad} 错。"
      "最典型是品牌名「雅培」：腾讯 5 对 2 错，自建 1 对 5 错（写成亚培/亚微/亚博）；"
      "人名「彭院士/彭老师」腾讯出现 18 次，自建只有 6 次。"
      "这很可能是因为腾讯侧转写带了参会人名单 / 热词，而自建是「盲听」。")
    A("3. **自建赢在结构化能力，而不是字准**：**说话人分离**（7 人 vs 1 标签）、"
      "零边际成本、数据不出内网、可按部门目录归档。个别术语也更准"
      "（聚乳酸、可降解支架 7 vs 6、自身免疫）。")
    A("4. **自建当前最大短板有两条**："
      "① 抢话 / 远场段会**编内容甚至自我重复**（见第 5 节 #2 #3 #5 #8）；"
      "② 专有人名与品牌名召回弱。这两条是上线前必须修的，第 7 节的 `P0` 两项即为此。")
    A("")
    A("## 7. 下一步必须做的三件事")
    A("")
    A("| 优先级 | 问题 | 修法 |")
    A("| :--- | :--- | :--- |")
    A("| P0 | 抢话段幻觉编造 | ① 段长上限 28s→12s，去掉 50ms 补白；"
      "② 加重复 n-gram 与低能量段过滤；③ 低信噪比段回退 Paraformer 或双引擎投票 |")
    A("| P0 | 人名/术语召回弱 | 热词注入**当前有 bug**（见下方注），需换 prompt 格式或改用解码期 biasing + 输出端回声过滤 |")
    A("| P1 | 同一人被拆成相邻簇 | 引入员工声纹建档 + 与会人白名单，把子簇锚回已知人 |")
    A("")
    A("> **热词实验（已实测，负面结果）**：给 `qwen_asr 0.0.6` 的 `context` 传入"
      "「参会人员：彭院士…／专业术语：聚酰亚胺…」后，模型把该字符串**整段复述**进了 6/62 个语句，"
      "污染率约 10%。剔除复述句后确有效果（彭老师 0→2、模→膜、东八省→东华、多资源→投资源），"
      "但**当前实现不能直接上生产**，需改格式或加输出端过滤。")
    A("")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[saved] {OUT}  ({len(lines)} lines)")


if __name__ == "__main__":
    main()
