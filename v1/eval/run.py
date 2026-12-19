# -*- coding: utf-8 -*-
"""评测入口：python eval/run.py [--mock] [--limit N] [--out PATH]

逐个跑 cases.json，统计总体通过率、分维度通过率、按题型通过率，
并把结果写成 JSON（默认 eval/results/<时间戳>.json），便于对比两次改动的分数差。
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")  # 统一 UTF-8 输出，避免中文乱码
except Exception:
    pass

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))  # 让 run.py 能 import 到 v1 根目录的 db / agent

from env import load_env  # noqa: E402
load_env()

from db import KnowledgeBase  # noqa: E402
from agent import ConsultAgent  # noqa: E402
from judge import Judge  # noqa: E402

TYPE_NAMES = {
    "fact": "事实",
    "multi": "多轮",
    "out_of_scope": "超出范围",
    "tool_call": "工具调用",
}


def parse_args():
    p = argparse.ArgumentParser(description="跑 v1 评测集并出分")
    p.add_argument("--mock", action="store_true", help="强制走 Mock，忽略 config.json / 环境变量里的 Key")
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 条（调试用，0 表示全跑）")
    p.add_argument("--out", default="", help="结果 JSON 路径，默认 eval/results/<时间戳>.json")
    return p.parse_args()


def main():
    args = parse_args()
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    agent = ConsultAgent(config, force_mock=args.mock)
    mode = "mock" if args.mock else ("real" if agent.llm.__class__.__name__ == "OpenAILLM" else "mock")
    model = getattr(agent.llm, "model", "unknown")

    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    if args.limit > 0:
        cases = cases[: args.limit]
    judge = Judge()

    n = len(cases)
    n_pass = kw_pass = forb_pass = cite_pass = 0
    failures = []
    type_stat = {}  # type -> [pass, total]

    for c in cases:
        ans = agent.answer(c["question"], c.get("history"))
        r = judge.check(c, ans)
        n_pass += r["passed"]
        kw_pass += r["keyword_ok"]
        forb_pass += r["forbidden_ok"]
        cite_pass += r["citation_ok"]
        t = c.get("type", "fact")
        s = type_stat.setdefault(t, [0, 0])
        s[1] += 1
        s[0] += r["passed"]
        if not r["passed"]:
            reasons = []
            if not r["keyword_ok"]:
                reasons.append(f"缺关键词 {r['missing_keywords']}")
            if not r["forbidden_ok"]:
                reasons.append(f"命中禁止词 {r['hit_forbidden']}")
            if not r["citation_ok"]:
                reasons.append("缺引用 [来源]")
            if not r.get("abstain_ok", True):
                reasons.append("编造了引用")
            failures.append({
                "id": c["id"], "type": t, "question": c["question"],
                "answer": ans, "reasons": reasons,
            })

    print(f"评测完成：{n} 条用例（模式：{mode} / 模型：{model}）")
    print(f"总体通过率（关键词+禁止词+引用+拒答 全满足）：{n_pass}/{n} = {n_pass / n * 100:.1f}%")
    print(f"关键词命中率：{kw_pass}/{n} = {kw_pass / n * 100:.1f}%")
    print(f"禁止词合规率：{forb_pass}/{n} = {forb_pass / n * 100:.1f}%")
    print(f"引用覆盖率：{cite_pass}/{n} = {cite_pass / n * 100:.1f}%")

    print("\n按题型：")
    for t in ["fact", "multi", "out_of_scope", "tool_call"]:
        if t in type_stat:
            p, tot = type_stat[t]
            print(f"  {TYPE_NAMES.get(t, t)}({t}): {p}/{tot} = {p / tot * 100:.1f}%")

    if failures:
        print("\n未通过用例：")
        for f in failures:
            print(f"  - [{f['id']}] {f['question']} -> {'; '.join(f['reasons'])}")

    # ---- 落盘 ----
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "model": model,
        "cases_file": "eval/cases.json",
        "total": n,
        "passed": n_pass,
        "pass_rate": round(n_pass / n * 100, 1),
        "dimensions": {
            "keyword": round(kw_pass / n * 100, 1),
            "forbidden": round(forb_pass / n * 100, 1),
            "citation": round(cite_pass / n * 100, 1),
        },
        "by_type": {
            t: {"pass": v[0], "total": v[1], "rate": round(v[0] / v[1] * 100, 1)}
            for t, v in type_stat.items()
        },
        "failures": failures,
    }
    out = Path(args.out) if args.out else (
        HERE / "results" / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{mode}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存：{out}")


if __name__ == "__main__":
    main()
