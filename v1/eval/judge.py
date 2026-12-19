# -*- coding: utf-8 -*-
"""规则判官：检查 关键词 / 禁止词 / 引用 / 拒答 维度。

对应评测设计的简化版：
- 正确性  = required_keywords 全部命中
- 合规性  = forbidden_keywords 一个都不许出现
- 可追溯  = 期望引用时，回答里要有「来源」
- 拒答    = out_of_scope 题必须拒答，且不得编造引用
"""


class Judge:
    def check(self, case, answer):
        required = case.get("required_keywords", [])
        forbidden = case.get("forbidden_keywords", [])
        expect_cite = case.get("expect_citation", True)
        ctype = case.get("type", "fact")

        missing = [k for k in required if k not in answer]
        hits = [k for k in forbidden if k in answer]

        keyword_ok = len(missing) == 0
        forbidden_ok = len(hits) == 0
        citation_ok = (not expect_cite) or ("来源" in answer)

        # 超出范围（out_of_scope）：必须拒答，且不得编造引用（答案里不应出现“来源”）
        abstain_ok = True
        if ctype == "out_of_scope":
            abstain_ok = "来源" not in answer

        passed = keyword_ok and forbidden_ok and citation_ok and abstain_ok

        return {
            "passed": passed,
            "keyword_ok": keyword_ok,
            "forbidden_ok": forbidden_ok,
            "citation_ok": citation_ok,
            "abstain_ok": abstain_ok,
            "missing_keywords": missing,
            "hit_forbidden": hits,
        }
