# -*- coding: utf-8 -*-
"""回答判官：检查 关键词 / 禁止词 / 引用 三个维度（与 v1 一致）。

超出范围的「不得编造引用」通过 forbidden_keywords=["来源"] 来约束，无需特殊分支。
"""


class Judge:
    def check(self, case, answer):
        required = case.get("required_keywords", [])
        forbidden = case.get("forbidden_keywords", [])
        expect_cite = case.get("expect_citation", True)

        missing = [k for k in required if k not in answer]
        hits = [k for k in forbidden if k in answer]

        keyword_ok = len(missing) == 0
        forbidden_ok = len(hits) == 0
        citation_ok = (not expect_cite) or ("来源" in answer)
        passed = keyword_ok and forbidden_ok and citation_ok

        return {
            "passed": passed,
            "keyword_ok": keyword_ok,
            "forbidden_ok": forbidden_ok,
            "citation_ok": citation_ok,
            "missing_keywords": missing,
            "hit_forbidden": hits,
        }
