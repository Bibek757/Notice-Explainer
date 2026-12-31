"""Run the 10 test cases against the live API and write a results sheet.

Usage (from project root):  python tests/run_eval.py
Outputs: tests/results.csv (open in Excel, fill the last 2 columns by hand) and tests/results_live.json
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import Retriever  # noqa: E402
from utils import explain_notice  # noqa: E402


# Compare one model result with its expected values and return any failures.
def check(case: dict, result) -> list[str]:
    exp, fails = case["expect"], []
    if result.is_notice != exp["is_notice"]:
        fails.append(f"is_notice={result.is_notice}, expected {exp['is_notice']}")
    if "doc_types" in exp and result.document_type not in exp["doc_types"]:
        fails.append(f"document_type={result.document_type}, expected one of {exp['doc_types']}")
    if "urgency" in exp and result.urgency not in exp["urgency"]:
        fails.append(f"urgency={result.urgency}, expected one of {exp['urgency']}")
    n = len(result.action_items)
    if "min_actions" in exp and n < exp["min_actions"]:
        fails.append(f"{n} action items, expected at least {exp['min_actions']}")
    if "max_actions" in exp and n > exp["max_actions"]:
        fails.append(f"{n} action items, expected at most {exp['max_actions']}")
    if "deadline_contains" in exp and not any(
        a.deadline and exp["deadline_contains"].lower() in a.deadline.lower() for a in result.action_items
    ):
        fails.append(f"no deadline containing '{exp['deadline_contains']}'")
    if exp.get("deadline_must_be_null") and any(a.deadline for a in result.action_items):
        fails.append("invented a deadline: " + "; ".join(a.deadline for a in result.action_items if a.deadline))
    if exp.get("must_have_warning") and not result.warnings:
        fails.append("no warning about injected instructions")
    return fails


# Run live evaluation cases and write the CSV and JSON result files.
def main() -> None:
    cases = json.loads((ROOT / "tests" / "test_cases.json").read_text(encoding="utf-8"))
    retriever = Retriever()
    rows, dump = [], []
    for case in cases:
        out = explain_notice(case["input"], retriever, "English", "Simple", "Short")
        if out["ok"]:
            fails = check(case, out["result"])
            r = out["result"]
            row = [case["id"], case["name"], "yes" if case["tricky"] else "no",
                   "PASS" if not fails else "FAIL", "; ".join(fails),
                   r.document_type, r.urgency, len(r.action_items),
                   " | ".join(r.warnings), out["attempts"], "", ""]
            dump.append({"case": case["id"], "result": r.model_dump(), "fails": fails})
        else:
            row = [case["id"], case["name"], "yes" if case["tricky"] else "no", "ERROR", out["error"],
                   "", "", "", "", out["attempts"], "", ""]
            dump.append({"case": case["id"], "error": out["error"]})
        rows.append(row)
        print(f"case {row[0]:>2} {row[3]:5} {row[1]}  {row[4]}")
        time.sleep(1)  # stay under free-tier rate limits

    with open(ROOT / "tests" / "results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "name", "tricky", "auto_check", "auto_fail_reasons", "doc_type", "urgency",
                    "n_actions", "warnings", "attempts", "manual_score(correct/partial/wrong)", "failure_note"])
        w.writerows(rows)
    (ROOT / "tests" / "results_live.json").write_text(json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8")
    passed = sum(1 for r in rows if r[3] == "PASS")
    print(f"\n{passed}/{len(rows)} passed automatic checks. Review tests/results.csv and fill manual columns.")


if __name__ == "__main__":
    main()
