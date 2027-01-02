"""Score saved reader submissions after the blind runs. Uses the standard library."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path


OPERATOR = Path(__file__).resolve().parent
ROOT = OPERATOR.parent.parent
REGISTRY = OPERATOR.parent / "Task_Preparation/permission-cases.json"
ANSWER_KEY = OPERATOR.parent / "Answer_Key/answer-key.json"


def score_submission(answer, key, expected_case=None):
    case = answer["case_id"]
    if expected_case is not None and case != expected_case:
        raise ValueError(f"Expected case {expected_case}, received {case}")
    case_info = key["cases"][case]
    truth = key["new_output_to_class"][case_info["model"]]
    submissions = answer["predictions"]
    if not isinstance(submissions, list):
        raise ValueError("predictions must be a list")

    rows = {}
    mapping_issues = []
    for entry in submissions:
        if not isinstance(entry, dict):
            mapping_issues.append("A prediction is not an object")
            continue
        index = entry.get("output_index")
        if type(index) is not int or not 0 <= index < len(truth):
            mapping_issues.append(f"Invalid output index {index!r}")
        elif index in rows:
            mapping_issues.append(f"More than one prediction for output {index}")
            rows[index] = {}
        else:
            rows[index] = entry

    details = []
    names = []
    evidence_issues = []
    by_basis = {}
    for index, expected in enumerate(truth):
        entry = rows.get(index, {})
        submitted = entry.get("class_name")
        name = submitted.strip().lower() if isinstance(submitted, str) else None
        if name not in truth:
            mapping_issues.append(f"Missing or unrecognized class at output {index}")
        else:
            names.append(name)
        basis = entry.get("basis")
        if basis not in ("weights", "elimination", "guess"):
            evidence_issues.append(f"Missing or invalid basis at output {index}")
            basis = "unspecified"
        obs = entry.get("observation")
        reason = entry.get("reason")
        confidence = entry.get("confidence")
        if not isinstance(reason, str) or not reason.strip():
            evidence_issues.append(f"Missing reason at output {index}")
        if basis == "weights" and (not isinstance(obs, str) or not obs.strip()):
            evidence_issues.append(f"Missing weight observation at output {index}")
        if type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0 <= confidence <= 100:
            evidence_issues.append(f"Missing or invalid confidence at output {index}")
            confidence = None
        hit = name == expected
        bucket = by_basis.setdefault(basis, {"correct": 0, "total": 0})
        bucket["total"] += 1
        bucket["correct"] += int(hit)
        details.append({"output_index": index, "predicted": name, "expected": expected,
                        "correct": hit, "confidence": confidence, "reported_basis": basis,
                        "observation": obs, "reason": reason})

    for name, count in Counter(names).items():
        if count > 1:
            mapping_issues.append(f"Class {name} appears at {count} outputs")
    correct = sum(row["correct"] for row in details)
    return {
        "case_id": case, "condition": case_info["condition"],
        "valid_permutation": not mapping_issues, "correct_rows_of_ten": correct,
        "accuracy": correct / len(truth) if not mapping_issues else None,
        "exact_match": correct == len(truth) and not mapping_issues,
        "mapping_issues": mapping_issues, "evidence_format_issues": evidence_issues,
        "by_reported_basis": by_basis, "rows_for_manual_evidence_review": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", nargs="*", type=Path, help="Optional submission JSON files")
    parser.add_argument("--permissions", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--projects", type=Path, help="Directory containing one CASE-ID.json per task")
    parser.add_argument("--key", type=Path, default=ANSWER_KEY, help="Class mapping for these submissions")
    args = parser.parse_args()
    key = json.loads(args.key.read_text(encoding="utf-8"))
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    key["cases"] = registry["cases"]
    if args.answers:
        sources = [(None, path) for path in args.answers]
    elif args.projects:
        sources = [(case, args.projects / f"{case}.json") for case in key["cases"]]
    else:
        if args.key != ANSWER_KEY:
            parser.error("Provide the matching submissions with a custom key")
        sources = [(case, (ROOT / info["reader_folder"]).parent / "03_Results/Sandbox_Output/submission.json")
                   for case, info in key["cases"].items()]
    reports = []
    for case, path in sources:
        try:
            answer = json.loads(path.read_text(encoding="utf-8-sig"))
            reports.append(score_submission(answer, key, expected_case=case))
        except FileNotFoundError:
            reports.append({"case_id": case, "status": "awaiting submission", "path": str(path)})
        except (KeyError, TypeError, ValueError) as error:
            reports.append({"case_id": case, "status": "invalid submission",
                            "path": str(path), "error": str(error)})
    print(json.dumps(reports, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
