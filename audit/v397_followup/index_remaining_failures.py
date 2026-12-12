"""Retain every remaining historical failure without treating a label as a fix.

Categories describe the observed failure, not a blanket root-cause verdict.
The raw assertion and traceback stay attached to each row for independent
review. Multiple unittest subtest failures can share one testcase identity.
"""
from pathlib import Path
from collections import Counter
import csv
import json
import re
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "evidence/CPU_INITIAL_FAILURES_RECHECK.xml"


def category(name, message, detail):
    combined = message + "\n" + detail
    if "CUDA GPU required" in combined:
        return "requires_cuda", "This CPU invocation stopped at its explicit CUDA prerequisite; no GPU behavior verdict follows."
    if any(x in combined for x in ("Pinned UavNetSim missing", "Pinned original source missing", "Original submodule absent", "UavNetSim source pin changed", "Original UavNetSim pin mismatched", "UavNetSim checkout", "V312 wrong upstream pin")):
        return "upstream_checkout_metadata", "The source archive lacks the required upstream checkout metadata or resolves the parent repository HEAD. Do not fabricate .git or replace the expected upstream pin."
    if any(x in combined for x in ("Frozen checksum mismatch", "Frozen canonical learner SHA changed", "frozen SHA mismatch", "Frozen source SHA mismatch", "Frozen scenario/algorithm SHA drift", "SOURCE_CHANGED", "BLOCKED_NOT_FROZEN")):
        return "historical_frozen_source_guard", "The current source differs from the historical frozen experiment. Resealing its hash would not prove scientific equivalence; the old guard remains visible."
    if re.search(r"[0-9a-f]{40,64}", message) and ("==" in message or "!=" in message):
        return "hash_or_pin_assertion", "Observed hash/pin inequality. This row requires source/provenance adjudication before updating any expected digest."
    if "CalledProcessError" in message and "git" in message and any(x in message for x in ("show", "diff")):
        return "historical_git_object_unavailable", "The requested historical Git object cannot be read in this checkout. A portable source archive does not contain the complete Git object database."
    if "Error launching kernel" in combined and "arguments but kernel requires" in combined:
        return "legacy_kernel_call_abi", "A historical caller has an argument-count mismatch with the current kernel. Its intended semantics must be checked before adapting the call."
    if "V288 locks no shield" in combined:
        return "legacy_configuration_lock", "The caller requests a configuration forbidden by its V288 lock. The historical lock was not silently disabled."
    if ("FileNotFoundError" in combined or "does not exist" in combined) and ("gpu_evidence" in combined or "/Downloads/" in combined):
        return "external_evidence_missing", "The expected external evidence path is absent. Source code alone cannot recreate the historical experiment result."
    if "manifest" in name.lower() or "SOURCE_SHA256_MANIFEST.json" in message:
        return "manifest_or_inventory_contract", "The historical manifest/inventory check failed. The V397 portable package receives its own freshly verified manifest; historical manifests are preserved."
    if any(x in message for x in ("45 != 30", "45 == 30", "exceeded 500 lines", "not less than or equal to 500", "not less than or equal to 450")) or re.search(r"\b\d+ <= (450|500)\b", message) or "requirements_layout" in name:
        return "historical_layout_or_size_contract", "An old exact layout/file-count/line-budget contract differs from the current tree. This is retained separately from a behavioral failure."
    if ("not found in" in message or ("assert '" in message and " in '" in message)):
        return "source_text_contract", "The check asserts a source spelling or substring. Its failure is observed, but equivalent or changed runtime behavior must be judged separately."
    return "behavior_or_other_needs_adjudication", "Unresolved assertion retained with its complete traceback. It is not automatically considered obsolete, harmless, or a confirmed current-production defect."


def main():
    rows = []
    for case in ET.parse(SOURCE).iter("testcase"):
        name = case.get("classname", "") + "::" + case.get("name", "")
        for ordinal, element in enumerate([*case.findall("failure"), *case.findall("error")], 1):
            message = element.get("message", "")
            detail = element.text or ""
            label, reason = category(name, message, detail)
            rows.append({"test": name, "failure_ordinal": ordinal,
                         "observed_category": label, "status": "REMAINS_FAILING_IN_CPU_RECHECK",
                         "interpretation_limit": reason, "message": message,
                         "raw_detail": detail, "evidence": str(SOURCE.relative_to(HERE))})
    counts = dict(sorted(Counter(r["observed_category"] for r in rows).items()))
    result = {"failure_elements": len(rows), "failed_testcase_identities": len({r["test"] for r in rows}),
              "scope": "Original full-suite failures re-run after V397 fixes; not a second complete suite.",
              "classification_is_not_a_fix_or_blanket_root_cause_proof": True,
              "counts": counts, "failures": rows}
    (HERE / "REMAINING_CPU_FAILURES_V397.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    with (HERE / "REMAINING_CPU_FAILURES_V397.csv").open("w", newline="") as stream:
        fields = [k for k in rows[0] if k != "raw_detail"]
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps({k: v for k, v in result.items() if k != "failures"}, indent=2))


if __name__ == "__main__":
    main()
