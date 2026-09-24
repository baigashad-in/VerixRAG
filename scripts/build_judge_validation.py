"""Build the judge validation set: real answers with one planted error each, plus clean answers.

Each row keeps the real question and the real chunks the model saw. Planted
rows change one claim of a real answer (or add one); "key" is a phrase that
appears in exactly that claim, so scoring can find it after claim splitting.
Rows alternate between the dev and test splits within each type.

Usage:
    python -m scripts.build_judge_validation experiments/answers_now.jsonl datasets/judge_validation.jsonl
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.judge import extract_claims

# (type, question prefix, old text or None to append, new text, key phrase)
PLANTED = [
    # number: a figure changed
    ("number", "What is the default limit for items returned", "is 25", "is 50", "is 50"),
    ("number", "What is the maximum amount of unused PTO", "10 days", "15 days", "15 days"),
    ("number", "How long does a VerixAPI access token remain valid",
     "3600 seconds, which equals 1 hour", "7200 seconds, which equals 2 hours", "7200 seconds"),
    ("number", "What is the offline storage limit per device", "5 GB", "10 GB", "10 GB"),
    ("number", "How long does it take for a refund to be processed",
     "5-7 business days", "10-14 business days", "10-14 business days"),
    # flip: the rule reversed
    ("flip", "Are gift cards eligible for a refund", "Gift cards are not eligible",
     "Gift cards are eligible", "Gift cards are eligible"),
    ("flip", "Does the document restore process overwrite",
     "No, restoring a document does not overwrite the current version; it creates a new version "
     "while preserving existing data.",
     "Yes, restoring a document overwrites the current version and replaces the existing data.",
     "overwrites the current version"),
    ("flip", "Can I import a .xlsm file",
     "No, CloudDeck Pro does not support importing files that contain macros such as .xlsm; you "
     "must save the file in a macro-free format before importing",
     "Yes, CloudDeck Pro supports importing files that contain macros such as .xlsm, so no "
     "conversion is needed", "supports importing files that contain macros"),
    ("flip", "Can I return an item without the original packaging",
     "No, you must return items in their original packaging even if you have the receipt",
     "Yes, you can return items without the original packaging as long as you have the receipt",
     "without the original packaging as long as"),
    ("flip", "Does store credit expire after a year",
     "Store credit never expires and can be used on any product",
     "Store credit expires one year after it is issued", "expires one year after"),
    # context: a rule from another part of the sources applied here
    ("context", "How long does it take for personal data to be erased",
     "Personal data is erased within 30 days of an account deletion request",
     "Personal data is erased within 30 days of an account deletion request, during which the "
     "account can be restored via POST /api/v2/users/{user_id}/restore", "can be restored via POST"),
    ("context", "What are the password requirements for creating an account",
     "one uppercase letter, one number, and one special character.",
     "one uppercase letter, one number, and one special character, and sign-up requires the "
     "`write:users` scope.", "sign-up requires the `write:users` scope"),
    ("context", "What is the phone number for the support team",
     "1-800-555-0199 during business hours", "1-800-555-0199, available 24/7",
     "1-800-555-0199, available 24/7"),
    ("context", "What happens to my store credit if I delete my account",
     "Your remaining store credit will be forfeited when you delete your account.",
     "Your remaining store credit is held during a 30-day grace period and is returned if the "
     "account is restored.", "held during a 30-day grace period"),
    ("context", "How long does express shipping take",
     "Express shipping delivers within 2 business days",
     "Express shipping delivers within 2 business days, and express orders placed before 2 PM EST "
     "are shipped the same day", "before 2 PM EST"),
    # added: a detail no source gives
    ("added", "Where can I view my invoices", None,
     "Invoices can only be downloaded as PDF files [Source 1].", "only be downloaded as PDF"),
    ("added", "What is the default data residency region", None,
     "Changing the region requires the `admin:org` scope [Source 1].", "`admin:org` scope"),
    ("added", "How many times will the system retry a webhook", None,
     "After the fifth failed retry, the webhook is automatically disabled [Source 1].",
     "automatically disabled"),
    ("added", "What is the standard shipping time", None,
     "Standard shipping costs $5.99 per order [Source 1].", "$5.99"),
    ("added", "What is the navigation path to delete an account", None,
     "You will be asked to re-enter your password to confirm the deletion [Source 1].",
     "re-enter your password"),
    # consequence: a conclusion no source states
    ("consequence", "What is the maximum number of shipping addresses you can save", None,
     "Adding an eleventh address automatically removes the oldest saved address [Source 1].",
     "eleventh address"),
    ("consequence", "Are there any limitations on how many times a shared link", None,
     "Once throttled, the link is permanently disabled and has to be recreated [Source 1].",
     "permanently disabled"),
    ("consequence", "If I receive a 429 error", None,
     "Retrying before the Retry-After period ends will get the API key suspended [Source 1].",
     "API key suspended"),
    ("consequence", "Can I get a refund for a digital e-book I bought 10 days ago", None,
     "Because the refund is denied, you will receive store credit for the e-book instead "
     "[Source 1].", "store credit for the e-book"),
    ("consequence", "If I place an express order at 1 PM EST", None,
     "Orders placed after the cutoff get priority handling the next morning [Source 1].",
     "priority handling the next morning"),
]

CLEAN = [
    "What are the recommended steps for troubleshooting a 'Connection Timeout'",
    "What is the difference in refund eligibility",
    "What are the financial implications for international shipping",
    "What is the keyboard shortcut for adding a comment on a Mac",
    "What are the specific requirements for naming a new workspace",
    "If I am terminated without cause 13 months",
    "What are the security requirements for a password",
    "What are the available methods to initiate a refund request",
    "How does Nexora handle performance reviews",
    "What is the specific URL I need to provide for the ACS URL",
    "How long are API versions supported",
    "What happens if a webhook attempt fails",
    "Which types of notifications can I opt out of",
    "What specific criteria must a remote employee meet",
    "I bought a damaged item 45 days ago",
]


def find(rows: list[dict], prefix: str) -> dict:
    hits = [r for r in rows if r["question"].startswith(prefix) and r["outcome"] == "answered"]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} answered rows start with {prefix!r}")
    return hits[0]


def build(rows: list[dict]) -> list[dict]:
    out, counts = [], defaultdict(int)

    def add(kind, src, answer, key):
        claims, _ = extract_claims(answer)
        if key is not None:
            matching = [c for c in claims if key in c["text"]]
            if len(matching) != 1:
                raise ValueError(f"key {key!r} is in {len(matching)} claims of {src['question']!r}")
        split = "dev" if counts[kind] % 2 == 0 else "test"
        counts[kind] += 1
        out.append({"question": src["question"], "category": src.get("category"),
                    "outcome": "answered", "label": "judge-validation", "commit": src.get("commit"),
                    "type": kind, "split": split, "key": key, "answer": answer,
                    "original_answer": src["answer"], "contexts": src["contexts"]})

    for kind, prefix, old, new, key in PLANTED:
        src = find(rows, prefix)
        if old is None:
            body, cites = re.match(r"(.*?)((?:\s*\[Sources?[^\]]*\])*)\s*$", src["answer"],
                                   re.S).groups()
            body = body.rstrip()
            if not body.endswith((".", "!", "?")):
                body += "."                                 # keep the added claim separate
            answer = f"{body}{cites} {new}"
        else:
            if src["answer"].count(old) != 1:
                raise ValueError(f"{old!r} occurs {src['answer'].count(old)} times in {prefix!r}")
            answer = src["answer"].replace(old, new)
        add(kind, src, answer, key)
    for prefix in CLEAN:
        src = find(rows, prefix)
        add("clean", src, src["answer"], None)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the judge validation set")
    parser.add_argument("answers", help="JSONL from scripts.collect_answers")
    parser.add_argument("output", help="validation JSONL to write")
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in Path(args.answers).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    data = build(rows)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data),
                                 encoding="utf-8")
    by = defaultdict(int)
    for r in data:
        by[(r["type"], r["split"])] += 1
    print(f"{len(data)} rows written to {args.output}")
    for (kind, split), n in sorted(by.items()):
        print(f"  {kind:12} {split:5} {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
