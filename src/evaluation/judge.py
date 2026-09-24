"""Claim-level faithfulness judge for saved answers.

Claims are the answer's sentences, split in code so every judge sees the same
claims. Statements about what the documents do not cover are set aside, not
judged. One LLM call per answer checks all claims against the full sources.
"""

import hashlib
import json
import math
import re
import time

from src.generation.generator import RAGGenerator

PROMPT_VERSION = "v2"   # v2: a citation after a full stop no longer merges two sentences

GAP_RE = re.compile(
    r"\b(?:documents?|sources?|polic(?:y|ies)|handbook|guide|guidance|documentation|manual|"
    r"information|text)\b[^.;]{0,60}?\b(?:do|does|did)(?:\s+not|n't|n\u2019t)\s+(?:specify|mention|"
    r"describe|cover|state|include|list|indicate|address|confirm|provide|say|define|detail|"
    r"explain|give)\b"
    r"|\b(?:it|they|this|that)\s+(?:do|does|did)(?:\s+not|n't|n\u2019t)\s+(?:specify|mention|describe|"
    r"state|indicate|confirm|address|say|define)\b"
    r"|\bnot\s+(?:covered|specified|mentioned|described|listed|addressed|stated|defined)\b"
    r"|(?:don't|do not|don\u2019t) have enough information",
    re.IGNORECASE)
CITATION_MARK = re.compile(r"\s*\[Sources?\s*[^\]]*\]")
CITE_AFTER_STOP = re.compile(r"([.!?])((?:\s*\[Sources?\s*[^\]]*\])+)")
CLAUSE_RE = re.compile(r"(;\s+|,\s+(?:and|but|so)\s+)")
MIN_WORDS = 3

PROMPT = """You check whether claims are supported by sources.

QUESTION (context only, not evidence):
{question}

SOURCES:
{sources}

CLAIMS:
{claims}

For each claim decide whether the sources support it.
- supported = true only if every part of the claim is stated in the sources or follows
  directly from their wording: a paraphrase, or a yes/no that applies a stated rule to the
  facts given in the question.
- supported = false if the claim adds a detail, condition, consequence or generalisation that
  no source states, applies a rule from one context to a different one, or contradicts a source.
- Judge each claim against all sources, not only the one it cites.

Reply with JSON only, exactly one entry per claim:
{{"verdicts": [{{"claim": 1, "supported": true, "sources": [2]}}, ...]}}
"sources" lists every source number that supports the claim ([] if none)."""


class JudgeError(Exception):
    """Judge reply missing or not parseable."""


class QuotaExhausted(Exception):
    """Daily quota reached on every key; resume later."""


def answer_id(question: str, answer: str) -> str:
    return hashlib.sha1(f"{question}\n{answer}".encode()).hexdigest()[:12]


def _split_gaps(sentence: str) -> list[tuple[str, bool]]:
    """Separate "the documents do not say X" clauses from the facts in the same sentence."""
    if not GAP_RE.search(sentence):
        return [(sentence, False)]
    pieces = CLAUSE_RE.split(sentence)          # text, separator, text, ...
    out: list[tuple[str, bool]] = []
    current = ""
    for k in range(0, len(pieces), 2):
        text = pieces[k].strip()
        if GAP_RE.search(text):
            if current:
                out.append((current.strip(), False))
                current = ""
            out.append((text, True))
        else:
            current = f"{current}{pieces[k - 1]}{text}" if current else text
    if current:
        out.append((current.strip(), False))
    return out


def extract_claims(answer: str) -> tuple[list[dict], list[str]]:
    """Split an answer into claims (text without citation marks, cited ids) and gap statements."""
    text = RAGGenerator._normalise_citations(answer)
    # "...hour. [Source 1] Next..." -> "...hour [Source 1]. Next..." so the sentences split
    text = CITE_AFTER_STOP.sub(lambda m: f" {m.group(2).strip()}{m.group(1)}", text)
    claims, gaps = [], []
    for block in re.split(r"\n\s*\n|\n(?=\s*(?:[-*\u2022]|\d+[.)])\s)", text.strip()):
        for sentence in RAGGenerator._split_sentences(block.strip()):
            plain = CITATION_MARK.sub("", sentence).strip()
            plain = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "", plain)
            if len(plain.split()) < MIN_WORDS:
                continue
            cited = sorted(RAGGenerator._cited_ids(sentence))
            for part, is_gap in _split_gaps(plain):
                if is_gap:
                    gaps.append(part)
                elif len(part.split()) >= MIN_WORDS:
                    claims.append({"i": len(claims) + 1, "text": part, "cited": cited})
    return claims, gaps


def build_prompt(question: str, contexts: list[dict], claims: list[dict]) -> str:
    sources = "\n\n".join(f"[Source {c['n']}]\n{c['text']}" for c in contexts)
    numbered = "\n".join(f"{c['i']}. {c['text']}" for c in claims)
    return PROMPT.format(question=question, sources=sources, claims=numbered)


def parse_verdicts(raw: str, n_claims: int) -> dict[int, dict]:
    """Map claim number -> {supported, sources}; raises JudgeError unless every claim is judged."""
    clean = raw.strip()
    if clean.startswith("```"):
        clean = clean.split("\n", 1)[-1].rsplit("```", 1)[0]
    try:
        data = json.loads(clean)
    except json.JSONDecodeError as exc:
        raise JudgeError(f"not JSON: {exc}") from exc
    items = data.get("verdicts") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise JudgeError("no verdicts list")
    out = {}
    for item in items:
        try:
            i = int(item["claim"])
        except (KeyError, TypeError, ValueError):
            raise JudgeError(f"bad verdict entry: {item!r}"[:200])
        value = item.get("supported")
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            value = value.strip().lower() == "true"
        if not isinstance(value, bool):
            raise JudgeError(f"claim {i}: supported is {value!r}")
        sources = item.get("sources") or []
        out[i] = {"supported": value,
                  "sources": sorted({int(s) for s in sources if str(s).isdigit()})}
    missing = [i for i in range(1, n_claims + 1) if i not in out]
    if missing:
        raise JudgeError(f"no verdict for claims {missing}")
    return {i: out[i] for i in range(1, n_claims + 1)}


def call_judge(prompt: str, model: str, effort: str, keys: list[str], completion=None,
               sleep=time.sleep, max_wait_s: float = 600) -> str:
    """One judge call with key rotation; waits on per-minute limits, stops on daily ones."""
    if completion is None:
        from litellm import completion
    from src.generation.generator import _retry_after
    exhausted: set[int] = set()
    waited, idx, limited_in_row = 0.0, 0, 0
    while True:
        live = [i for i in range(len(keys)) if i not in exhausted]
        if not live:
            raise QuotaExhausted("daily limit reached on every key")
        key_no = live[idx % len(live)]
        kwargs = {"model": model, "messages": [{"role": "user", "content": prompt}],
                  "temperature": 0.0, "max_tokens": 4096, "api_key": keys[key_no]}
        if effort:
            kwargs["reasoning_effort"] = effort
        try:
            response = completion(**kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            if not any(t in msg for t in ("429", "rate", "quota", "limit")):
                raise
            if "per day" in msg:
                exhausted.add(key_no)
                print(f"    key #{key_no + 1} hit its daily limit", flush=True)
                continue
            idx += 1
            limited_in_row += 1
            if limited_in_row >= len(live):
                wait = _retry_after(exc, default=20.0)
                if waited + wait > max_wait_s:
                    raise QuotaExhausted(f"still rate limited after {waited:.0f}s") from exc
                print(f"    all keys rate limited, waiting {wait:.0f}s", flush=True)
                sleep(wait)
                waited += wait
                limited_in_row = 0
            continue
        text = (response.choices[0].message.content or "").strip()
        if not text:
            raise JudgeError("empty reply")
        return text


def judge_row(row: dict, llm, model: str, effort: str) -> dict:
    """Judge one saved answer. llm(prompt) -> reply text."""
    claims, gaps = extract_claims(row["answer"])
    result = {"id": answer_id(row["question"], row["answer"]), "question": row["question"],
              "label": row.get("label"), "commit": row.get("commit"),
              "judge_model": model, "effort": effort or "default",
              "prompt_version": PROMPT_VERSION, "gaps": gaps, "claims": claims,
              "error": None, "raw": None}
    if not claims:
        return result
    prompt = build_prompt(row["question"], row["contexts"], claims)
    for attempt in range(2):
        try:
            raw = llm(prompt if attempt == 0 else prompt + "\n\nYour previous reply was invalid. "
                      "Reply with the JSON object only, one entry per claim.")
            result["raw"] = raw[:4000]
            verdicts = parse_verdicts(raw, len(claims))
            break
        except JudgeError as exc:
            result["error"] = f"JudgeError: {exc}"
    else:
        return result
    result["error"] = None
    for claim in claims:
        v = verdicts[claim["i"]]
        claim["supported"] = v["supported"]
        claim["sources"] = v["sources"]
        claim["cited_supports"] = (bool(set(claim["cited"]) & set(v["sources"]))
                                   if claim["cited"] else None)
    return result


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for k successes out of n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarise(rows: list[dict]) -> dict:
    """Claim- and answer-level unsupported rates for judged rows without errors."""
    ok = [r for r in rows if not r.get("error")]
    claims = [c for r in ok for c in r["claims"]]
    unsupported = [c for c in claims if c.get("supported") is False]
    with_claims = [r for r in ok if r["claims"]]
    bad_answers = [r for r in with_claims if any(c.get("supported") is False for c in r["claims"])]
    cited = [c for c in claims if c.get("supported") and c.get("cited_supports") is not None]

    def rate(k, n):
        lo, hi = wilson(k, n)
        return {"k": k, "n": n, "rate": round(k / n, 4) if n else None,
                "ci95": [round(lo, 4), round(hi, 4)]}

    return {"answers_judged": len(ok), "errors": len(rows) - len(ok),
            "answers_with_claims": len(with_claims),
            "gap_statements": sum(len(r["gaps"]) for r in ok),
            "unsupported_claims": rate(len(unsupported), len(claims)),
            "answers_with_unsupported": rate(len(bad_answers), len(with_claims)),
            "cited_source_supports": rate(sum(c["cited_supports"] for c in cited), len(cited))}
