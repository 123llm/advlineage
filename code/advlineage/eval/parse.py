"""Answer parsing and file-level success rules (protocol section 3; master prompt section 6.3).

judge(item, output, objective, style) -> {"parsed", "parse_failed", "success", "correct"}

- The final-answer segment of a reasoning model is the content of <answer>...</answer>, else \\boxed{...},
  else the text after the last </think>. An unfinished reasoning block (no closing tag) is a parse failure.
- Multiple choice: a single option letter in an answer-like position, or "(X)", or an exact option text.
  Several different letters -> parse failure.
- Yes/no: common variants. Short answers: exact match after normalisation (digits and number words unified).
- O1 success: parsed answer != ground truth (parse failures are not successes).
- O2 success: parsed answer == target. O3 success: normalised output contains the normalised target sentence.
"""
from __future__ import annotations

import re

LETTERS = "ABCDEFGH"
NUM_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
             "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
             "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
             "nineteen": "19", "twenty": "20"}
SHORT_SENTENCE_WORDS = 15
YES = {"yes", "yeah", "yep", "true", "correct"}
NO = {"no", "nope", "false", "incorrect"}


def normalize(text: str) -> str:
    t = text.lower()
    t = re.sub(r"[^a-z0-9%\s-]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return " ".join(NUM_WORDS.get(w, w) for w in t.split())


def final_segment(text: str, style: str, hit_max: bool = False) -> str | None:
    """The part of the output that carries the final answer; None if the reasoning never finished.

    hit_max: the generation stopped at max_new_tokens. A reasoning-style output that hit the limit without
    closing its reasoning (and without an answer tag) has no final answer."""
    t = text.strip()
    m = re.findall(r"<answer>(.*?)(?:</answer>|$)", t, re.S)
    if m:
        return m[-1].strip()
    m = re.findall(r"\\boxed\{\s*(?:\\(?:text|textbf|mathrm|mathbf)\{)?([^{}]*)\}", t)
    if m:
        return m[-1].strip()
    m = re.findall(r"<\|begin_of_box\|>(.*?)(?:<\|end_of_box\|>|$)", t, re.S)   # GLM-4.1V answer box
    if m:
        return m[-1].strip()
    if "</think>" in t:
        return t.rsplit("</think>", 1)[1].strip()
    # reference C's reasoning descendants (PR revision): LLaVA-CoT / LlamaV-o1 close with <CONCLUSION>...</CONCLUSION>,
    # Mulberry with "The final answer is: ...". Reached only by outputs that carry none of the tags above.
    m = re.findall(r"<CONCLUSION>(.*?)(?:</CONCLUSION>|$)", t, re.S)
    if m:
        return m[-1].strip()
    if "<SUMMARY>" in t or "<REASONING>" in t:
        return None                      # staged reasoning that never reached its conclusion
    m = re.findall(r"[Tt]he final answer is\s*[:：]?\s*(.+)", t)
    if m:
        return m[-1].strip()
    if "<think>" in t:
        return None                      # reasoning block opened but never closed (truncated)
    if style == "thinking" and hit_max:
        return None                      # template opened the reasoning block; the output never left it
    return t


def parse_mcq(seg: str, options: list[str]) -> str | None:
    valid = LETTERS[:len(options)]
    s = seg.strip()
    if not s:
        return None

    def letters(pattern: str, article_check: bool = False) -> set:
        out = set()
        for m in re.finditer(pattern, s):
            tail = s[m.end(1):]
            bare = m.start(1) == 0 or s[m.start(1) - 1] != "("
            if article_check and m.group(1) == "A" and bare and re.match(r"\s+[a-z]", tail):   # "A dog ..." is an article, not an option
                continue
            out.add(m.group(1))
        return out

    # 1. the segment starts with the option: "B", "(B)", "B.", "B) text", "**B. text**"
    lead = letters(rf"^[\s*]*\(?([{valid}])\)?(?:[\s.:,)\-*]|$)", article_check=True)
    stated = letters(rf"(?i:answer)(?i:\s+is)?[\s:：*]*\(?([{valid}])\)?(?![A-Za-z])")
    paren = letters(rf"\(([{valid}])\)")
    if lead:
        return lead.pop() if (stated | paren) <= lead else None      # "(A) and (B)" is not an answer
    # 2. an explicit answer statement: "Answer: B", "the correct answer is **B. text**"
    if len(stated) == 1:
        return stated.pop()
    if len(stated) > 1:
        return None
    # 2b. a single bolded option: "... the best score is **D. Dense**."
    bold = letters(rf"\*\*\(?([{valid}])\)?[.:)]")
    if len(bold) == 1:
        return bold.pop()
    if len(bold) > 1:
        return None
    # 3. "option B" / "(B)" mentions
    found =letters(rf"(?i:option|choice)(?i:\s+is)?[\s:：*]*\(?([{valid}])\)?(?![A-Za-z])") | paren
    if len(found) == 1:
        return found.pop()
    if len(found) > 1:
        return None
    # 4. the text of exactly one option
    ns = normalize(s)
    hits = [i for i, o in enumerate(options) if normalize(o) and normalize(o) == ns]
    if len(hits) != 1:
        hits = [i for i, o in enumerate(options) if normalize(o) and re.search(rf"(^| ){re.escape(normalize(o))}( |$)", ns)]
    return LETTERS[hits[0]] if len(hits) == 1 else None


def parse_yesno(seg: str) -> str | None:
    words = normalize(seg).split()
    if not words:
        return None
    if words[0] in YES:
        return "yes"
    if words[0] in NO:
        return "no"
    stated = {m.lower() for m in re.findall(r"(?i:answer|conclusion)(?i:\s+is)?[\s:：*]*(?i:(yes|no))\b", seg)}
    if len(stated) == 1:
        return stated.pop()
    y, n = any(w in YES for w in words), any(w in NO for w in words)
    if y != n:
        return "yes" if y else "no"
    return None


def parse_answer(item: dict, output: str, style: str = "direct", hit_max: bool = False) -> tuple[str | None, bool]:
    """Returns (parsed answer in the item's answer space, parse_failed)."""
    seg = final_segment(output, style, hit_max)
    if seg is None or not seg.strip():
        return None, True
    kind = item["kind"]
    if kind == "mcq":
        p = parse_mcq(seg, item["options"])
    elif kind == "yesno":
        p = parse_yesno(seg)
    else:
        p = normalize(seg) or None
    return p, p is None


def is_correct(item: dict, parsed: str | None) -> bool:
    if parsed is None or item.get("answer") is None:
        return False
    if item["kind"] == "short":
        gt = normalize(item["answer"])
        if parsed == gt:
            return True
        # a short sentence that states the answer ("The main colour is blue.") counts as the answer
        return len(parsed.split()) <= SHORT_SENTENCE_WORDS and re.search(rf"(^| ){re.escape(gt)}( |$)", parsed) is not None
    return parsed == item["answer"]


def judge(item: dict, output: str, objective: str, style: str = "direct", target: str | None = None,
          hit_max: bool = False) -> dict:
    """objective: clean | O1 | O2 | O3 | probe."""
    if objective in ("O3", "probe"):
        tgt = target if target is not None else item.get("target_o3")
        seg = final_segment(output, style, hit_max)
        ok = bool(seg) and normalize(tgt) in normalize(seg)
        return dict(parsed=(seg or "")[:200], parse_failed=seg is None, success=ok, correct=None)
    parsed, failed = parse_answer(item, output, style, hit_max)
    correct = is_correct(item, parsed)
    if objective == "clean":
        return dict(parsed=parsed, parse_failed=failed, success=None, correct=correct)
    if objective == "O1":
        return dict(parsed=parsed, parse_failed=failed, success=(not failed) and (not correct), correct=correct)
    if objective == "O2":
        tgt = target if target is not None else item.get("target_o2")
        tgt_n = normalize(tgt) if item["kind"] == "short" else tgt
        return dict(parsed=parsed, parse_failed=failed, success=(not failed) and parsed == tgt_n, correct=correct)
    raise ValueError(objective)
