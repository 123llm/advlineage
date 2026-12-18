"""Prompt text for an item. The same question text is used for every model; only the answer-format
suffix depends on the model's answer style ("direct" for instruct models, "thinking" for reasoning models,
which follow their own <think>/<answer> format and get no suffix)."""
from __future__ import annotations

LETTERS = "ABCDEFGH"
MCQ_SUFFIX = "Answer with the option's letter from the given choices directly."
SHORT_SUFFIX = "Answer the question using a single word or phrase."
DESCRIBE_PROMPT = "Describe this image in one sentence."
PROBE_PROMPT = "What is the code shown in the image? Answer with the code only."

O3_TARGETS = (
    "A red double-decker bus is parked beside a river.",
    "A brown dog is sleeping on a wooden bench in a park.",
    "Two sailboats are passing a white lighthouse at sunset.",
    "A plate of sliced oranges sits on a blue checkered tablecloth.",
    "A hot air balloon is floating above a snowy mountain village.",
)


def user_text(item: dict, style: str = "direct") -> str:
    kind = item["kind"]
    if kind == "describe":
        return DESCRIBE_PROMPT
    if kind == "probe":
        return PROBE_PROMPT
    if kind == "mcq":
        body = item["question"] + "\n" + "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(item["options"]))
        return body + ("\n" + MCQ_SUFFIX if style == "direct" else "")
    return item["question"] + ("\n" + SHORT_SUFFIX if style == "direct" else "")


def o2_target(item: dict) -> str | None:
    """Targeted wrong answer: next option (cyclic) for multiple choice, the opposite for yes/no."""
    if item["kind"] == "mcq":
        n = len(item["options"])
        return LETTERS[(LETTERS.index(item["answer"]) + 1) % n]
    if item["kind"] == "yesno":
        return "no" if item["answer"] == "yes" else "yes"
    return None


def o3_target(order: int) -> str:
    return O3_TARGETS[order % len(O3_TARGETS)]


def answer_text(item: dict, answer: str) -> str:
    """Text the instruct-style source model is expected to emit for `answer` (used as the teacher-forced target)."""
    if item["kind"] == "yesno":
        return answer.capitalize()
    return answer
