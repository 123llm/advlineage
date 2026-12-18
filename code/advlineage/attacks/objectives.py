"""Attack objectives (FEASIBILITY section 1.2). Each objective returns a scalar loss to MINIMISE and the
adversarial margin M (positive = the surrogate decodes the adversarial outcome); M is used for analysis only.

O1  untargeted: push the probability of the correct answer's first token down (saturating form).
O2  targeted answer: negative log-likelihood of the target answer (teacher forcing, turn closed).
O3  targeted string: negative log-likelihood of the target sentence.
probe: like O3 with a marker code as target.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..data import prompts

TAU = 1e-6


class Objective:
    name = "?"

    def __init__(self, wb, item: dict, target: str | None = None):
        self.wb, self.item = wb, item
        self.user_text = wb.user_text(item)
        self.target_text = target

    def compute(self, x01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(loss, margin), both differentiable."""
        raise NotImplementedError

    def loss(self, x01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        loss, margin = self.compute(x01)
        return loss, margin.detach()

    def describe(self) -> dict:
        return dict(objective=self.name, target=self.target_text)


def _answer_sets(wb, item) -> dict[str, list[int]]:
    """First-token id sets for every candidate answer of the item (letters, yes/no, or the short answer)."""
    if item["kind"] == "mcq":
        cands = list(prompts.LETTERS[:len(item["options"])])
    elif item["kind"] == "yesno":
        cands = ["yes", "no"]
    else:
        cands = [item["answer"]]
    return {c: wb.first_token_ids(prompts.answer_text(item, c)) for c in cands}


class Untargeted(Objective):
    name = "O1"

    def __init__(self, wb, item, target=None):
        super().__init__(wb, item, None)
        self.sets = _answer_sets(wb, item)
        self.gt = item["answer"]

    def compute(self, x01):
        lp = F.log_softmax(self.wb.logits(x01, self.user_text)[0], dim=-1)
        lp_gt = torch.logsumexp(lp[self.sets[self.gt]], dim=0)
        loss = lp_gt - torch.log1p(-lp_gt.exp().clamp(max=1 - 1e-6) + TAU)
        others = [torch.logsumexp(lp[ids], dim=0) for c, ids in self.sets.items() if c != self.gt]
        if others:
            margin = torch.stack(others).max() - lp_gt
        else:                                  # short answers: best token outside the answer's first-token set
            mask = torch.ones_like(lp, dtype=torch.bool)
            mask[self.sets[self.gt]] = False
            margin = lp[mask].max() - lp_gt
        return loss, margin


class TargetedText(Objective):
    """O2 (target answer) and O3 / probe (target sentence): teacher-forced NLL of the target, turn closed."""

    def __init__(self, wb, item, target: str, name: str):
        super().__init__(wb, item, target)
        self.name = name
        self.ids = wb.target_ids(prompts.answer_text(item, target) if name == "O2" else target, close_turn=True)

    def compute(self, x01):
        lg = self.wb.logits(x01, self.user_text, self.ids)
        loss = F.cross_entropy(lg, self.ids)
        tgt = lg.gather(1, self.ids.view(-1, 1)).squeeze(1)
        other = lg.scatter(1, self.ids.view(-1, 1), float("-inf")).max(dim=1).values
        return loss, (tgt - other).min()


def build(name: str, wb, item: dict, target: str | None = None) -> Objective:
    if name == "O1":
        return Untargeted(wb, item)
    if name == "O2":
        t = target or item.get("target_o2")
        if t is None:
            raise ValueError(f"item {item['item_id']} has no O2 target")
        return TargetedText(wb, item, t, "O2")
    if name in ("O3", "probe"):
        return TargetedText(wb, item, target or item.get("target_o3"), name)
    raise ValueError(name)


def applicable(name: str, item: dict) -> bool:
    if name == "O1":
        return item["kind"] in ("mcq", "yesno", "short")
    if name == "O2":
        return item.get("target_o2") is not None
    if name == "O3":
        return item["kind"] == "describe"
    return True
