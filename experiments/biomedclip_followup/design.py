"""Prospective search space. All choices are local to the follow-up."""
from itertools import product
from math import exp, log

import numpy as np

FOLDS = 3
STEPS = [250, 550, 950]
SEEDS = [42, 43, 44, 45]
LR = 0.00015056253242260755
DECAY = 0.00005123065034532936
FAMILIES = {
    "control": "Matched linear D retraining",
    "view_weight": "Unequal frontal and lateral fusion",
    "view_specific": "View-specific projections",
    "view_dropout": "Random view dropout during training",
    "whole_frame": "Aspect-ratio padding to retain the full radiograph",
    "patch_mean": "Global and mean patch embedding fusion",
    "sections": "Section-wise and full-report embedding fusion",
    "rare_findings": "Inverse-frequency weighting for rare findings",
    "polarity_cost": "Clinical target temperature and reversal penalties",
    "hard_negative": "Separating high-scoring contradictory reports",
    "weight_average": "Exponential moving average of training weights",
    "visual_lora": "LoRA on the final BiomedCLIP visual MLP",
    "text_lora": "LoRA on the final BiomedCLIP text projection",
    "both_lora": "LoRA on both encoder tails",
    "clinical_axes": "Learned projections for 13 clinical findings",
    "neighbor": "Retrieval assisted by similar training studies",
    "hub_penalty": "Penalty for reports that score highly across training images",
    "optimizer": "Joint learning rate and weight decay search",
}


def candidates():
    rng = np.random.default_rng(4471)
    def logdraw(lo, hi):
        return float(exp(rng.uniform(log(lo), log(hi))))
    options = {
        "control": [{}],
        "view_weight": [{"frontal": a} for a in (0.30, 0.72)],
        "view_specific": [{"side_reg": a} for a in (0.2, 1.0)],
        "view_dropout": [{"drop_view": a} for a in (0.12, 0.30)],
        "whole_frame": [{"padded": a} for a in (0.5, 1.0)],
        "patch_mean": [{"patch": a} for a in (0.18, 0.4)],
        "sections": [{"section": a, "impression_share": b} for a, b in [(0.5, 0.5), (0.75, 0.65)]],
        "rare_findings": [{"rare": a} for a in (0.35, 0.70)],
        "polarity_cost": [{"clinical_temp": t, "flip_cost": c} for t,c in ((0.17,1.4),(0.32,2.1))],
        "hard_negative": [{"hard": a} for a in (0.06, 0.2)],
        "weight_average": [{"ema": a} for a in (0.98, 0.995)],
        "clinical_axes": [{"axes": a, "ridge": lam} for a,lam in [(0.06,0.10),(0.16,0.25),(0.32,0.5)]],
        "neighbor": [{"neighbor_blend": a, "k": k} for a,k in [(0.12,8),(0.3,24)]],
        "hub_penalty": [{"hub": a, "k": 16} for a in (0.12,0.32)],
        "optimizer": [{"lr": lr, "decay": wd} for lr,wd in product(
            [logdraw(3e-5,1e-4),logdraw(2e-4,6e-4)],
            [logdraw(2e-6,3e-5),logdraw(1e-3,0.05)])],
    }
    for family in ("visual_lora","text_lora","both_lora"):
        options[family] = [{"rank": r, "tail_lr": lr} for r,lr in ((4,0.00020),(12,0.00055))]
    return [dict(family=f, id=f"{f}_{i+1}", **p) for f in FAMILIES for i,p in enumerate(options[f])]


RULE = {
    "selection": "Per family, maximize mean inner-fold clinical score at a common setting and step. "
                 "For the cross-family nomination only, require positive preservation >= matched control - 0.02, "
                 "teacher cosine >= control - 0.003, and maximum Top-1 UID share <= control + 0.03. "
                 "Control is eligible; break ties by specification order, then earlier step.",
    "confirmation": "After locking all full-training settings, compare each on historical VAL using four common seeds. "
                    "The nominated challenger is the highest eligible non-control on TRAIN folds even if control leads. "
                    "Recommend replacing deployed seed-42 D only if the paired group-bootstrap lower 95% bound for its "
                    "seed-42 clinical gain is above zero, mean clinical beats matched retraining, seed-42 RadGraph ER "
                    "and BERTScore do not decline and concentration does not increase; no alternative winner picked on VAL.",
    "bootstrap": "6000 paired resamples of VAL group_id, fixed gallery, intervals conditional on checkpoint.",
    "test": "No new TEST access. Known historical VAL is a replication check, not a new test cohort.",
}
