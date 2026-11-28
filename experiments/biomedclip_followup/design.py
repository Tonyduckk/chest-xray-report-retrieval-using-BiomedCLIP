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
    "control": "重训线性 D，对等基线",
    "view_weight": "改变正位与侧位的融合权重",
    "view_specific": "两种视角分别学习一个投影",
    "view_dropout": "训练时随机屏蔽单个视角",
    "whole_frame": "保留胸片边缘的等比填充",
    "patch_mean": "融合全局向量与局部图块均值",
    "sections": "分别编码 Findings 与 Impression，再与全文融合",
    "rare_findings": "按训练集阳性频率给少见发现加权",
    "polarity_cost": "调整临床目标温度及正负翻转惩罚",
    "hard_negative": "额外拉开高分且临床矛盾的报告",
    "weight_average": "对同一条训练轨迹的权重做指数平均",
    "visual_lora": "低秩微调 BiomedCLIP 视觉最后一层 MLP",
    "text_lora": "低秩微调 BiomedCLIP 文本最后一层投影",
    "both_lora": "同时低秩微调视觉与文本末层",
    "clinical_axes": "从两端的 BiomedCLIP 向量学习 13 条临床方向",
    "neighbor": "用相似训练胸片对应的报告向量辅助检索",
    "hub_penalty": "降低对许多训练胸片都取得高分的报告的排名",
    "optimizer": "联合搜索学习率与权重衰减",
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
