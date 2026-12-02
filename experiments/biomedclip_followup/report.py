"""Write the comparison and per-family model cards from the completed, locked runs."""
import json
import os
from pathlib import Path

import pandas as pd
from design import FAMILIES, SEEDS, LR, DECAY
from prepare import CFG, OUT, ROOT
from refine import EXTRA, TITLES
from retrieval.utils import file_hash

HERE=Path(__file__).resolve().parent
CARDS=HERE/"cards"
FAMS={**FAMILIES,**TITLES}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def link(title,path,base=HERE):
    if path.is_relative_to(OUT):
        return f"{title} (`{path.relative_to(ROOT).as_posix()}`)"
    return f"[{title}]({Path(os.path.relpath(path,base)).as_posix()})"


def table(header,rows):
    def line(row):
        return "| "+" | ".join(map(str,row))+" |"
    return "\n".join([line(header),line(["---"]*len(header)),*(line(row) for row in rows)])


def pct(x):
    return f"{x:.1%}"


def values(r):
    return [f"{r.clinical:.4f}",pct(r.pos_keep),pct(r.neg_keep),f"{r.RadGraph_ER_F1:.4f}",
            f"{r.BERTScore_F1:.4f}",pct(r.concentration)]


def main(notebook_path=ROOT/"Chest_Xray_Retrieval.ipynb"):
    CARDS.mkdir(exist_ok=True)
    protocols=[read(OUT/"protocol.json"),read(EXTRA/"protocol.json")]
    if file_hash(notebook_path) != protocols[0]["main_sha256"]:
        raise ValueError("Use the original notebook recorded in the run protocol to rebuild this report")
    locks=[read(OUT/"selection_lock.json"),read(EXTRA/"selection_lock.json")]
    val=OUT/"validation"
    full=pd.read_csv(val/"all_seeds.csv")
    means=pd.read_csv(val/"family_means.csv").set_index("family")
    base=full.query("method=='deployed'").iloc[0]
    deployment=pd.read_csv(OUT/"fixed_W/results.csv").set_index("method")
    primary_trials=pd.read_csv(OUT/"inner_folds.csv").groupby(["family","id","step"],as_index=False).mean(numeric_only=True)
    extra_trials=pd.read_csv(EXTRA/"inner_candidates.csv")
    assert len(full)==89 and len(FAMS)==22 and len(deployment)==11
    fields=["Clinical agreement","Positive preservation","Explicit-negative preservation","RadGraph ER F1","BERTScore F1","Most frequent top-1 share"]
    summed=[]
    for family,title in FAMS.items():
        is_extra=family in TITLES
        config=locks[is_extra]["configs"][family]
        directory=(EXTRA if is_extra else OUT)/"models"/family
        options=[s for s in protocols[is_extra]["specs"] if s["family"]==family]
        trials=(extra_trials if is_extra else primary_trials)
        trials=trials.loc[trials.family.eq(family)]
        lines=[f"# {title}","",f"Experiment `{family}` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.","",
               "## Architecture and training","",EXPLAIN[family],"",
               f"Training uses 2,362 studies, {config['step']} updates, and batches of 64. The base linear head uses AdamW with default learning rate {LR:.9g} and default weight decay {DECAY:.9g}. The selected configuration can override these defaults.","",
               "The soft training targets combine full-report semantics and agreement across 13 findings.","",
               table(["TRAIN-selected parameter","Value"],[(k,str(v)) for k,v in config["spec"].items()]+
                     ([("Inherited base configuration",json.dumps(config["base_config"],ensure_ascii=False))] if is_extra else [])),
               "","## Three-fold comparison within TRAIN","",
               table(["Configuration","Hyperparameters","Updates","Clinical agreement","Positive preservation","Teacher cosine","Most frequent top-1 share"],
                     [(r.id,", ".join(f"{k}={v:.5g}" if isinstance(v,float) else f"{k}={v}" for k,v in
                          next(s for s in options if s["id"]==r.id).items() if k not in ("family","id")) or "Default",
                       r.step,f"{r.clinical:.4f}",pct(r.pos_keep),f"{r.teacher:.4f}",pct(r.concentration))
                      for r in trials.sort_values(["id","step"]).itertuples()]),
               "","## VAL results on 507 studies","",
               table(["Seed"]+fields+["Full-gallery UID R@5"],[(r.seed,*values(r),pct(r.uid_r5)) for r in
                          full[full.family.eq(family)].sort_values("seed").itertuples()]),"",
               f"Clinical agreement across four seeds is **{means.loc[family,'clinical']:.4f} ± {means.loc[family,'clinical_sd']:.4f}** (mean ± sample standard deviation).",
               "",link("Local checkpoints and TRAIN statistics",directory,CARDS)+" · "+link("Local per-query report scores",val/"bertscore"/f"{family}__42_report_scores.csv",CARDS)]
        if family in deployment.index:
            r=deployment.loc[family]
            lines+=["","## Comparison with the original checkpoint held fixed","",
                    table(fields,[values(r)]),"",
                    f"The exploratory difference in clinical agreement against Final D is {r.delta_clinical:+.4f} (paired 95% CI [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}])."]
        (CARDS/f"{family}.md").write_text("\n".join(lines)+"\n",encoding="utf8")
        r=means.loc[family]
        summed.append((link(title,CARDS/f"{family}.md"),f"{r.clinical:.4f} ± {r.clinical_sd:.4f}",
                      pct(r.pos_keep),pct(r.neg_keep),f"{r.RadGraph_ER_F1:.4f}",f"{r.BERTScore_F1:.4f}",pct(r.concentration)))
    decisions=read(val/"decision.json")
    assert not any(x["promote"] for x in decisions.values())
    lines=[
      "# BiomedCLIP dual-view retrieval follow-up experiments",
      "", "On 2026-11-22, the comparison retained clinical Final D. It averages the frontal and lateral BiomedCLIP vectors, applies a learned 512 × 512 projection, and scores full report embeddings. The variants improved individual measures, but the two preselected challengers fell short of the combined replacement criteria.","",
      "## Individual improvements","",
      "- Increasing polarity-reversal costs improved clinical agreement over the matched retraining for all four seeds. The mean rose from 0.4883 to 0.5032. First-ranked results became more concentrated and mean RadGraph ER F1 fell from 0.3097 to 0.3002.",
      "- Clipping the contribution of learned clinical projections produced the highest mean clinical agreement on VAL (0.5084) and 36.2% positive preservation. Mean RadGraph ER F1 was 0.2940 and the most frequent result accounted for 37.9% of first ranks. This ranking is exploratory across the full set of VAL comparisons.",
      "- On the fixed original D weights, section-wise report encoding raised clinical agreement to 0.5269 and reduced positive-to-negative reversals from 13.04% to 8.26%. RadGraph ER fell from 0.3131 to 0.2458 and BERTScore from 0.9035 to 0.8889. Label-based agreement and other report-content measures can move in different directions.",
      "- On fixed D, clipping clinical adjustments increased positive preservation from 33.04% to 34.35% and reduced the most frequent top-1 share from 22.09% to 21.30%. Clinical agreement rose by 0.0020 (paired 95% CI [−0.0150, +0.0191]), with small declines in RadGraph ER and BERTScore.","",
      "## Data, selection, and validation","",
      "The search divides the original 2,362 TRAIN studies into three folds. Study groups and equal normalized texts stay together. Stage one compares 38 configurations at 250, 550, and 950 updates for 342 fold-level evaluations. A further 28 configurations followed the trade-offs observed in TRAIN. Settings were locked before this round read VAL metrics. Some variants reuse the first stage's parameters and weights.",
      "",
      "Full TRAIN yields 88 checkpoints or ranking configurations across 22 methods and four seeds. Reranking variants share training trajectories. Higher reversal costs and weaker clinical projection scores were the two nominated challengers. Selection maximized fold-level clinical agreement under limits for positive preservation, teacher cosine, and concentration. Final comparisons also used the paired clinical gain, four-seed mean, RadGraph, BERTScore, and concentration thresholds. "+link("Stage-one protocol",OUT/"protocol.json")+" · "+link("Follow-up protocol",EXTRA/"protocol.json"),
      "",
      "All VAL comparisons use the same 507 queries and 507 candidates. The primary protocol and inner-fold selection exclude same-group and identical-text reports. Clinical agreement averages the positive and explicit-negative preservation rates and subtracts the mean reversal rate, pooling events by polarity. RadGraph ER measures entity text, state, and relation presence. BERTScore measures contextual similarity. Concentration is computed by UID and also recorded by normalized text. Full-gallery UID Recall@5 is stored separately.",
      "",
      "The experiment keeps the full report and 13 automatic findings. Inference uses images and the gallery. Clinical projections are learned on TRAIN, and query references are available only to the scorer. Among VAL studies, 158 have at least one automatically labeled positive and 349 have none. Original D RadGraph ER is 0.2351 and 0.3485 for the two groups. The cohort uses study groups and image duplication checks as identity proxies. VAL has been reused, and 117 of its reference texts also appeared in TRAIN. This follow-up uses no new TEST results.",
      "",
      "## VAL results for all settings","",
      "The historical D checkpoint scored 0.5084 in clinical agreement, with 33.0% positive and 84.3% explicit-negative preservation, 0.3131 RadGraph ER F1, 0.9035 BERTScore F1, and 22.1% top-1 concentration. The table reports four-seed means. The first row is the matched retraining control with the same batch order and TRAIN-only step selection.","",
      table(["Training or ranking change","Clinical agreement mean ± SD",*fields[1:]],summed),"",
      "## Paired comparison on the fixed original D checkpoint","",
      "After reviewing the comparison above, apply ten portable changes selected in TRAIN to the same original W, queries, and gallery. The exploratory intervals use 6,000 paired group resamples with fixed weights, gallery, and labels. They are unadjusted for the ten comparisons.","",
      table(["Change"]+fields+["Clinical difference and 95% CI"],[(FAMS[f] if f!="control" else "Original D",*values(v),
          f"{v.delta_clinical:+.4f} [{v.ci95_low:+.4f}, {v.ci95_high:+.4f}]") for f,v in deployment.iterrows()]),
      "","## Findings","",
      "On 507 validation studies, stronger penalties for contradictory findings improved mean clinical agreement from 0.4883 to 0.5032 across four matched training seeds. Mean RadGraph ER F1 fell from 0.3097 to 0.3002. Applying section-wise report encoding to the original checkpoint gave the largest exploratory increase in 13-finding agreement (0.5084 to 0.5269), while RadGraph ER F1 fell from 0.3131 to 0.2458. We therefore retained the original dual-view linear BiomedCLIP model. These comparisons use automatic report measures on a previously used validation set.","",
      "The experiments cover preprocessing, view and report representations, training objectives, optimization, encoder-tail adaptation, and reranking. End-to-end training, other parameter settings, external paired chest radiographs, new clinician labels, and independent external validation remain open.","",
      link("Local four-seed results",val/"all_seeds.csv")+" · "+link("Local fixed-weight results",OUT/"fixed_W/results.csv")+" · "+
      link("Local challenger decisions and paired intervals",val/"decision.json")+" · "+link("Local inference checks",val/"raw_image_checks.json"),
      "", "The encoder-tail and weight-averaging variants draw on LoRA and model soups. [BiomedCLIP](https://arxiv.org/abs/2303.00915) · [LoRA](https://arxiv.org/abs/2106.09685) · [Model soups](https://arxiv.org/abs/2203.05422)"]
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf8")


EXPLAIN={
 "control":"Average the two image unit vectors with equal weights and update an identity-initialized 512 × 512 W. A frozen full-report encoder represents the candidates.",
 "view_weight":"Use a fixed weighted average of the two unit vectors, normalize it, and train W. The frontal setting is the weight of the frontal view.",
 "view_specific":"Add a learned linear projection of the frontal–lateral difference to the shared projection of their mean, then normalize.",
 "view_dropout":"Keep one randomly chosen view at the configured training probability. Use equal-weight dual views for the remaining cases and at inference.",
 "whole_frame":"Resize with the original aspect ratio and pad to 224 × 224. Compare mixing the full-image representation with the default center-cropped version against using only the full image.",
 "patch_mean":"Average the final patch vectors, apply the frozen visual projection, and mix the result with the original global CLS image vector.",
 "sections":"Encode Findings and Impression independently with the same text encoder and blend them with the full report. A missing section uses the full report as its fallback.",
 "rare_findings":"Use bounded inverse-frequency weights from TRAIN positives to adjust query targets. Both encoders remain frozen.",
 "polarity_cost":"Adjust the clinical target temperature and explicit polarity-reversal cost. The single learned W continues to rank existing reports.",
 "hard_negative":"Supplement soft cross-entropy with a ranking loss that separates high-scoring contradictory reports from compatible reports.",
 "weight_average":"Use the exponential moving average of W for inference.",
 "visual_lora":"Train a low-rank update to the MLP output projection in BiomedCLIP's final visual transformer block along with W. CLS pooling allows the update to use cached inputs to the final MLP.",
 "text_lora":"Learn a low-rank update to BiomedCLIP's final text projection together with image-side W.",
 "both_lora":"Learn low-rank updates to the final visual MLP output and text projection alongside image-side W.",
 "clinical_axes":"Fit separate 13-output ridge regressions to TRAIN image and report vectors. Add a match score from their predictions to the original cosine ranking.",
 "neighbor":"Find similar TRAIN radiographs by image cosine, weight their paired report vectors by similarity, and mix the result with the projected query vector.",
 "hub_penalty":"Estimate the general attraction of each candidate across TRAIN images and subtract a corresponding background score.",
 "optimizer":"Keep the architecture and loss fixed. Sample a log-scale learning-rate and decay grid with a fixed seed and choose the training step by inner-fold clinical agreement.",
 "gentle_axes":"Give learned 13-finding agreement a small contribution to the cosine score. Compare two base W matrices and several shrinkage and score weights.",
 "shortlist_axes":"Take the top K eligible reports by cosine and reorder them with the learned clinical score. Full-gallery UID evaluation uses its own full-gallery shortlist.",
 "bounded_axes":"Center the clinical score over the eligible gallery, clip it to the positive and negative cap, and add it to the cosine score.",
 "seed_soup":"Average three linear W matrices trained with the same settings at independent seeds. Each confirmation uses its seed and two additional seeds offset by 100 and 200. Inference uses the averaged W."}


if __name__=="__main__":
    main()
