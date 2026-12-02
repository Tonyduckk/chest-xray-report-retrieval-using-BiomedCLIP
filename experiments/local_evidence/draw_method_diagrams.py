"""Draw the diagrams used by METHODS_GUIDE.md."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).resolve().parent / "method_diagrams"
BG, INK, MUTED, BORDER = "#f6f8fc", "#142635", "#4b6275", "#ccdae6"
STYLES = {
    "input": ("#ffffff", BORDER),
    "frozen": ("#e8f0fb", "#b9cde5"),
    "learned": ("#e2f3ed", "#a0cbbd"),
    "score": ("#fcf0dc", "#dfc59b"),
}


def font():
    return "DejaVu Sans"


def page(title, subtitle, footer):
    fig = plt.figure(figsize=(16, 9), facecolor=BG)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.text(.62, 8.56, title, fontsize=23, color=INK, weight="bold", va="top")
    ax.text(.64, 7.97, subtitle, fontsize=11.2, color=MUTED, va="top")
    ax.plot([.65, 15.35], [7.61, 7.61], color=BORDER, lw=1)
    if footer:
        ax.text(.64, .36, footer, fontsize=10.1, color=MUTED, va="center")
    return fig, ax


def label(ax, x, y, value):
    ax.text(x, y, value, fontsize=11.4, weight="bold", color=MUTED, va="center")


def panel(ax, x, y, width, height, title, detail="", kind="input"):
    fill, edge = STYLES[kind]
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.025,rounding_size=.13",
                                facecolor=fill, edgecolor=edge, linewidth=1))
    if detail:
        ax.text(x+.15, y+height-.20, title, fontsize=11.4, weight="bold", color=INK, va="top")
        ax.text(x+.15, y+height-.57, detail, fontsize=9.2, color=MUTED, va="top", linespacing=1.30)
    else:
        ax.text(x+.15, y+height/2, title, fontsize=11, weight="bold", color=INK, va="center")
    return x, y, width, height


def arrow(ax, begin, end, style="-"):
    ax.add_patch(FancyArrowPatch(begin, end, arrowstyle="-|>", mutation_scale=14,
                                linewidth=1.3, color="#597a90", linestyle=style,
                                shrinkA=4, shrinkB=4))


def chain(ax, x, y, width, nodes, height=1.32, gap=.40):
    cell = (width - gap * (len(nodes) - 1)) / len(nodes)
    boxes = [panel(ax, x+k*(cell+gap), y, cell, height, *n) for k, n in enumerate(nodes)]
    for a, b in zip(boxes, boxes[1:]):
        arrow(ax, (a[0]+a[2], a[1]+a[3]/2), (b[0], b[1]+b[3]/2))
    return boxes


def save(fig, file):
    fig.savefig(OUT / file, dpi=145, facecolor=BG)
    plt.close(fig)


def final_d():
    fig, ax = page("Final Model D · Retrieve reports from two views",
                   "Blue denotes frozen encoders or features, green denotes trained parameters, and orange denotes scoring.",
                   "Evaluate the top eligible report against the reference. Report labels and graphs can be indexed in advance.")
    label(ax, .65, 7.20, "Inference · Image path")
    image = chain(ax, .65, 5.72, 14.70, [
        ("Frontal and lateral", "Two radiographs of one study", "input"),
        ("Frozen BiomedCLIP", "Encode each view separately\nwith shared weights", "frozen"),
        ("Two 512-D vectors", "Equal average, then normalize", "frozen"),
        ("Linear projection W", "512 × 512, bias-free\nNormalize the output", "learned"),
        ("Cosine similarity", "Score the gallery\nReturn top K", "score"),
    ])
    label(ax, .65, 5.15, "Inference · Report path")
    chain(ax, .65, 3.72, 10.2, [
        ("Existing reports", "Findings and Impression", "input"),
        ("Frozen text encoder", "BiomedCLIP text tower", "frozen"),
        ("512-D report vectors", "Encode once and cache", "frozen"),
    ], height=1.12)
    center = image[-1][0] + image[-1][2]/2
    ax.plot([10.85, center], [4.28,4.28], color="#597a90", lw=1.25)
    arrow(ax, (center,4.28), (center,5.72))
    label(ax, .65, 3.13, "Training · Update W")
    chain(ax, .65, 1.22, 14.70, [
        ("TRAIN reference report", "Compare with eligible candidates", "input"),
        ("Semantics and 13 findings", "Reward matches, penalize reversals\nBuild a soft target", "input"),
        ("Cross-entropy", "Fit the candidate probabilities", "score"),
        ("Backpropagation", "Cosine-score gradients update W", "learned"),
    ], height=1.45)
    save(fig, "01_final_d.png")


def key_models():
    fig, ax = page("Four retrieval variants",
                   "All use BiomedCLIP image features. Ranking can use image–text cosine, report labels, or report graphs.",
                   "Each panel shows TEST clinical agreement and RadGraph ER F1. The targets were 50% and 35%.")
    layouts = [
        (.65,4.25,"Learned image similarity","48.27%  /  34.15%",[
            ("Two image views", "Concatenate 512-D vectors\nTRAIN PCA to 192-D", "frozen"),
            ("Learn study distance", "192→96 projection\nClinical and graph targets", "learned"),
            ("115 TRAIN neighbors", "Weight by distance\nVote for gallery reports", "score"),
        ]),
        (8.16,4.25,"Native region differences","46.96%  /  34.25%",[
            ("Image scales", "Padded view and four tiles\nKeep center crop", "frozen"),
            ("Means and differences", "Left–right and top–bottom\n192 + 112 dimensions", "input"),
            ("TRAIN voting", "304→96 metric\nVotes plus a small D score", "score"),
        ]),
        (.65,.93,"Shared clinical view space","47.47%  /  34.86%",[
            ("TRAIN supervision", "Views and reports\nClinical labels and graphs", "input"),
            ("Shared coordinates", "Whitening and SVD\n90 shared directions", "learned"),
            ("Average both views", "Find nearby studies\nUse them to vote", "score"),
        ]),
        (8.16,.93,"Local phrase matching","44.76%  /  34.71%",[
            ("Regions and phrases", "32 regions\nCandidate graph phrases", "frozen"),
            ("Train region matching", "Shared 64-D space\nPool supporting regions", "learned"),
            ("Score report match", "Graph and finding evidence\nPlus D cosine", "score"),
        ]),
    ]
    for x, y, title, results, nodes in layouts:
        ax.add_patch(FancyBboxPatch((x,y),7.19,2.99,boxstyle="round,pad=.025,rounding_size=.14",
                                   edgecolor=BORDER,facecolor="#ffffff",linewidth=1.0))
        ax.text(x+.21,y+2.74,title,fontsize=14.3,weight="bold",color=INK,va="top")
        chain(ax,x+.21,y+.82,6.77,nodes,height=1.38,gap=.27)
        ax.text(x+.23,y+.30,results,fontsize=12.8,weight="bold",color="#08695e")
    save(fig, "02_key_models.png")


def image_evidence():
    fig, ax = page("Evidence from images and candidate reports",
                   "Image features can match sentences, predict graph entities, or predict clinical findings.",
                   "Attention LoRA adds rank-8 updates to the query and value matrices in the final visual block.")
    rows = [
        ("Region–text match", [
            ("Regions and sentences", "Pool 16 regions per view", "frozen"),
            ("Find supporting regions", "Use cosine or a learned projection", "learned"),
            ("Aggregate report score", "Combine with the original D score", "score"),
        ]),
        ("Graph element prediction", [
            ("Global or local images", "Dual views or global and local features", "frozen"),
            ("Predict graph elements", "Ridge regression or a regional head", "learned"),
            ("Score candidate graphs", "Expected overlap with size adjustment", "score"),
        ]),
        ("Local graph phrases", [
            ("Regions and phrases", "Encode phrases with assertion status", "frozen"),
            ("Locate phrase evidence", "Optionally align anatomy and finding", "learned"),
            ("Combine evidence", "Add global cosine for ranking", "score"),
        ]),
        ("Clinical finding evidence", [
            ("Images, regions, or prompts", "Optionally use regional mean and SD", "frozen"),
            ("Predict 13 finding states", "Classify or calibrate with neighbor scores", "learned"),
            ("Reward agreement", "Compare with the candidates' labels", "score"),
        ]),
    ]
    for i, (title, nodes) in enumerate(rows):
        y = 5.84 - i * 1.60
        label(ax, .65, y+.61, title)
        chain(ax, 3.10, y, 12.25, nodes, height=1.19, gap=.42)
    save(fig, "03_image_evidence.png")


def neighbor_vote():
    fig, ax = page("Study voting · Find similar radiographs first",
                   "The neighbor bank contains TRAIN studies. Neighbors vote for reports in the candidate gallery.",
                   "Three-seed ensembles average similarities, finding probabilities, or logits as defined by each experiment.")
    label(ax,.65,7.19,"Training · Learn distances using paired reports")
    chain(ax,.65,5.57,14.70,[
        ("Two TRAIN studies", "Each has a paired report", "input"),
        ("Compare the reports", "Reward ER and preservation\nPenalize explicit reversals", "input"),
        ("Soft target for pairs", "Bring compatible studies closer", "score"),
        ("Train image projection", "Update with contrastive cross-entropy", "learned"),
    ])
    label(ax,.65,5.04,"Inference · Vote for reports")
    chain(ax,.65,3.34,14.70,[
        ("Two query views", "Frozen BiomedCLIP", "frozen"),
        ("Study distance space", "Learned image projection", "learned"),
        ("Find TRAIN neighbors", "Normalize scores into\nvoting weights", "input"),
        ("Score neighbor reports", "Compare candidate graphs\nand finding compatibility", "score"),
        ("Rank candidates", "Sum the votes\nReturn the first report", "score"),
    ])
    label(ax,.65,2.76,"Where variants change the process")
    for x,title,detail in [
        (.65,"Image features","View masking, native crops,\nor a shared view representation"),
        (5.61,"Study distance","Frozen neighbors, finding-specific\nmetrics, or Problems supervision"),
        (10.57,"Voting and objective","Kernel regression, or backpropagate\nthe report-ranking loss"),
    ]:
        panel(ax,x,1.22,4.78,1.13,title,detail)
    save(fig, "04_neighbor_vote.png")


def rank_and_choose():
    fig, ax = page("Candidate quality, filtering, and selection",
                   "These methods change how candidate scores are combined and used.",
                   "Fit on TRAIN references. At inference use the query image and candidate evidence.")
    methods = [
        ("Direct quality estimation", [
            ("Query and candidate", "Features for both modalities", "frozen"),
            ("Kernel ridge regression", "Fit graph and polarity agreement", "learned"),
            ("Combine scores", "Add D or predicted graph scores", "score"),
        ]),
        ("Clinical filtering", [
            ("Base score and evidence", "Graph, preservation, and conflict", "input"),
            ("Apply constraints", "Subtract popularity or require support", "score"),
            ("Rerank viable reports", "Favor stronger image evidence", "score"),
        ]),
        ("Learn candidate scores", [
            ("Out-of-fold candidates", "Existing scores and report labels", "input"),
            ("Small ranker", "Fit rank or five quality measures", "learned"),
            ("Choose the top report", "Combine graphs and both polarities", "score"),
        ]),
        ("Pairwise voting", [
            ("Propose candidates", "One per branch or two per source", "input"),
            ("Estimate utility or wins", "Ridge or pairwise logistic regression", "learned"),
            ("Select the report", "Highest utility or average win rate", "score"),
        ]),
    ]
    for i,(name,nodes) in enumerate(methods):
        y = 5.84-i*1.60
        label(ax,.65,y+.60,name)
        chain(ax,3.10,y,12.25,nodes,height=1.19,gap=.42)
    save(fig,"05_rank_and_choose.png")


def main():
    plt.rcParams.update({"font.family":font(),"axes.unicode_minus":False})
    OUT.mkdir(exist_ok=True)
    for render in (final_d,key_models,image_evidence,neighbor_vote,rank_and_choose):
        render()


if __name__ == "__main__":
    main()
