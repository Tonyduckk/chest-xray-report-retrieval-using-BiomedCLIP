"""Render the four TRAIN workflows using the Final D diagram's layout."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image, ImageOps

from draw_method_diagrams import font


HERE = Path(__file__).resolve().parent
OUT = HERE / "method_diagrams" / "training"
MANIFEST = HERE.parents[1] / "outputs/dual_view_retrieval/manifest.csv"
INK, TEXT, EDGE = "#11283f", "#3b5873", "#a7bfd3"
GROUND, BLUE_BAND, ORANGE = "#f3f7fc", "#e7eff7", "#8b3e14"
PALETTE = {
    "frozen": ("#ffffff", EDGE, INK),
    "fit": ("#fff0e2", "#ca8b51", ORANGE),
    "target": ("#eaf6f1", "#91bcb2", "#05655c"),
    "output": ("#153856", "#153856", "#ffffff"),
}


def sample_views():
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        row = next(row for row in csv.DictReader(stream) if row["split"] == "train")
    images = []
    for k in ("frontal_path", "lateral_path"):
        with Image.open(row[k]) as raw:
            images.append(ImageOps.pad(raw.convert("L"), (180, 196), color=0).copy())
    return images


def rounded(ax, x, y, w, h, face, edge, radius=.15):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0.025,rounding_size={radius}",
                                facecolor=face,edgecolor=edge,linewidth=1.15))


def card(ax, x, y, w, h, title, detail="", kind="frozen"):
    fill, edge, headline = PALETTE[kind]
    rounded(ax,x,y,w,h,fill,edge)
    if not detail:
        ax.text(x+w/2,y+h/2,title,ha="center",va="center",fontsize=11.4,weight="bold",color=headline)
        return
    ax.text(x+w/2,y+h-.19,title,ha="center",va="top",fontsize=12.1,weight="bold",color=headline)
    ax.text(x+w/2,y+h-.53,detail,ha="center",va="top",fontsize=9.7,linespacing=1.20,
            color="#e3eff9" if kind=="output" else TEXT)


def connect(ax, *points, color="#50738d", dashed=False):
    for a,b in zip(points[:-2],points[1:-1]):
        ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=1.47,ls="--" if dashed else "-",zorder=3)
    ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle="-|>",mutation_scale=14,
                                linewidth=1.47,shrinkA=0,shrinkB=5,color=color,
                                linestyle="--" if dashed else "-",zorder=4))


def frame(title, subtitle, result, thumbnails):
    fig = plt.figure(figsize=(16,9),facecolor=GROUND)
    ax = fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,16),ylim=(0,9))
    ax.axis("off")
    ax.text(.53,8.61,title,va="top",fontsize=25,weight="bold",color=INK)
    ax.text(.57,8.04,subtitle,va="top",fontsize=11.7,color=TEXT)
    ax.plot([.55,15.45],[7.67,7.67],color="#c8d8e7",lw=1.2)
    rounded(ax,.55,3.75,14.89,3.68,BLUE_BAND,BLUE_BAND)
    ax.text(.80,7.17,"TRAIN image inputs and forward pass",va="center",fontsize=11.4,color=INK,weight="bold")
    rounded(ax,.55,.65,14.89,2.82,"#ffffff","#c8d8e7")
    ax.text(.80,3.23,"TRAIN supervision and parameter fitting",va="center",fontsize=11.4,color=ORANGE,weight="bold")
    ax.text(.57,.33,"Example radiographs: IU X-Ray TRAIN. Orange marks fitted components.",fontsize=9.3,color=TEXT,va="center")
    ax.text(15.45,.33,result,fontsize=9.3,color=TEXT,va="center",ha="right")
    for img,y,label in zip(thumbnails,(5.92,4.41),("Frontal","Lateral"),strict=True):
        ax.imshow(img,cmap="gray",extent=(.94,1.92,y,y+1.04),aspect="auto",zorder=2)
        ax.text(1.43,y-.12,label,ha="center",va="center",fontsize=9.5,color=INK,weight="bold")
    ax.plot([1.96,2.20,2.20,1.96],[6.44,6.44,4.93,4.93],color="#50738d",lw=1.47)
    connect(ax,(2.20,5.69),(2.48,5.69))
    return fig,ax


def training(ax, labels, *, prediction_x=13.55, prediction_y=5.02):
    starts = (.82,4.24,7.99,11.78)
    widths = (3.00,3.33,3.34,3.36)
    for x,w,(title,body,kind) in zip(starts,widths,labels,strict=True):
        card(ax,x,1.01,w,1.80,title,body,kind)
    for x,w,after in zip(starts[:-1],widths[:-1],starts[1:],strict=True):
        connect(ax,(x+w,1.91),(after,1.91),color=ORANGE)
    end = 9.65
    connect(ax,(prediction_x,prediction_y),(prediction_x,3.55),(end,3.55),(end,2.81),color=ORANGE,dashed=True)


def save(fig, name):
    fig.savefig(OUT/name,dpi=160,facecolor=GROUND)
    plt.close(fig)


def prompts(thumbs):
    fig,ax=frame("Global and local image prompts","Match positive and negative prompts to image evidence and predict four states for 13 findings.",
                 "VAL · Clinical agreement 49.48%  /  RadGraph ER F1 36.38%",thumbs)
    card(ax,2.48,5.02,2.75,1.36,"Frozen image encoder","Shared BiomedCLIP\nGlobal and 16 regions per view")
    card(ax,5.72,5.02,2.94,1.36,"Global and regional vectors","Global classification branch\n512→32→512 region adapter","fit")
    card(ax,9.15,5.02,2.90,1.36,"Match and pool evidence","Score image prompts\nand combine global logits","fit")
    card(ax,12.48,5.02,2.69,1.36,"13 findings × 4 states","Positive, explicit negative,\nblank, uncertain","output")
    card(ax,3.43,4.02,5.22,.86,"26 frozen BiomedCLIP text prompt vectors")
    connect(ax,(5.23,5.69),(5.72,5.69))
    connect(ax,(8.66,5.69),(9.15,5.69))
    connect(ax,(12.05,5.69),(12.48,5.69))
    connect(ax,(8.65,4.45),(10.60,4.45),(10.60,5.02),color="#147467")
    training(ax,[
        ("TRAIN reference reports","Findings and Impression\nPaired to the same study","target"),
        ("CheXbert labels","Four states for each finding\nwith separate polarities","target"),
        ("Training loss","Weighted four-class CE\n+ 0.40 × polarity BCE","fit"),
        ("Backpropagation","Update the global head, region\nadapter, and prompt weights","fit"),
    ])
    save(fig,"01_local_prompts.png")


def fusion(thumbs):
    fig,ax=frame("Calibrated finding probability fusion","Learn a different blend of local and neighbor predictions for each finding and polarity.",
                 "VAL · Clinical agreement 49.67%  /  RadGraph ER F1 36.34%",thumbs)
    card(ax,2.48,5.02,2.52,1.36,"TRAIN image features","Local prompts and neighbors\nprovide out-of-fold predictions")
    card(ax,5.55,5.84,2.95,1.11,"Local prompt model","Positive and negative scores")
    card(ax,5.55,4.36,2.95,1.11,"Similar-study model","Weight nearby TRAIN reports")
    card(ax,9.15,5.02,2.90,1.36,"Fit mixing weights","13 findings × two polarities\nα ∈ [0, 1] per output","fit")
    card(ax,12.48,5.02,2.69,1.36,"Blended probability","α × local prompts\n+ (1−α) × study neighbors","output")
    connect(ax,(5.00,5.69),(5.26,5.69),(5.26,6.38),(5.55,6.38))
    connect(ax,(5.00,5.69),(5.26,5.69),(5.26,4.91),(5.55,4.91))
    connect(ax,(8.50,6.38),(8.81,6.38),(8.81,5.90),(9.15,5.90))
    connect(ax,(8.50,4.91),(8.81,4.91),(8.81,5.43),(9.15,5.43))
    connect(ax,(12.05,5.69),(12.48,5.69))
    training(ax,[
        ("Grouped TRAIN folds","Both predictions for each case\ncome from other training folds","target"),
        ("CheXbert supervision","Positive and explicit negative\nare separate targets","target"),
        ("Calibration objective","Binary negative log-likelihood\nwith shrinkage to a global blend","fit"),
        ("Bounded optimization","Fit 26 separate scalar α values\nand save the coefficients","fit"),
    ])
    save(fig,"02_probability_fusion.png")


def lora(thumbs):
    fig,ax=frame("LoRA on final visual attention","Update rank-8 query and value branches in the final BiomedCLIP visual block.",
                 "VAL · Clinical agreement 49.72%  /  RadGraph ER F1 36.14%",thumbs)
    card(ax,2.48,5.02,2.71,1.36,"Frozen visual prefix","Shared ViT-B/16\nTokens before the final block")
    card(ax,5.68,5.02,3.21,1.36,"Final attention with LoRA","Rank-8 residual for Q and V\nFrozen base attention and K","fit")
    card(ax,9.34,5.02,2.71,1.36,"Dual views and shared head","512-D per view\nConcatenate, then map to 160-D","fit")
    card(ax,12.48,5.02,2.69,1.36,"Two prediction heads","13 findings × 4 states\n180 common graph elements","output")
    card(ax,4.62,4.02,6.25,.86,"Use original frozen embeddings for the preservation loss")
    connect(ax,(5.19,5.69),(5.68,5.69))
    connect(ax,(8.89,5.69),(9.34,5.69))
    connect(ax,(12.05,5.69),(12.48,5.69))
    training(ax,[
        ("TRAIN reference reports","Use full reports for findings\nand graph annotations","target"),
        ("Two label sources","13 CheXbert findings\n180 RadGraph elements","target"),
        ("Combined loss","Finding CE + 0.36 × polarity BCE\n+ 0.22 × graph BCE\n+ 0.20 × preservation","fit"),
        ("Backpropagation","Update Q/V LoRA, shared layer,\nfinding head, and graph head","fit"),
    ])
    save(fig,"03_attention_lora.png")


def probe(thumbs):
    fig,ax=frame("Global and regional statistics probe","Fit a multi-output kernel ridge regressor on frozen global and regional features.",
                 "VAL · Clinical agreement 53.23%  /  RadGraph ER F1 34.02%",thumbs)
    card(ax,2.48,5.02,2.71,1.36,"Frozen image encoder","512-D global vector per view\nplus a 4 × 4 region grid")
    card(ax,5.66,5.02,3.18,1.36,"Regional statistics","Compute feature mean and SD\nper view and each quadrant")
    card(ax,9.29,5.02,2.76,1.36,"Global and regional kernels","Blend using TRAIN centering\nand scale")
    card(ax,12.48,5.02,2.69,1.36,"26 fitted scores","Positive and explicit-negative\nscores for each of 13 findings","output")
    card(ax,4.43,4.02,6.25,.86,"Global-only control and global plus regional statistics")
    connect(ax,(5.19,5.69),(5.66,5.69))
    connect(ax,(8.84,5.69),(9.29,5.69))
    connect(ax,(12.05,5.69),(12.48,5.69))
    training(ax,[
        ("TRAIN reference reports","Derive finding states from\nthe paired report for each study","target"),
        ("26 binary targets","Positive and explicit negative\nare separate target columns","target"),
        ("Kernel ridge objective","Fit 26 squared-error targets\nwith regularization λ","fit"),
        ("Solve directly","$(K+\\lambda I)A=Y-\\bar{Y}$\nSave regression coefficients A","fit"),
    ],prediction_x=11.24)
    save(fig,"04_regional_statistics_probe.png")


if __name__=="__main__":
    plt.rcParams.update({"font.family":font(),"axes.unicode_minus":False})
    OUT.mkdir(parents=True,exist_ok=True)
    thumbs=sample_views()
    for draw in (prompts,fusion,lora,probe):
        draw(thumbs)
