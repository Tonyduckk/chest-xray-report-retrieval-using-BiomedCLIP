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
    ax.text(.80,7.17,"TRAIN 影像输入与前向计算",va="center",fontsize=11.4,color=INK,weight="bold")
    rounded(ax,.55,.65,14.89,2.82,"#ffffff","#c8d8e7")
    ax.text(.80,3.23,"TRAIN 监督与参数拟合",va="center",fontsize=11.4,color=ORANGE,weight="bold")
    ax.text(.57,.33,"示例胸片来自 IU X-Ray TRAIN。橙色框标出训练或拟合位置。",fontsize=9.3,color=TEXT,va="center")
    ax.text(15.45,.33,result,fontsize=9.3,color=TEXT,va="center",ha="right")
    for img,y,label in zip(thumbnails,(5.92,4.41),("正位","侧位"),strict=True):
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
    fig,ax=frame("全图与局部影像提示","用肯定／否定提示定位影像证据，再学习 13 类发现的四种状态。",
                 "VAL · 临床一致性 49.48%  /  RadGraph ER F1 36.38%",thumbs)
    card(ax,2.48,5.02,2.75,1.36,"冻结图像编码器","同一 BiomedCLIP 编码两张图\n每视图保留全图和 16 个区域")
    card(ax,5.72,5.02,2.94,1.36,"全图与区域向量","全图进入分类分支\n区域进入 512→32→512 适配层","fit")
    card(ax,9.15,5.02,2.90,1.36,"匹配并汇总","区域和全图与提示比相似度\n结合全图分类信号","fit")
    card(ax,12.48,5.02,2.69,1.36,"13 类 × 4 状态","阳性、明确阴性\n未提及、不确定","output")
    card(ax,3.43,4.02,5.22,.86,"26 条提示向量 · 冻结 BiomedCLIP 文本编码")
    connect(ax,(5.23,5.69),(5.72,5.69))
    connect(ax,(8.66,5.69),(9.15,5.69))
    connect(ax,(12.05,5.69),(12.48,5.69))
    connect(ax,(8.65,4.45),(10.60,4.45),(10.60,5.02),color="#147467")
    training(ax,[
        ("TRAIN 原报告","Findings＋Impression\n与同一检查的胸片配对","target"),
        ("CheXbert 四状态标签","13 类发现的自动标签\n明确阳性与阴性单独标记","target"),
        ("训练损失","加权四分类交叉熵\n＋0.40×明确极性二元损失","fit"),
        ("反向传播","更新全图分类头、局部适配器\n以及提示证据融合权重","fit"),
    ])
    save(fig,"01_local_prompts.png")


def fusion(thumbs):
    fig,ax=frame("按发现校准概率融合","为每类发现分别校准阳性和明确阴性，学习局部提示与相似病例的混合权重。",
                 "VAL · 临床一致性 49.67%  /  RadGraph ER F1 36.34%",thumbs)
    card(ax,2.48,5.02,2.52,1.36,"TRAIN 胸片特征","局部提示模型与邻居模型\n各给出一组折外预测")
    card(ax,5.55,5.84,2.95,1.11,"局部提示模型","该发现的阳性／阴性概率")
    card(ax,5.55,4.36,2.95,1.11,"相似病例模型","按训练近邻的报告加权")
    card(ax,9.15,5.02,2.90,1.36,"学习混合权重","13 类 × 阳性／明确阴性\n每个状态各有 α ∈ [0, 1]","fit")
    card(ax,12.48,5.02,2.69,1.36,"融合后概率","α × 局部提示\n＋(1−α) × 病例邻居","output")
    connect(ax,(5.00,5.69),(5.26,5.69),(5.26,6.38),(5.55,6.38))
    connect(ax,(5.00,5.69),(5.26,5.69),(5.26,4.91),(5.55,4.91))
    connect(ax,(8.50,6.38),(8.81,6.38),(8.81,5.90),(9.15,5.90))
    connect(ax,(8.50,4.91),(8.81,4.91),(8.81,5.43),(9.15,5.43))
    connect(ax,(12.05,5.69),(12.48,5.69))
    training(ax,[
        ("TRAIN 按组分折","每个病例的两组预测均来自\n在其他折训练的模型","target"),
        ("CheXbert 监督","分别标记是否为阳性\n以及是否为明确阴性","target"),
        ("校准目标","二元负对数似然\n＋向全局混合权重收缩","fit"),
        ("一维有界优化","求出每个 α，共 26 个权重\n独立拟合后保存","fit"),
    ])
    save(fig,"02_probability_fusion.png")


def lora(thumbs):
    fig,ax=frame("微调末层注意力 LoRA","原 BiomedCLIP 提供视觉特征，梯度进入最后一个视觉 block 的 Query／Value 低秩支路。",
                 "VAL · 临床一致性 49.72%  /  RadGraph ER F1 36.14%",thumbs)
    card(ax,2.48,5.02,2.71,1.36,"冻结视觉前缀","正、侧位共用原 ViT-B/16\n读入最后一层前的 token")
    card(ax,5.68,5.02,3.21,1.36,"末层注意力＋LoRA","秩 8 的残差加到 Query／Value\n原注意力权重和 Key 冻结","fit")
    card(ax,9.34,5.02,2.71,1.36,"双图向量与共享头","每视图 512 维\n拼接后进入 160 维头","fit")
    card(ax,12.48,5.02,2.69,1.36,"两个预测头","13 类 × 4 状态\n180 个常见图谱元素","output")
    card(ax,4.62,4.02,6.25,.86,"原始冻结图像向量为向量保持项提供参照")
    connect(ax,(5.19,5.69),(5.68,5.69))
    connect(ax,(8.89,5.69),(9.34,5.69))
    connect(ax,(12.05,5.69),(12.48,5.69))
    training(ax,[
        ("TRAIN 原报告","同一次检查的报告全文\n供自动标签与图谱标注","target"),
        ("两套监督标注","CheXbert 13 类状态\nRadGraph 180 个图谱元素","target"),
        ("联合损失","加权临床 CE＋0.36×极性 BCE\n＋0.22×图谱 BCE\n＋0.20×原向量保持项","fit"),
        ("反向传播","更新 Q／V 的低秩矩阵\n以及共享层、发现头和图元素头","fit"),
    ])
    save(fig,"03_attention_lora.png")


def probe(thumbs):
    fig,ax=frame("全图与区域统计探针","用冻结特征的全图、局部均值和标准差拟合轻量的多输出核岭回归。",
                 "VAL · 临床一致性 53.23%  /  RadGraph ER F1 34.02%",thumbs)
    card(ax,2.48,5.02,2.71,1.36,"冻结图像编码器","正、侧位各 512 维全图向量\n每视图另有 4×4 区域")
    card(ax,5.66,5.02,3.18,1.36,"区域统计描述","每视图与 2×2 分区\n分别求区域向量均值、标准差")
    card(ax,9.29,5.02,2.76,1.36,"构造两类相似度核","全图核和区域核\n用 TRAIN 的中心与尺度混合")
    card(ax,12.48,5.02,2.69,1.36,"拟合后 26 个分数","13 类各输出\n阳性分、明确阴性分","output")
    card(ax,4.43,4.02,6.25,.86,"匹配对照仅用全图核；区域版加入局部统计")
    connect(ax,(5.19,5.69),(5.66,5.69))
    connect(ax,(8.84,5.69),(9.29,5.69))
    connect(ax,(12.05,5.69),(12.48,5.69))
    training(ax,[
        ("TRAIN 原报告","用报告自动标注发现状态\n每张胸片对应其检查报告","target"),
        ("26 个二元监督目标","每个发现分别标记\n是否阳性、是否明确阴性","target"),
        ("核岭回归目标","拟合 26 个目标的平方误差\n加上正则项 λ","fit"),
        ("直接解方程","$(K+\\lambda I)A=Y-\\bar{Y}$\n保存回归系数 A","fit"),
    ],prediction_x=11.24)
    save(fig,"04_regional_statistics_probe.png")


if __name__=="__main__":
    plt.rcParams.update({"font.family":font(),"axes.unicode_minus":False})
    OUT.mkdir(parents=True,exist_ok=True)
    thumbs=sample_views()
    for draw in (prompts,fusion,lora,probe):
        draw(thumbs)
