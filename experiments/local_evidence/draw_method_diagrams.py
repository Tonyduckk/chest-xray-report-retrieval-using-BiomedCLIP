"""Draw the diagrams used by METHODS_GUIDE.md."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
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
    native = Path("C:/Windows/Fonts/msyh.ttc")
    if native.exists():
        font_manager.fontManager.addfont(native)
        return font_manager.FontProperties(fname=native).get_name()
    for choice in ("Noto Sans CJK SC", "Microsoft YaHei", "SimHei"):
        if choice in font_manager.get_font_names():
            return choice
    raise RuntimeError("A simplified Chinese font is required")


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
    fig, ax = page("原 Final D · 从两张胸片检索报告",
                   "蓝色是冻结编码器与特征，绿色是训练的参数，橙色是评分或输出。",
                   "主要评估比较首位报告与参考报告。候选的报告标签和图谱可预先索引。")
    label(ax, .65, 7.20, "推理 · 图像路径")
    image = chain(ax, .65, 5.72, 14.70, [
        ("正位＋侧位胸片", "同一次检查的两张图", "input"),
        ("冻结 BiomedCLIP", "两视图分别编码\n共用同一个编码器", "frozen"),
        ("两个 512 维向量", "50:50 平均并归一化", "frozen"),
        ("线性投影 W", "512×512，无偏置\n输出归一化", "learned"),
        ("余弦相似度", "给全库候选打分\n返回 Top-K", "score"),
    ])
    label(ax, .65, 5.15, "推理 · 候选报告路径")
    chain(ax, .65, 3.72, 10.2, [
        ("图库已有报告", "Findings 和 Impression", "input"),
        ("冻结文本编码器", "BiomedCLIP 文本端", "frozen"),
        ("512 维报告向量", "一次编码，可离线缓存", "frozen"),
    ], height=1.12)
    center = image[-1][0] + image[-1][2]/2
    ax.plot([10.85, center], [4.28,4.28], color="#597a90", lw=1.25)
    arrow(ax, (center,4.28), (center,5.72))
    label(ax, .65, 3.13, "训练 · 只更新 W")
    chain(ax, .65, 1.22, 14.70, [
        ("TRAIN 参考报告", "比较参考和多份候选", "input"),
        ("语义＋13 类发现", "匹配加分，反转扣分\n构成软目标分布", "input"),
        ("分布交叉熵", "拟合模型的候选概率", "score"),
        ("反向传播", "梯度经相似度更新 W", "learned"),
    ], height=1.45)
    save(fig, "01_final_d.png")


def key_models():
    fig, ax = page("四个关键版本 · 各自改了哪里",
                   "都用 BiomedCLIP 编码胸片。候选得分可以来自图文余弦、报告标签或图谱。数字来自同一历史 TEST。",
                   "每栏底部依次为临床一致性、RadGraph ER F1。临床目标 50%，图谱目标 35%。")
    layouts = [
        (.65,4.25,"学习胸片间相似度","48.27%  /  34.15%",[
            ("正位＋侧位", "两个 512 维拼接\nTRAIN PCA 到 192", "frozen"),
            ("学习病例距离", "192 → 96 线性层\n报告临床＋图谱监督", "learned"),
            ("115 例训练邻居", "按距离加权\n邻居报告票选候选", "score"),
        ]),
        (8.16,4.25,"原图局部差值","46.96%  /  34.25%",[
            ("原图多范围", "补边全图＋重叠四块\n保留原中心向量", "frozen"),
            ("局部平均与差值", "左右、上下差异\n192＋112 维拼接", "input"),
            ("训练病例投票", "304 → 96 维距离\n邻居票加少量 D 分", "score"),
        ]),
        (.65,.93,"双视图临床共享表示","47.47%  /  34.86%",[
            ("TRAIN 监督", "正侧位、报告向量\n临床标签和图谱", "input"),
            ("学习共享坐标", "白化＋SVD\n得到 90 维共享方向", "learned"),
            ("双图投影后平均", "共享特征 → 病例距离\n相似病例投票", "score"),
        ]),
        (8.16,.93,"局部短语匹配","44.76%  /  34.71%",[
            ("图像区域与短语", "32 个区域\n候选图谱短语", "frozen"),
            ("训练区域匹配", "投影到共同 64 维\n累计对每项的支持", "learned"),
            ("预测报告匹配", "图谱证据＋临床\n加 D 余弦分数", "score"),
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
    fig, ax = page("直接从图像与候选报告提取证据",
                   "同样的胸片编码可以拿来比较句子、预测图谱实体，或者预测临床发现。",
                   "末层注意力 LoRA 例外：只在最终视觉 block 的 Query 和 Value 加秩 8 更新。")
    rows = [
        ("区域–句子匹配", [
            ("区域与报告句子", "正位、侧位各池化 16 区域", "frozen"),
            ("为每句找支持区域", "直接相似度或训练低秩投影", "learned"),
            ("汇总为报告分数", "与原 D 的候选分数组合", "score"),
        ]),
        ("图元素预测", [
            ("全部胸片或局部块", "双图向量，或全图＋区域", "frozen"),
            ("估计元素及图谱大小", "岭回归或区域分类头", "learned"),
            ("匹配候选图谱", "预计元素交集与图谱大小校正", "score"),
        ]),
        ("局部图谱短语", [
            ("区域与带极性的短语", "文本端编码实体词组", "frozen"),
            ("区域寻找短语证据", "可额外约束解剖短语同区", "learned"),
            ("图谱与临床相容性", "加全图分数，按候选排名", "score"),
        ]),
        ("临床发现证据", [
            ("全图、区域或肯否提示", "另试区域均值和标准差", "frozen"),
            ("为 13 类发现估计状态", "加权分类，或与邻居概率校准", "learned"),
            ("奖励保留，惩罚反转", "与候选的自动标签比较", "score"),
        ]),
    ]
    for i, (title, nodes) in enumerate(rows):
        y = 5.84 - i * 1.60
        label(ax, .65, y+.61, title)
        chain(ax, 3.10, y, 12.25, nodes, height=1.19, gap=.42)
    save(fig, "03_image_evidence.png")


def neighbor_vote():
    fig, ax = page("病例投票 · 先找相似胸片，再比较报告",
                   "邻居库中的是 TRAIN 病例。返回的仍是候选图库中的一份报告。",
                   "三种子集成在代码中可以平均相似度、预测概率或 logits，具体位置由对应实验固定。")
    label(ax,.65,7.19,"训练 · 用报告监督两例胸片之间的距离")
    chain(ax,.65,5.57,14.70,[
        ("两例 TRAIN 胸片", "各自对应一份报告", "input"),
        ("比较两份训练报告", "ER 重合、保留阳性\n显式反转扣分", "input"),
        ("病例对的软目标", "希望同类证据靠得更近", "score"),
        ("训练影像投影", "对比交叉熵更新权重", "learned"),
    ])
    label(ax,.65,5.04,"推理 · 给候选报告投票")
    chain(ax,.65,3.34,14.70,[
        ("查询双图", "冻结 BiomedCLIP", "frozen"),
        ("病例距离空间", "已学习的影像投影", "learned"),
        ("相似 TRAIN 病例", "取近邻并将分数\n归一为投票权重", "input"),
        ("近邻报告参与投票", "逐一比较候选的\n图谱和临床相容性", "score"),
        ("候选排名", "累加每份候选得票\n返回首位", "score"),
    ])
    label(ax,.65,2.76,"实验改动落在流程的不同位置")
    for x,title,detail in [
        (.65,"改影像输入","单视图掩码、原图裁剪、正侧位共享表示"),
        (5.61,"改病例距离","冻结近邻、按发现度量、Problems 辅助监督"),
        (10.57,"改投票或训练目标","核回归传播、让报告排序反传到影像投影"),
    ]:
        panel(ax,x,1.22,4.78,1.13,title,detail)
    save(fig, "04_neighbor_vote.png")


def rank_and_choose():
    fig, ax = page("候选质量、临床筛选与最终选择",
                   "这些方法的差异主要发生在有候选分数之后。",
                   "训练选择器时可读取 TRAIN 参考报告，预测时使用图像和候选报告的证据。")
    methods = [
        ("直接估计", [
            ("图像与候选报告", "各有一组相似度特征", "frozen"),
            ("核岭回归", "直接拟合图谱、阳性、阴性质量", "learned"),
            ("组合成评分", "可叠加原 D 或图元素预测", "score"),
        ]),
        ("约束和校准", [
            ("基础分和预计证据", "候选图谱、临床保留和冲突", "input"),
            ("背景或临床约束", "扣除普遍优势，或设临床门槛", "score"),
            ("重排可用候选", "保留当前图像支持更强的结果", "score"),
        ]),
        ("学习候选分数", [
            ("TRAIN 折外候选", "多个已有评分和报告标签", "input"),
            ("小排序网络", "学排序概率，或估计五项质量", "learned"),
            ("从候选中取最高", "图谱、保留与反转共同决定", "score"),
        ]),
        ("分支与两两比较", [
            ("各分支提出候选", "四分支各一份，或六来源各两份", "input"),
            ("学分支效用或胜率", "多输出岭回归／两两逻辑回归", "learned"),
            ("选择最后一份", "选效用最高分支或平均胜率最高", "score"),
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
