"""Proposal 的定性分析：查看 top-K 报告，绘制相似度目标的 ViT Grad-CAM。"""

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .models.biomedclip import load_adapter, load_encoder
from .utils import device


# 显示输入胸片、原报告及检索结果；query_index 选择固定案例，不只挑成功案例。
def show_case(cfg, evaluation, method="adapter", query_index=0):
    """
    Display a query image and print its reference and top-K retrieved reports.

    Args:
    - cfg: Config specifying the number of reports to display in top_k.
    - evaluation: Dictionary returned by evaluate for the selected split.
    - method: Method name present in evaluation["methods"].
    - query_index: Zero-based row index in evaluation["features"].rows.

    Returns:
    - None. Shows the image and paired rank, and prints the report texts.
    """
    rows = evaluation["features"].rows
    result = evaluation["methods"][method]
    query = rows.iloc[query_index]
    with Image.open(query.image_path) as image:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(image.convert("L"), cmap="gray")
        ax.set_title(f"Query {query.uid}; paired rank {result['ranks'][query_index]}")
        ax.axis("off")
        plt.show()
        plt.close(fig)
    print("Reference:", query.report)
    for rank, index in enumerate(result["order"][query_index, :cfg.top_k], 1):
        print(f"\nTop {rank} | UID {rows.iloc[index].uid}\n{rows.iloc[index].report}")


# 对指定检索报告的 cosine similarity 求梯度；不是针对分类器类别的热图。
# 编码器仍冻结，只对输入开梯度。没有定位标注时，热图仅供检查，不能证明病灶定位正确。
def gradcam(cfg, evaluation, method="adapter", query_index=0):
    """
    Visualize image similarity to its top-1 retrieved report with ViT Grad-CAM.

    Args:
    - cfg: Config containing model/checkpoint paths and output settings.
    - evaluation: Dictionary returned by evaluate for the selected split.
    - method: "frozen" or "adapter", present in the evaluation results.
    - query_index: Zero-based index of the image query to explain.

    Returns:
    - A pathlib.Path to the saved figure showing the preprocessed image and
      heatmap overlay. The figure is also displayed.

    Notes:
    - Targets image-report cosine similarity at the last ViT block's norm1.
    - Enables input gradients without updating model parameters.
    - The heatmap is exploratory and does not establish lesion localization.
    """
    if method not in ("frozen", "adapter"):
        raise ValueError("Grad-CAM requires frozen or adapter scores")
    features = evaluation["features"]
    candidate = evaluation["methods"][method]["order"][query_index, 0]
    adapter = load_adapter(cfg, features.signature) if method == "adapter" else None
    model, preprocess, _, _, specification = load_encoder(cfg, revision=features.metadata["resolved_revision"])
    with Image.open(features.rows.iloc[query_index].image_path) as image:
        tensor = preprocess(image.convert("RGB")).unsqueeze(0).to(device()).requires_grad_(True)
    captured = {}

    def capture(module, inputs, output):
        captured["tokens"] = output
        output.retain_grad()

    # ViT 的最终 norm1 保留 CLS 与 patch 的交互路径，patch gradients 可用于定位。
    handle = model.visual.trunk.blocks[-1].norm1.register_forward_hook(capture)
    try:
        with torch.enable_grad():
            vector = F.normalize(model.encode_image(tensor).float(), dim=-1)
            if adapter is not None:
                vector = adapter(vector)
            text = torch.from_numpy(features.texts[candidate]).to(device())
            (vector * text).sum().backward()
        tokens = captured["tokens"]
        grid = tuple(model.visual.trunk.patch_embed.grid_size)
        patches = int(np.prod(grid))
        activation = tokens[0, -patches:, :].detach()
        gradients = tokens.grad[0, -patches:, :].detach()
        cam = F.relu((activation * gradients.mean(dim=0)).sum(dim=-1)).reshape(1, 1, *grid)
        cam = F.interpolate(cam, size=tensor.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    finally:
        handle.remove()
    preprocessing = specification["preprocess_cfg"]
    display = tensor.detach().cpu()[0].permute(1, 2, 0).numpy()
    display = np.clip(display * np.asarray(preprocessing["std"]) + np.asarray(preprocessing["mean"]), 0, 1)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(display)
    axes[1].imshow(display)
    axes[1].imshow(cam, cmap="jet", alpha=0.4, vmin=0, vmax=1)
    for axis in axes:
        axis.axis("off")
    fig.suptitle(f"{method}: similarity to report {features.rows.iloc[candidate].uid}")
    fig.tight_layout()
    path = cfg.run_dir / evaluation["split"] / f"{method}_gradcam_{features.rows.iloc[query_index].uid}.png"
    fig.savefig(path, dpi=160)
    plt.show()
    plt.close(fig)
    return path
