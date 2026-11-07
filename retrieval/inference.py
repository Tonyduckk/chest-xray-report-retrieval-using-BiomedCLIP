"""输入一张新胸片，从已有 train 报告库取回相似报告；不生成新报告。"""

import numpy as np
import torch

from .features import encode_images, load_features, normalize_rows
from .models.biomedclip import load_adapter, load_encoder
from .utils import device


@torch.no_grad()
def retrieve(cfg, image_path, *, lateral_path=None, use_adapter=True):
    """
    Retrieve existing reports for a new chest image using the train gallery.

    Args:
    - cfg: Config specifying cached train reports, the selected model/run,
      the number of results in top_k, and output paths.
    - image_path: Path to an image readable by Pillow; no reference report
      is required for the query.
    - use_adapter: Whether to apply the saved image adapter. False uses
      the frozen BiomedCLIP baseline.
    - lateral_path: Same-study lateral image, required exactly when view='dual'.

    Returns:
    - A pandas DataFrame with rank, uid, report, and cosine_similarity columns,
      ordered by descending similarity, with at most cfg.top_k rows.

    Notes:
    - Saves the table as new_image_retrieval.csv under cfg.run_dir.
    - Returns historical report text; it does not generate a new report.
    """
    if cfg.view not in ("frontal", "lateral", "dual") or ((cfg.view == "dual") != (lateral_path is not None)):
        raise ValueError("Dual-view inference requires a same-study lateral image; frontal inference uses one image")
    gallery = load_features(cfg, "train")
    adapter = load_adapter(cfg, gallery.signature) if use_adapter else None
    model, preprocess, _, _, _ = load_encoder(cfg, revision=gallery.metadata["resolved_revision"])
    paths = [image_path] if lateral_path is None else [image_path, lateral_path]
    vectors = encode_images(paths, model, preprocess, batch_size=1)
    image = (vectors if cfg.view in ("frontal", "lateral") else
             normalize_rows(cfg.fusion_alpha * vectors[:1] + (1 - cfg.fusion_alpha) * vectors[1:2]))
    if adapter is not None:
        image = adapter(torch.from_numpy(image).to(device())).cpu().numpy()
    scores = gallery.texts @ image[0]
    permutation = np.random.default_rng(cfg.gallery_seed).permutation(len(scores))
    order = permutation[np.argsort(-scores[permutation], kind="stable")][:cfg.top_k]
    table = gallery.rows.iloc[order][["uid", "report"]].reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    table["cosine_similarity"] = scores[order]
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.run_dir / "new_image_retrieval.csv", index=False)
    return table
