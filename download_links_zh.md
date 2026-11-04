# 專題下載清單：依任務選擇

核對日期：2026-11-03。對應目前方案：IU X-Ray → frozen BiomedCLIP 檢索 → 訓練影像線性層。以下提供入口與用途，本次沒有替你下載資料或權重，也尚未測試完整安裝組合。

現在先準備 IU 資料、執行環境與 BiomedCLIP。訓練線性層沿用同一批資料與特徵；CheXbert 等主線完成後再處理。

1. **任務：取得胸片與配對報告。必需。**

   下載入口：[Kaggle — Chest X-rays (Indiana University)](https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university)。用瀏覽器登入後，查看資料說明與檔案，再使用 Download 取得資料。這是 IU／Open-i 的第三方整理版，要記錄版本與來源。

   下載後核對是否有以下內容，實際名稱與數量以該版本為準：

   | 內容 | 用途 |
   |---|---|
   | PNG 胸片資料夾 | 影像 encoder 的輸入 |
   | `indiana_reports.csv` | uid 與 Findings、Impression 等報告區段 |
   | `indiana_projections.csv` | uid、影像檔名與 frontal／lateral 視角資訊 |

   這兩個 CSV 的結構也見於 [使用該整理版的研究說明](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2025.1606238/full)。本次工具無法讀取 Kaggle 的完整檔案清單，沒有驗證壓縮檔；下載後先核對檔案及 UID 對應。

   原始來源：[NLM Open-i](https://openi.nlm.nih.gov/)；資料背景：[IU 原始收集論文](https://academic.oup.com/jamia/article-pdf/23/2/304/34147537/ocv080.pdf)。Open-i 舊入口先前未能可靠返回下載內容，現在先用上述整理版。

   建議把下載壓縮檔與解壓後的原始資料放在本機 `D:\UST\2026Fall\COMP4471\project\data\raw\`，保留原檔。原始資料不加入 GitHub。

2. **任務：建立執行環境。本機與 Colab 選一條即可。**

   本機方案的入口：

   | 項目 | 連結 | 怎樣選 |
   |---|---|---|
   | Miniconda | [Windows x86-64 安裝程式](https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe)；[官方下載目錄](https://repo.anaconda.com/miniconda/) | 一般 Intel／AMD Windows 桌機選 x86-64；已能管理獨立 Python 環境就不用重裝 |
   | NVIDIA 顯卡驅動 | [官方驅動入口](https://www.nvidia.com/en-us/drivers/) | 本機需要時更新，選 GeForce RTX 5060 與實際 Windows 版本 |
   | PyTorch＋torchvision | [官方安裝選擇器](https://pytorch.org/get-started/locally/) | Windows、Pip、Python、支援顯卡的 CUDA build |

   安裝 Miniconda 後，建議另建 Python 3.11 的專題環境；不把安裝器 base 環境的 Python 版本直接當作專題版本。5060 屬於 Blackwell，需使用支援它的 PyTorch CUDA build；PyTorch 官方從 2.7／CUDA 12.8 開始加入 Blackwell 支援，實際組合依目前官方安裝選擇器確認。[官方說明](https://pytorch.org/blog/pytorch-2-7/)

   上述 Python 套件以套件管理工具安裝，不需要逐一下載原始碼 ZIP。先確認模型 forward 及一次小型 backward 能成功，再保存版本紀錄。

   Colab 替代入口：[Google Colab](https://colab.research.google.com/)。使用雲端環境時，不需為 Colab 安裝本機顯卡驅動或 Miniconda，但仍要在 Colab 安裝缺少的套件、取得資料與權重，並保存輸出。

3. **任務：載入模型、擷取影像與文字向量。必需。**

   模型固定為 `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`。

   | 項目 | 連結 | 用途 |
   |---|---|---|
   | 官方模型卡 | [BiomedCLIP 模型與載入說明](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) | 選對 checkpoint、了解前處理與使用方式 |
   | 模型檔案總表 | [Files and versions](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/tree/main) | 查看權重、配置、tokenizer 與範例 |
   | 權重檔 | [open_clip_pytorch_model.bin](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/blob/main/open_clip_pytorch_model.bin) | 已配對訓練的影像與文字模型權重；頁面有下載按鈕，約 784 MB |
   | 配置檔 | [open_clip_config.json](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/blob/main/open_clip_config.json) | 模型結構與前處理設定 |
   | 官方範例 Notebook | [biomed_clip_example.ipynb](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/blob/main/biomed_clip_example.ipynb) | 學習官方載入與推論流程；不是現成 IU 檢索專題 |
   | 載入套件 OpenCLIP | [官方 repository](https://github.com/mlfoundations/open_clip)；[安裝套件頁](https://pypi.org/project/open_clip_torch/) | 載入模型、影像 transform 與 tokenizer |

   最容易的方式是依模型卡使用 OpenCLIP 從 Hugging Face 載入，讓工具取得必要檔案。通常不必事先手動下載權重。權重頁與配置頁是手動下載的入口；若要離線執行，還需確保相關 tokenizer、文字模型配置及依賴都已快取，不能只保存一個 `.bin` 就假設完整。

   BiomedCLIP 本身已經包含配對的影像與文字 encoder，這條主線不另行選用 CXR-BERT、DenseNet 或 Swin 權重。

   其他功能套件依需求安裝：pandas 讀 CSV、NumPy 處理向量、Pillow 讀影像、Matplotlib 畫結果；OpenCLIP 相關的 transformers／timm 按相容依賴安裝。它們是程式庫，與資料集、模型權重不同。記錄成功的版本，不把所有套件獨立更新到最新版後就假設相容。

4. **任務：訓練影像端線性層。沒有新增的資料或權重下載。**

   沿用 IU 的 train split、BiomedCLIP 快取特徵與 PyTorch。512→512 的 W 是你建立並訓練的參數，採 identity 初始化，不存在需要另外下載的「答案權重」。訓練後保存自己的 checkpoint。

   正例、in-batch negatives 與 loss 的說明，見 [Milestone 七天計畫](milestone_7day_plan_zh.md)。train／validation／test 清單由你按 group 建立並保存，本方案不下載來路不明的預切分檔案。

5. **任務：Recall@K、median rank 與案例分析。沒有額外模型下載。**

   使用既有相似度分數、固定 gallery、原配對 UID 計算排名指標。這些是評估運算，不是另一個神經網路。錯誤分析也使用同一批影像、報告與排名；畫圖使用前述工具即可。

6. **任務：CheXbert 文字病徵一致性評估。選做。**

   這一階段需要額外的程式和預訓練 checkpoint：

   - 程式與說明：[Stanford CheXbert 官方 repository](https://github.com/stanfordmlgroup/CheXbert)。
   - 權重：[README 所列 Stanford Box 下載入口](https://stanfordmedicine.box.com/s/c3stck6w6dol3h36grdc97xoydzxd7w9)。
   - 方法背景：[CheXbert 論文](https://aclanthology.org/2020.emnlp-main.117/)。

   Box 連結可從官方 README 的 Checkpoint download 核對；本次工具無法完成 Box 存取，沒有驗證權重下載成功。若瀏覽器也無法開啟，回官方 README 查現行入口。

   CheXbert 比較的是 query 的參考報告與檢索報告的自動文字標籤，不直接替胸片產生真實診斷。官方開源 checkpoint 與論文使用的訓練資料也有差別，實驗記錄需標明。這些資訊見官方 README。

   先完成排名基準再做此項；依賴衝突時使用獨立環境，不任意改動已能運作的主模型環境。

7. **任務：文獻與 Milestone 報告。**

   | 材料 | 下載／閱讀入口 | 本次用途 |
   |---|---|---|
   | CLIP | [論文頁](https://proceedings.mlr.press/v139/radford21a.html)；[PDF](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf) | 理解雙編碼器、對比學習與 batch 內負例 |
   | BiomedCLIP | [論文頁](https://arxiv.org/abs/2303.00915)；[PDF](https://arxiv.org/pdf/2303.00915) | 目前模型的資料來源與方法背景 |
   | IU 資料集 | [原始研究 PDF](https://academic.oup.com/jamia/article-pdf/23/2/304/34147537/ocv080.pdf) | study／patient 關係與資料收集背景 |
   | Milestone 模板 | [你提供的 CVPR 2022 Overleaf 模板](https://www.overleaf.com/latex/templates/cvpr2022-official-latex-template/bphmxkmtqzjh) | 撰寫課程要求的 2–3 頁報告 |

   論文用於閱讀與引用；不需要下載 CLIP 或 BiomedCLIP 的預訓練資料庫。Overleaf 模板連結由你提供，先前工具未能開啟內容，請在瀏覽器建立副本。

8. **目前的下載順序。**

   先下載 IU 整理版並核對影像、報告和視角資訊；再準備本機環境或 Colab；接著按官方模型卡載入 BiomedCLIP，自動取得權重並跑通少量樣本。

   到這裡就已具備建立 baseline、訓練 W 與計算排名指標的主要材料。CheXbert 留到核心流程穩定後再下載。原始資料、權重與快取特徵留在本機並加入 `.gitignore`；GitHub 保存程式、說明、split 清單與小型結果。
