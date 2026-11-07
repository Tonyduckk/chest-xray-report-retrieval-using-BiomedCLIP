# 胸腔 X 光報告檢索：6 週入門實作計畫

## 当前实现与要求（2026-11-06）

入口是 [Chest_Xray_Retrieval.ipynb](../Chest_Xray_Retrieval.ipynb)，28 个代码块均有中英说明。下面旧排程作为背景保留；方法与运行状态以本节和 [README](../README.md) 为准。

- 取消分样本量实验。所有新模型仅使用全部 train studies，val/test 不参与训练。
- 学生为冻结 BiomedCLIP + 一个 identity 初始化的 W；新增独立医学文本 teacher 的语义软目标，与原始配对 InfoNCE 作对照。
- 比较正位、侧位、等权双图及验证集选出的固定权重双图；固定权重的特征级与分数级融合排名等价，不算两个独立改进。
- 三种训练输入 B/D/W 共用优化器、seed、1000-step 上限与选择规则；每组重新初始化。默认两项随机 lambda、一项随机 tau_s，加三个 paired 对照，共九组全量训练。
- 新模型默认用 validation Top-1 teacher report cosine 选 checkpoint；历史模型按 R@5，需分别说明。语义候选共同选择 lambda/tau_s，便于融合消融。
- 保留 UID Recall/median rank，增加报告完全匹配、语义 cosine、独立 BERTScore 和可用的 CheXbert；未完成临床指标时明确 pending。
- 先重评已有模型，再诊断、训练、比较；固定所有设置和 checkpoint 后才统一 test，不能据 test 再调参。
- 历史 random_grid_v2 已运行；新 semantic_fusion_v3 只准备代码，训练由用户执行。历史输出备份保留。

All new models use the entire TRAIN split. The current study compares paired versus semantic targets and fixed view fusion under matched training settings; it no longer requires sample-size experiments. The implementation is prepared, and new inference/training/evaluation remain user-run.

更新日期：2026-11-05。適用情況：有基礎 ML 知識、正在學 CV 深度學習、用過但尚未熟悉 PyTorch；使用桌面版 RTX 5060 或 Colab。本文件不含程式碼。

這是依照你要求重新設計的簡化方案。現在已有按 assignment 結構整理的 Notebook 與模組，執行順序見 [README](../README.md)。本文件解釋研究思路；調參、預訓練等基礎概念不再展開，專題特有的名詞會在下方與對應步驟說明。

本版固定使用一組 BiomedCLIP 預訓練模型，先完成影像到報告的檢索，再只訓練影像端的一個小型線性層。現在的研究計畫加入「正面片與正面加側面片」的比較，檢查額外視角是否有幫助；仍使用同一種模型與同一種小層。較早計畫中的文字區段比較、多 seeds、相同文字也算對的 R@5 都已移出必做範圍。

**實作狀態：單視角與雙視角已整合進同一 Notebook；程式尚未執行，沒有 A–D 比較結果。**

排程先假設每週約 8–12 小時，總計約 48–72 小時。這是安排工作的估計，實際速度取決於環境、資料下載及你的學習進度。照順序做，每次只處理當前步驟即可。

**先把這個例子記住：**你拿一張胸片，讓模型在 500 份現有報告中排序。這張胸片叫 **query**，500 份報告組成 **gallery**；資料原本和這張胸片配在一起的報告，是這次排名測試要找回的答案。你最後拿到的是排名靠前的既有報告原文。

| 常出現的名詞 | 在本專題的白話意思 |
|---|---|
| Cross-modal retrieval／跨模態檢索 | 用一種資料找另一種資料；本題是用圖像找文字。 |
| Query／查詢、gallery／候選庫 | query 是這次輸入的胸片；gallery 是這次允許搜尋的全部報告。兩者數量都要記錄。 |
| Patient、study、image | patient 是病人；study 是一次檢查，可能包含正面與側面等多張 image。同一病人也可能在不同日期做不同 study，不能把這三種單位混用。 |
| UID、metadata | UID 是資料的識別碼；metadata 是記錄「哪張圖屬於哪次檢查、哪份報告、哪個視角」的對照資料。UID 本身不一定是病人編號。 |
| Frontal／正面、lateral／側面 | 指拍攝視角。A/B 只用正面片，C/D 同時使用同一次檢查的側面片；`projection` 在視角表中指拍攝方向，在模型章節則可能指向量轉換層。 |
| Findings、Impression | Findings 是影像所見的描述；Impression 是醫師整理的重點或判斷。本題把這兩段文字合起來當候選報告。 |
| Reference report／原配對報告 | 資料中原本與這次檢查配在一起的報告。排名測試以它為答案，但其他報告也可能描述相似內容。 |
| Patient-level／group split | 先把同一病人的資料綁成一組，再分配到 train、validation 或 test；不讓同一人的不同圖像分散到不同集合。只有 study UID 時，需另外說明病人隔離的依據。 |
| Baseline／基準 | 用來判斷你的方法有沒有幫助的比較對象；本題是隨機排序與直接使用 BiomedCLIP。 |
| Benchmark／固定評估設定 | 事先規定題目、候選庫、正確答案與算分方式。比較方法時都遵守同一套規則。 |

後面讀到 **「正例／負例」**，通常是在說圖像和報告是否原本配對，與報告是否描述疾病的**「陽性／陰性」**是不同用法。

## 1. 先確定最後要回答什麼。

建議題目：**Chest X-Ray Report Retrieval with Frozen BiomedCLIP and Lightweight Adaptation**，中文是「以固定 BiomedCLIP 特徵與輕量適配進行胸腔 X 光報告檢索」。

研究問題分成兩個，分別用實驗回答：

1. **小層適配的效果：**在小型 IU X-Ray 資料上，保留預訓練模型，只學習一個影像端線性層，能否改善配對報告的檢索排名？
2. **加入側面片的效果：加入側面片後，是否比只用正面片找得更準？**比較時固定同一批檢查、相同文字、資料切分與候選報告庫。

第二個問題不預設一定改善。研究內容是驗證「補充視角有沒有幫助、哪些案例有幫助」，並記錄沒有改善或退步的情況。

若必做項目完成後仍有時間，才考慮補充問題：使用 Impression、Findings 或兩者合併，對檢索有什麼影響？這是選做比較，目前精簡程式未實作，不影響完成主題。

一個完整成品應包含：可靠的資料清單與切分、預訓練檢索基準、小型投影層訓練、單視角與雙視角的同條件比較、CheXbert 文字標籤比較、10–20 個檢索案例、Grad-CAM 熱圖，以及清楚的限制。

這是一個應用與實證研究題目。投影層本身不是新演算法，結果也不保證提高。第一週把這段研究問題與預計比較表交給課程 TA／導師，確認課程接受這個範圍；如果課程有特定創新要求，及早對齊。這不影響你先完成資料與基準。

本次任務是離線配對檢索。現有方案輸入一張正面片；計畫中的雙視角方案輸入同一次檢查的一張正面片和一張側面片，兩者都輸出候選庫中排名最高的既有報告。降低醫師工作量可作長期動機，本專題實際測量的是檢索表現。

**離線評估**是用事先收集、整理好的資料測效果；**配對檢索**是測試能否找回資料中原本配在一起的圖文。新胸片的歷史報告檢索演示則沒有原配對答案，需要分開介紹。

## 2. 理解模型在做什麼，然後固定選型。

使用 Microsoft 的官方 checkpoint：

[microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)。

它把 ViT 影像編碼器和 PubMedBERT 文字編碼器配對訓練，預訓練資料是生物醫學論文的圖像與圖說。它具備跨模態檢索能力，但並非專門用胸片報告訓練；IU 上是否有效需要實驗回答。[官方模型卡](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)

**這幾個名字各做什麼：**BiomedCLIP 是你實際使用的整組模型；ViT 把圖像分成小塊後綜合資訊，負責圖像那一路；PubMedBERT 負責文字那一路。OpenCLIP 則是程式中用來載入這組模型的工具庫。原 proposal 裡的 DenseNet、Swin、CXR-BERT，以及文獻裡的 MedCLIP，是其他模型或方法名稱，本專題不需要全部重做。

這個 checkpoint 的共同向量為 512 維、影像輸入設定為 224、文字 context length 為 256 tokens。實作時使用它附帶的影像處理與 tokenizer。[官方模型設定](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/raw/main/open_clip_config.json)

**Token／tokenizer／context length：**token 是模型讀文字的小單位，可能是一個詞，也可能只是詞的一部分；tokenizer 負責把文字切成這些單位並轉成編號。context length 是一次最多讀多少個 token，所以 256 tokens 不等於 256 個英文單字；超出的部分會被截掉，稱為 truncation／截斷。

先把流程想成兩條路：

- 胸片 → 影像編碼器 → 512 個數字 → 正規化。
- 候選報告 → 文字編碼器 → 512 個數字 → 正規化。

接著計算兩組向量的 cosine similarity，按分數由高到低排序，回傳 top-5 報告。L2 正規化後，向量內積就是 cosine similarity。

**L2 正規化／cosine similarity：**先把每個向量縮放成相同長度，再比較方向是否接近。例如 `(3, 4)` 長度是 5，除以 5 變成 `(0.6, 0.8)`，方向相同、長度變成 1。這樣排序主要比較向量方向，而不是哪組數字比較大。top-K 就是取分數最高的前 K 份；top-5 的 K 是 5。

**Encoder／編碼器**把資料變成數字向量；**embedding／特徵向量**就是輸出；**凍結**表示不更新模型權重；**投影層**表示在向量後面加一個可學習的轉換；**適配**表示利用 IU 訓練資料調整這個小轉換。

**Dual encoder／雙編碼器、alignment／對齊：**圖像和文字各走一個 encoder，最後變成能互相比較的兩組數字。512 維就是每個樣本用 512 個數字表示，不是 512 個疾病機率。「對齊」指配對圖文的表示學到相近關係；兩邊剛好都有 512 個數字，並不足以保證這種關係。

使用共同訓練的兩個 encoder 很重要。單獨拿 ImageNet DenseNet 的向量與 CXR-BERT 的向量，即使改成相同維度，也不會自動得到有意義的跨模態相似度。

你原稿中的 BioViL／CXR-BERT 可留作 related work。它是更針對胸片的配對模型，但其官方 hi-ml repository 已封存，因此本版先選用 OpenCLIP 介面載入 BiomedCLIP，減少研究程式的整合工作；這仍須在第一週測試相容性。[CXR-BERT 模型卡](https://huggingface.co/microsoft/BiomedVLP-CXR-BERT-specialized)、[hi-ml 官方 repository](https://github.com/microsoft/hi-ml)、[OpenCLIP](https://github.com/mlfoundations/open_clip)

**完成標準：**你能在紙上畫出兩條路徑，說清楚輸入、輸出，以及哪一部分會訓練。

### 2.1. 雙視角計畫：兩張圖如何變成一個查詢

先用最簡單的「平均特徵」方式，避免增加另一個大模型：

1. 同一次檢查的正面片與側面片，分別經過**同一個固定的圖像 encoder**，使用相同權重與官方前處理。
2. 各自得到 512 維向量並做 L2 正規化。
3. 把兩個向量逐項取平均，再做一次 L2 正規化，得到代表這次檢查的一個 512 維向量。
4. 不訓練的版本直接用它檢索；適配版本先經過 W，再正規化並檢索。報告文字那一路完全相同。

```text
f = normalize(正面片的圖像向量)
l = normalize(側面片的圖像向量)
g = normalize((f + l) / 2)

不加 W：以 g 與候選報告向量比較
加入 W：以 normalize(W g) 與候選報告向量比較
```

`normalize` 在這裡就是把向量縮放成長度 1；`g` 是合併後的查詢向量。這稱為 **feature fusion／特徵融合**，白話就是把兩個視角的數字摘要合成一份。兩張圖共同對應一份報告，仍是一個訓練樣本，不是兩個獨立正例。

圖像 encoder 仍固定，不增加可訓練的融合層。兩種適配版本的 W 都是 `512 x 512`，所以可訓練參數量相同。現有的 [模型總覽圖](../figures/model_overview.png) 左邊是目前程式，右邊是這項計畫。

## 3. 只讀與這次決策直接相關的文獻。

用 [Google Scholar](https://scholar.google.com/) 搜尋完整標題，再到論文原站閱讀。ICML 用 PMLR，CV 論文用 CVF／ECVA，NLP 論文用 ACL Anthology；實作用作者連結的官方 repository，權重用作者的模型卡。

這些 PMLR、CVF、ACL Anthology 是找論文全文的網站名稱，先按連結閱讀即可。**Repository／repo** 是作者存放程式碼的專案；**model card／模型卡** 是模型的使用說明，會列用途、來源與限制；**related work** 是報告中介紹相關研究的部分；**SOTA** 是「在特定評估上表現領先的方法」的縮寫，本題不要求達到它。

| 優先度 | 文獻 | 這次只需要弄懂什麼 |
|---|---|---|
| 必讀 | [CLIP — Learning Transferable Visual Models From Natural Language Supervision，2021](https://proceedings.mlr.press/v139/radford21a.html) | 雙編碼器、相似度矩陣、正例與負例、對比學習 |
| 必讀 | [BiomedCLIP — a multimodal biomedical foundation model pretrained from fifteen million scientific image-text pairs](https://arxiv.org/abs/2303.00915) | 預訓練資料與 IU 的差別、如何得到可比較的影像文字特徵 |
| 必讀相關部分 | [Preparing a collection of radiology examinations for distribution and retrieval](https://academic.oup.com/jamia/article-pdf/23/2/304/34147537/ocv080.pdf) | 資料來源、去識別化、一個病人與 study 的關係 |
| 補讀 | [BioViL／CXR-BERT，2022](https://arxiv.org/abs/2204.09817) | 胸片專用文字表示為何有用 |
| 補讀 | [MedCLIP，2022](https://aclanthology.org/2022.emnlp-main.256/) | 不同 study 的報告可能描述相同內容，負例與評估有歧義 |
| 背景即可 | [CheXNet，Rajpurkar et al.，2017](https://arxiv.org/abs/1711.05225) | CNN 在胸片疾病辨識的應用；這篇主要做分類，並非報告檢索方法 |

每篇第一輪花約 30–45 分鐘：讀摘要、方法圖、最相關的實驗表及限制。不要先逐頁翻譯，也不需要重做預訓練。

每篇只寫五項筆記：研究問題、輸入輸出、資料、主要比較、你會借用哪一部分。讀完 CLIP 後，畫出三張影像對三份報告的 3 x 3 表格，指出正確配對在對角線。

搜尋補充文獻可用 `chest X-ray image report retrieval`、`frozen vision language model adaptation`、`radiology report retrieval evaluation`。寫報告時，再從引用這些工作的近年論文中找 1–2 篇最接近你設定的工作。這份入門清單不代表最新 SOTA 或完整的新穎性審查。

**完成標準：**有三份短筆記，能用自己的話解釋為什麼同一影像要對所有候選報告評分。

## 4. 第一週先解決環境，補足最少量 PyTorch。

桌面版 RTX 5060 標準顯存是 8 GB。我的可行性判斷是：小 batch 的固定特徵擷取，加上一個小投影層，適合這個硬體；本次沒有在你的顯卡上實測速度或顯存。[NVIDIA 官方規格](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/)

先使用本機獨立環境。環境套件只需圍繞 PyTorch、torchvision、OpenCLIP、transformers、pandas、影像讀取及畫圖工具建立。以官方模型卡作載入範例，不必使用 OpenCLIP 的大型分散式訓練系統。

5060 屬於 Blackwell。PyTorch 官方說明從 2.7 搭配 CUDA 12.8 的建置加入 Blackwell 支援；安裝時依當前官方選擇器選擇相容組合。模型卡中的舊依賴版本只作參考，安裝完要測試實際 GPU 運算，不能只看「偵測到 CUDA」。記錄最後成功的所有版本。[PyTorch 安裝頁](https://pytorch.org/get-started/locally/)、[Blackwell 支援說明](https://pytorch.org/blog/pytorch-2-7/)

先讀 [PyTorch Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)，把下面六件事弄懂就足以開始：

- Tensor 的 shape 與 CPU／GPU 裝置。
- Dataset／DataLoader 如何產生一個 batch。
- forward、loss、backward、optimizer 各做什麼。
- 哪些參數會更新，哪些已凍結。
- evaluation mode 與不記錄梯度的用途。
- 如何儲存模型、重新載入並得到相同結果。

學習順序：先跑懂官方小型範例的一次訓練與存檔，再載入 BiomedCLIP，最後測 10 張影像與 10 段文字的特徵。前兩項不需要胸片資料。

本機相容性若卡住兩個工作時段，就把固定特徵擷取搬到 Colab，保存特徵後回本機做後續實驗；必要時也可分批用 CPU 擷取。Colab 的 GPU 型號、可用時間與資源不保證，資料、特徵和 checkpoint 都需另存。[Colab FAQ](https://research.google.com/colaboratory/faq.html)

**完成標準：**一次小型 GPU forward／backward 成功；官方模型能載入；兩邊都產生 512 維有限值向量；記下 Python、PyTorch、CUDA build、OpenCLIP、transformers 與 checkpoint revision。

**Checkpoint／revision、快取、evaluation mode：**checkpoint 是存好的模型參數；revision 是它所屬的確切版本。快取在本題是把算過的特徵存成檔案，下次直接讀。evaluation mode 是模型的評估模式；「不記錄梯度」是提取特徵時不保留反向計算所需的紀錄，能節省記憶體，與切換評估模式是兩項設定。CUDA build 是安裝的 PyTorch 所使用的 NVIDIA GPU 運算版本。

## 5. 第二週整理資料，先有一份可信的清單。

IU X-Ray 通常以約 7,470 張影像、3,955 份報告描述；這不是最後能使用的獨立樣本數。同一 study 可能有正面與側面影像，清理版本也可能不同。你的實驗只報實際取得、配對及保留的數量。[使用此公開規模的研究](https://openaccess.thecvf.com/content/CVPR2024/papers/Bu_Instance-level_Expert_Knowledge_and_Aggregate_Discriminative_Attention_for_Radiology_Report_CVPR_2024_paper.pdf)

原始來源是 [NLM Open-i](https://openi.nlm.nih.gov/)。本次查核時，Open-i 的入口未能可靠返回下載內容，因此不把舊下載網址當成已驗證可用。對初學者，可以先到 [Kaggle 的 Chest X-rays (Indiana University) 鏡像](https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university) 查看並下載，記錄版本、授權、來源及影像處理說明。本次沒有下載或驗證該鏡像的壓縮檔。

常見整理版包含 `indiana_reports.csv`、`indiana_projections.csv` 與影像資料夾；前者有報告區段，後者有 uid、filename、projection。這是已發表研究所用版本的結構，仍以你下載的內容為準。[資料欄位的研究說明](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2025.1606238/full)

依這個順序做：

1. 打開兩張 metadata 表，先看 10 列，弄清楚 uid 如何連結影像與報告。
2. 根據 projection／view metadata 保留 frontal；不要靠檔名的第一張、第二張猜視角。
3. 每個 study 只選一張 frontal。若有多張，按固定檔名排序取第一張，記下規則。
4. 主設定文字固定用 `Impression` 在前、`Findings` 在後，保留區段名稱；至少一段非空。兩段都空就排除。
5. 只合併多餘空白與換行，保留原始文字備份；保留 no、without、left、right、uncertain、數字及尺寸。
6. 抽查 20–30 組影像與報告，確認 metadata 配對、影像檔案、視角與文字都合理。這是在查資料對應，不要求你自行診斷胸片。
7. 統計缺文字、缺圖、未知視角、重複影像與完全重複報告的數量。影像重複需查明並合併或排除，避免跨 split 複製。

**雙視角比較另建共同資料清單：**只納入同時具有可讀正面片、可讀側面片與可用報告的 study。每個視角若有多張，固定按檔名排序取一張。同一列保留 `frontal_path`、`lateral_path`、同一份報告與識別碼；單視角版本使用這一列的正面片，雙視角版本使用同一列的兩張圖。

先確定這批共同 study，再一次固定分組切分，供所有視角比較共用。檢查重複影像時，正面與側面的完全重複圖像都不得跨 split。缺側面片的 study 可以留在原單視角基準中，但不能混入雙視角比較表；否則比較的病人組成或候選數量會不同。先前只查視角 metadata 得到 3,388 個雙視角 study，這不是清理後的最終樣本數，需在實作後重新統計。

建立「每個 study 一列」的清單，至少包含：study_uid、可用時的 patient_uid、image_path、view、findings、impression、combined_text、文字重複群組、影像重複資訊、split。這些是清單欄位建議，不是要求原資料必須具有相同欄名。

以 group 固定切成 70% train、15% validation、15% test，保存清單與 seed，例如 42。有 patient ID 就按 patient 分組；同一 study 的影像一定在同一組。

原始收集論文說明每位病人最多一個 study。若整理版只有 study uid，先核對它的來源與對應，將做法寫成「按 study 分組，病人隔離依據原始一人一個 study 的收集設計」；不要把 study uid 直接宣稱為已驗證的 patient ID。[原始收集方法](https://academic.oup.com/jamia/article-pdf/23/2/304/34147537/ocv080.pdf)

**Study-proxy／資料洩漏：**study-proxy 是暫用 study 編號代表病人，依賴「每人一個 study」的資料來源假設。資料洩漏則是訓練時提前接觸了測試病人或其重複圖像，讓測試分數看起來過好。**Seed** 是讓隨機流程可重做的起始設定；固定 seed 不會自動防止洩漏，仍要檢查分組。

常見正常報告可能在不同 study 完全相同。保留並統計這個現象，不需要為此設計新 loss。訓練與評估時的歧義會在後面解釋。

**完成標準：**資料清單固定，三組 study／patient grouping 沒有交叉；有納入與排除數量表，且清楚知道病人隔離的依據與限制。

## 6. 第三週先完成「完全不用訓練」的檢索。

先取 validation 的約 20 組資料練習，正式成績再對完整 validation 計算。

具體操作順序如下：

1. 按 checkpoint 官方流程讀圖，灰階影像轉成相同內容的三通道，使用附帶的 inference transform；畫幾張處理後影像檢查。第一版不用隨機裁切或左右翻轉。
2. 使用同一 checkpoint 的 tokenizer，文字上限按 256 tokens 處理，明確記錄截斷方式及比例。token 數不是英文字數。
3. 把 encoder 凍結並設為 evaluation mode，擷取已對齊的 global image／text embeddings；不要把 patch 特徵或 BERT 未投影 hidden state 混進來。
4. 影像與文字分開、小 batch 擷取，先從 4 張／段開始，依實際顯存調整。
5. 做 L2 正規化，把特徵與 study_uid、split、checkpoint、文字設定一併存下。
6. 一張 query 影像對所有候選報告向量算分，排序並顯示 top-5。

encoder 固定、輸入處理固定時，特徵只需算一次。以 4,000 組、兩種模態、512 維 float32 計算，純向量約 16 MB，不包括 ID、額外區段特徵及檔案格式。後續的小層訓練可直接讀這些向量。

**Global／patch／hidden state／projected features：**global embedding 是整張圖或整份文字最後的摘要向量；patch feature 只描述圖像的一小塊；hidden state 是模型內部某一層的中間表示。projected features 是已轉換到圖文共同表示空間的特徵。本題比相似度時，要用模型最後輸出的整體共同向量。**Inference transform** 是推論前的讀圖、縮放、裁切與數值處理規則；**float32** 是每個數字用 32 位元儲存的格式；**NaN** 表示計算沒有得到有效數字。

先做兩個版本：隨機排序，以及原始 BiomedCLIP 的 cosine 排序。展示 10 個 validation queries 的原圖、配對報告與 top-3 結果。相似度分數只是排序依據，不是診斷正確機率。

**完成標準：**同一輸入重跑得到一致向量；沒有 NaN；ID 不錯位；能對完整 validation gallery 排序。基準若接近隨機，先查資料配對、權重、正規化與前處理，再考慮模型與資料的差異。

## 7. 在開始訓練前，把評估規則定死。

validation：每個 validation study 用它的單張或雙張圖像查詢全部 validation study 的報告。test 同理。每個 study 只有一個 query 和一個 gallery 條目，記錄候選庫大小 N。

單視角與雙視角的正式比較必須共用上一節的雙視角共同資料清單；不能一邊用全部正面片、另一邊只用有側面片的較小集合，直接比較兩個分數。

這種 benchmark 需要讓 query 的原始配對報告出現在候選庫，才能測是否找回原配對。測試時編碼固定候選文本是正常推論；query 端只讀影像，真實報告只用來核對答案。模型更新只使用 train，選參數只使用 validation。

先不改成「test 影像查詢 train 的歷史報告庫」：那個設定通常沒有原配對答案，需要另外建立相關性標註，會增加工作。

| 指標 | 怎樣理解 | 方向 |
|---|---|---|
| Recall@1 | 原配對報告排第一的 query 比例 | 越高越好 |
| Recall@5 | 原配對報告進入前五的 query 比例 | 越高越好 |
| Recall@10 | 原配對報告進入前十的 query 比例 | 越高越好 |
| Median rank | 每個 query 的原配對名次取中位數，名次從 1 開始 | 越低越好 |

用 validation R@5 選 checkpoint；如果同分，選較早的 epoch。test 的四個指標在設定固定後一起報告。不要用 minibatch 內的幾十份報告代替完整 gallery 計正式成績。

先用 5 個人工排名核對指標：例如正確名次是 1、2、4、6、10，R@1=20%，R@5=60%，R@10=100%，median rank=4。單一正解的隨機排序，R@K 期望是 K/N（K 不超過 N）；這可檢查評估器是否明顯出錯。

**以下只作選做概念說明，精簡程式未計算：完全相同文字也算匹配的 R@5。**把與參考報告經小寫／空白正規化後全文相同的候選，視為文字匹配；它處理不同 UID 卻有相同文本的情況，不代表已判定臨床等價。

原配對指標仍照常保留。完全相同文字會同分，先固定一份與 query 答案無關的 gallery 順序處理 ties；不要用正確 UID 偷偷決定先後。補充指標可能有多個正例，其隨機基準不能直接沿用 K/N。

**Ties／臨床等價：**ties 就是兩份候選報告得到相同分數，仍須用固定規則排出先後。臨床等價是報告是否能表達相同、適用於這張圖的醫療資訊；單靠同分、相同 UID 或文字相似，無法直接確認。

**完成標準：**你能解釋 query、gallery、正確答案與 N，並用手算例子核對結果。到這一步，才開始訓練。

## 8. 第四週只學習一個線性層。

保留兩個 encoder 的快取特徵。在影像向量後加一個 **512 -> 512、無 bias 的線性層 W**，文字向量不改。W 後面再做 L2 正規化，仍然用 cosine similarity 排序。

W 初始化為 identity，即一開始不改變向量，因此訓練前應重現原始 BiomedCLIP 的排名。可訓練參數是 512 x 512 = 262,144 個；這是本專題的簡單適配設計，並非重現某個新方法。

**Adapter／線性映射／identity／bias：**adapter 是加在大模型後面、方便用少量資料學習的小層，本題就是 W。它把原本的 512 個數字重新混合成 512 個數字；無 bias 表示不另外加一組固定偏移量。identity 是單位矩陣，開始時相當於原樣通過，方便和未訓練基準公平比較。

loss 先只做 image-to-text 方向：一個 batch 有 B 組配對，產生 B x B 分數矩陣。每一列代表一張影像，要在 B 份報告中選中自己的配對。用標準 cross-entropy 訓練，正確位置在對角線。這與 CLIP 的對比學習思路相近，但本方案只更新影像端的小層，並只用一個方向，便於理解。

**Contrastive objective／InfoNCE／in-batch negatives：**這些詞在這裡描述同一套訓練規則的不同部分。目標是讓原配對相對其他報告得分更高；InfoNCE 是把這個目標寫成損失的一種形式；in-batch negatives 指直接用同一批裡其他報告作比較。cross-entropy 在這裡衡量模型有沒有把分數集中到正確報告。矩陣第 i 列第 j 欄是「圖 i 對報告 j」，所以原配對在左上到右下的對角線。正例是原配對，負例是用來比較的其他報告，不代表有病或沒病。

例如 A、B、C 三組資料，影像 A 應給報告 A 較高分，影像 B 應給報告 B 較高分。temperature 控制分數進入 softmax 後的尖銳程度，先固定即可。推論時仍對完整 gallery 排序。

**Softmax／temperature：**softmax 把同一列分數轉成總和為 1 的訓練用候選權重；temperature 是轉換前用來縮放分數的 tau。tau 越小，相同分差會變得更突出。這會影響訓練，但不能把這些權重當成報告在臨床上正確的機率。

下列是工程起點，沒有經你的資料調參：

| 項目 | 初始設定 |
|---|---|
| 訓練部分 | 只有 W，encoder 與文字特徵固定 |
| optimizer | AdamW |
| learning rate | 0.0001 |
| weight decay | 0.0001 |
| 特徵 batch size | 64 |
| temperature | 固定 0.07 |
| 更新步數上限 | 1000，每 50 steps 檢查 validation |
| 停止條件 | validation R@5 連續 5 次檢查未改善 |
| 選模型 | 包含 step 0，以 validation R@5 選擇 |
| 第一個 training seed | 42 |

先在約 32 組文本各異的 train pairs 上做小樣本診斷，觀察 loss 是否下降、配對排名是否改善。固定特徵可能無法區分所有樣本，不要求硬達到 100%。接著才對完整 train 訓練，保存 train loss、validation R@5、最佳 epoch 與耗時。

標準 batch loss 仍可能把重複或相似報告當成負例，這是要討論的限制；本版不增加特殊負樣本規則。

這種情況叫 **false negatives／被當成負例的相近報告**：例如兩人都寫「無急性異常」，B 的報告雖然不是 A 的原配對，內容卻可能與 A 很接近。這裡的 false negative 是負例選取的歧義，與疾病分類的漏診不是同一件事。**Epoch 0** 則是尚未更新 W 時的評估，用來確認訓練前的起點。

如果 train 進步、validation 退步，先嘗試唯一一個替代 learning rate：0.00003，用相同 validation 規則比較。到此為止，避免無限調參。epoch 0 若最好，就誠實報告適配未改善。

**完成標準：**W 有梯度且更新，encoder 沒有更新；identity 初始化重現基準；能重新載入最佳 checkpoint，得到相同排名。

## 9. 正式比較：小層訓練與加入側面片各有什麼效果？

先完成現有單視角程式的隨機排序、Frozen BiomedCLIP、Frozen BiomedCLIP + W，確認流程可信。新增雙視角後，正式研究表改用**同一批雙視角齊全的 study**，安排下面四種方法，再加一個共用隨機排序參考。

| 代號 | 方法 | 圖像輸入 | 需要訓練嗎 |
|---|---|---|---|
| A | Frozen BiomedCLIP | 只用正面片 | 否 |
| B | Frozen BiomedCLIP + W | 只用正面片 | 只訓練 W |
| C | Frozen BiomedCLIP + 平均特徵融合 | 正面片 + 側面片 | 否 |
| D | Frozen BiomedCLIP + 平均特徵融合 + W | 正面片 + 側面片 | 只訓練 W |

這樣可以分清楚提升來自哪裡：

- **B 對 A：**只用正面片時，小層訓練是否有幫助？
- **C 對 A：**完全不訓練時，加入側面片是否有幫助？
- **D 對 B：**兩邊都有訓練 W 時，加入側面片是否有幫助？這是新增研究問題的重要比較。
- **D 對 C：**雙視角下，小層訓練是否還有幫助？

B 與 D 各自從 identity 初始化一個 W，不能把已在正面片訓練好的 W 直接當作雙視角訓練結果。使用相同的 train/val/test UID、報告文字、候選庫、訓練 seed、初始超參數與調參預算，分別依完整 validation R@5 選自己的 checkpoint。測試集只在設定固定後評估。

**正式結果表的欄位：**方法、視角、query 數、gallery 大小、R@1、R@5、R@10、median rank。另用 CheXbert 表比較各方法 top-1 報告的文字標籤一致性。記錄特徵提取耗時，說明多讀一張圖的計算代價。

改善與否以實測結果為準。報告同時看 R@5、其餘排名指標與臨床文字指標；若只在某一項提高，應具體描述，不能一律寫成「更準」。病例分析固定抽同一批 query，查看哪幾例因側面片而改變排名，包含改善、退步與無變化的例子。

**原計畫的選做擴充：多 seeds。**若額外用 17、123 兩個 seeds 重跑，就是在同一資料 split 下改變訓練打亂順序等隨機性，查看結果是否容易波動。這是在檢查穩定性，不是挑最高分來報。當前精簡程式只要求一個 seed，未提供多次結果的自動彙總。

**原計畫的另一個選做詞：ablation／消融比較。**意思是只改一個部分，觀察結果怎麼變。例如固定模型，只比較 Impression、Findings、兩者合併，便能研究文字區段的影響。若真要做，三版需使用相同 study、query 和 gallery；這張子集表與完整資料主表分開。當前精簡程式沒有要求這個實驗。

如果選做這個比較，先在 validation 整理，再固定方法後對 test 的共同子集報告。每個版本記錄截斷比例，討論是否因長報告被截斷而改變結果。不同 Impression 也可能更常重複，需看文本歧義。

研究深度來自你能回答：小層適配有沒有用？側面片是否提供額外資訊？平均融合是否也可能讓結果變差？哪些病例的排名改善，臨床文字指標是否同向改變？

**完成標準：**在共同資料與固定規則下完成 A、B、C、D 和隨機參考，標明 query 數和 gallery 大小；接著完成臨床文字與案例分析。沒有提高也可以是有效結論。未實作的雙視角方法只能列為計畫，不能填成已完成結果。

## 10. 用案例、CheXbert 與熱圖解釋結果。

先隨機抽 10–20 個 test queries。每例保留正面片、側面片、參考報告、各方法 top-1，以及原配對 rank；雙視角尚未完成實測時先整理單視角案例。想展示改善與退步案例，可以另挑各 3 例，清楚標明是刻意選出的分析案例。

觀察文字中容易確認的差異：否定與肯定、左與右、病徵位置、程度、常見正常報告、不同 UID 的相同全文，以及報告包含側位片或病史資訊。你可以核對報告文字，不需要自己判讀影像中的真實病灶。

完全重複報告較多時，可補一個簡單子群：參考報告在 test gallery 只出現一次的 queries。gallery 保持完整，只縮小 query 集合，避免因候選變少而讓結果變容易。

**CheXbert** 是文字標籤器，應比較「query 的參考報告」與「檢索報告」的標籤，不能直接替 X 光 query 產生真實診斷。若核心工作已完成，可依官方 checkpoint 取固定病徵的標籤並做補充分析；要區分 positive、negative、uncertain、blank，也不能只用大量陰性主導的 accuracy 宣稱臨床正確。[論文](https://aclanthology.org/2020.emnlp-main.117/)、[官方 repository](https://github.com/stanfordmlgroup/CheXbert)

這裡的 **positive／negative／uncertain／blank** 分別是「文字肯定提到某病徵／否定該病徵／語氣不確定／沒提到」。沒提到不能直接當成沒有。CheXbert 與 CXR-BERT 用途也不同：本題的 CheXbert 用來讀兩份報告、產生可比較的病徵標籤。

目前程式輸出的 **clinical agreement** 指這些文字標籤是否一致，不等於醫師已判定報告適用。**F1** 同時考慮找到的陽性有多少符合參考、參考中的陽性又找回多少；**micro-F1** 先合併五種病徵的對錯數再算，**macro-F1** 先各算再平均有定義的類別。**Coverage** 是參考標籤中有多少位置可以明確計分；如果排除了大量不確定或未提及標籤，要一起交代。這裡的分類標籤 F1 與檢索的 Recall@K 是兩種不同評估。

**Grad-CAM／熱圖／grounding：**熱圖用顏色顯示圖像哪些區域與目前分數較有關；Grad-CAM 是利用梯度產生這類圖的一種方法。本題針對「胸片與檢索報告的相似度」畫圖。grounding 是希望模型依據的區域能對應到報告描述的位置或病灶。圖看起來集中在肺部，是檢查線索；沒有病灶位置標註，仍不能證明正確定位。BiomedCLIP 使用 ViT，應使用本專題已提供的對應實作。

目前熱圖程式已支援雙視角：梯度經過平均融合及適用的 W，針對同一份檢索報告分別顯示正面與側面的熱圖；尚待實際執行驗證。

依你目前要求完成 proposal 的範圍，最終專題保留 CheXbert 與 Grad-CAM；milestone 可以先把尚未完成的部分寫成 planned evaluation，也就是「接下來預計做的評估」。

**完成標準：**能指出至少三種錯誤、各附案例，並說清楚模型在哪些情況下排名分數不足以代表報告適用性。

## 11. 照六週節奏執行，第六週留給完成報告。

| 週次 | 主要工作 | 這週必須留下什麼 |
|---|---|---|
| 第 1 週 | 讀核心文獻、補 PyTorch、測模型與 GPU | 三份短筆記；少量資料可得到 512 維特徵 |
| 第 2 週 | 核對已下載資料、正側面配對、清理與 group split | 單視角資料清單、雙視角共同比較清單、納入與排除數量表 |
| 第 3 週 | 快取特徵、完成評估器、隨機與預訓練基準 | 完整 validation 指標；10 個 top-3 案例 |
| 第 4 週 | 訓練單視角 W，加入平均融合，完成 C 並訓練 D | 相同資料上 A、B、C、D 的 validation 比較與 checkpoint |
| 第 5 週 | 固定設定後評估 test，完成 CheXbert 與案例／熱圖 | 視角與適配比較表、臨床文字指標、病例圖與實測耗時 |
| 第 6 週 | 寫方法與結果、解釋失敗、整理圖表、確認可重現 | 完整報告、引用、保存的實驗設定與結果 |

若進度落後：先不做多 seeds、文字區段比較和額外子群，集中完成資料品質、原模型與 W 的公平比較，再用已提供的 CheXbert 與熱圖模組完成 proposal 的分析。

第 3 週若還無法完成 baseline，接下來一週只修資料、特徵與評估。第 5 週之後停止增加模型與方法。若最後只完成一個 training seed，明確標記探索性結果，不宣稱穩定提升。

| 遇到的情況 | 下一步先做什麼 |
|---|---|
| 環境一直裝不好 | 改到 Colab 先擷取固定特徵，避免整個專題停住 |
| 顯存不足 | 減小擷取 batch、分開處理影像與文字；快取後卸載大模型 |
| 基準接近隨機 | 核對 UID、checkpoint、global projected features 與前處理 |
| loss 幾乎不變 | 查 W 的梯度、optimizer 與正確配對索引 |
| train 好、validation 差 | 降低學習率、早停，保留 epoch 0 作對照 |
| 適配不如原模型 | 確認流程後保留結果，分析小資料過擬合與特徵限制 |
| 排名低，但 top-K 報告文字與原配對相同 | 檢查相同文本與不同 UID 的歧義 |

## 12. 最後怎樣寫成一份有內容的課程專題。

報告依這個順序組織：問題與動機、相關工作、共同資料與切分、單視角與雙視角方法、固定特徵與線性適配、實驗設定、排名與臨床文字結果、案例與熱圖分析、限制。

至少留下這些展示材料：方法流程圖、雙視角共同資料統計表、A/B/C/D 加隨機參考的排名表、CheXbert 文字指標表，以及訓練曲線、檢索案例和熱圖。訓練表報可訓練參數量與實測耗時，說明計算需求。

可以成立的結論包括：「在這個 split 下小層適配改善了 R@5」「加入側面片後改善了 R@5，但臨床文字指標變化有限」「平均融合沒有改善，部分病例反而退步」「適配容易過擬合」。這些只是結論形式範例，每個結論都要由實際結果支持。

限制至少包括：單一小型資料集、報告不一定只描述正面片、原配對不等於唯一臨床相關報告、相同文本造成評估歧義、預訓練資料與 IU 的差異。BiomedCLIP 使用大規模外部預訓練，因此「小資料」只指這次 IU 適配；PMC 圖像可能與公開醫學資料有交集，這裡沒有完成預訓練資料重疊審查。

原 proposal 需同步調整選型：模型固定為 BiomedCLIP；方法寫凍結特徵、雙視角平均融合與影像線性層；研究問題補上側面片的增益；排名評估寫相同候選庫的 R@K／median rank；臨床文字與定性分析保留 CheXbert 和熱圖。原稿的研究動機與 IU 方向可以保留，尚未測量的提升不能寫成成果。

本文件是研究與學習路線，尚未替你下載完整資料、建立環境或執行任何模型實驗。保留樣本數、耗時、實際顯存與指標，都需要你執行後填入。

## 13. 現在先完成這三個工作時段。

- **第一個時段，約 2 小時：**讀 CLIP 方法圖與 BiomedCLIP 模型卡，畫兩個 encoder 的流程；寫清楚 query、gallery、positive pair 的意思。
- **第二個時段，約 2–3 小時：**完成 PyTorch 官方小範例的一次訓練、儲存與載入；確認 5060 能實際運算，記錄環境。
- **第三個時段，約 2–3 小時：**取得 IU 少量資料，核對 10 個 study 的 frontal 影像與報告，嘗試擷取固定特徵。

第一個階段的目標是「知道資料怎樣配對，模型怎樣把影像與文字變成可比較的向量」。做到後再進入完整資料、評估和小層訓練。
