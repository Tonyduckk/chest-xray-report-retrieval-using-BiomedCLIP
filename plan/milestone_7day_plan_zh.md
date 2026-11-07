# 從零準備 Milestone：七天工作計畫與 TA 建議解讀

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

更新日期：2026-11-05。以下按從首次實作到提交 milestone 的七天安排；實際截止日期依 Canvas 為準。本文件不含程式碼，是工作清單與報告寫作提綱。

依你提供的要求：提交 2–3 頁報告，使用指定 CVPR 2022 模板，包含 Title/Authors、Introduction、Problem Statement、Technical Approach、Intermediate/Preliminary Results，透過 Canvas 提交。這裡以你貼出的要求為準。確切截止日期與可投入時數尚未確認，先按七天合計約 15–20 小時安排。

本週優先取得三項成果：**固定資料與評估設定、跑通預訓練 BiomedCLIP 檢索、整理實際數字與案例。**流程穩定後，再跑一次小型線性層訓練。後續完整專題仍參考 [六週入門計畫](project_6week_beginner_plan_zh.md)。

**新增研究計畫：加入側面片後，是否比只用正面片找得更準？**milestone 要把這個問題及公平比較方法寫入 Technical Approach；若尚未實作，就放入下一步計畫。程式已支援正面與雙視角，但尚未執行完整比較，不能寫成已取得雙視角結果。

**這份文件的讀法：**下面只補專題特有的詞，調參、預訓練等基礎概念不再解釋。現在的程式已拆成 4 本 Notebook，對應操作見 [README](../README.md)；閱讀這份計畫時不需要先背完英文縮寫。

先想像一個例子：用一張胸片，在 500 份報告中找回資料原本和它配在一起的那份報告。

| 文件裡的詞 | 套用到上面的例子 |
|---|---|
| Cross-modal retrieval／跨模態檢索 | 跨越圖像和文字兩種資料，用胸片去找既有報告。 |
| Query、gallery、N | query 是那張輸入胸片；gallery 是供搜尋的 500 份候選報告；N 是候選數，這裡是 500。 |
| Reference report／原配對報告 | 資料中原本屬於這次檢查的那份報告。排名測試以它為答案，其他報告也可能有相近內容。 |
| Patient、study、UID | patient 是病人，study 是一次檢查，UID 是記錄用的識別碼。一個 study 可能有多張圖；study UID 不一定是 patient ID。 |
| Frontal、Findings、Impression | frontal 是正面片；Findings 是報告的影像所見描述；Impression 是醫師整理的重點或判斷。 |
| Group split／patient separated | 把同一病人的圖像綁在一起再分 train/val/test，避免訓練與測試見到同一人。只有 study UID 時，要說清楚以它代替病人 ID 的依據。 |
| Ranking metrics／clinical metrics | 前者問「原配對排第幾」；本題後者問「原報告和檢索報告的病徵文字標籤是否一致」。它們回答不同問題。 |

**正例與疾病陽性要分開讀：**「正例」在對比學習中表示原配對報告；一份寫「沒有異常」的報告，只要原本配對，也一樣是訓練正例。

## 1. TA 的建議是什麼意思？

TA 原文：

> The patient separated retrieval plan uses appropriate clinical and ranking metrics, but specifying the contrastive objective, negative sampling, and baseline comparison would complete the methodology.

意思是：你提出的病人隔離檢索設定，以及臨床相關與排名指標，方向合理；方法部分還需要說清楚三件事：模型依據什麼目標學習、負例怎麼產生、實驗拿什麼方法來比較。

| TA 提到的項目 | 白話意思 | 報告要補的具體資訊 |
|---|---|---|
| Contrastive objective | 模型怎麼知道自己做得好不好？ | loss 定義、正配對、相似度、哪些參數更新 |
| Negative sampling | 訓練時讓模型用哪些非配對報告作比較？ | 負例來自哪個 split、每個 batch 如何取樣、每張影像有幾個負例 |
| Baseline comparison | 加入你的訓練後，到底有沒有幫助？ | 與哪些基準相比、哪些設定固定、比較哪些指標 |

這是要求你把方法寫完整。採用標準、簡單的 loss 與 batch 內負例，即可把這三個設計說清楚，不需要因此擴大模型規模。

## 2. 這次方法就固定成以下版本。

使用 [BiomedCLIP 官方 checkpoint](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)。影像與文字 encoder 凍結，先快取特徵。模型的共同向量是 512 維，官方設定使用 224 的影像尺寸與 256 tokens 的文字 context length。[官方設定](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/raw/main/open_clip_config.json)

基準流程：影像向量與候選報告向量各自正規化，再算 cosine similarity 排名。

擬研究的方法：在影像向量後加一個 512 -> 512、無 bias 的線性層 W，再正規化。只有 W 會更新；文字特徵維持固定。W 用 identity 初始化，因此開始訓練前應得到與基準相同的結果。

| 這段方法裡的詞 | 白話解釋 |
|---|---|
| Encoder、embedding、alignment | encoder 是把圖或文字變成數字的模型；embedding 是輸出的那串數字；alignment 是讓配對圖文在這些數字所表示的關係上接近。兩邊維度一樣，還不代表已對齊。 |
| Dual encoder／雙編碼器 | 胸片和文字各有一條模型路徑，最後才比較兩者的向量。 |
| 512 維共同向量 | 每張圖和每份報告各用 512 個數字表示，放在能互相比較的表示方式中；這些數字不是 512 個疾病機率。 |
| L2 正規化、cosine similarity | 先把向量縮放成長度 1，再用方向接近程度算相似度；數值較大表示模型認為這對圖文較相近。 |
| Adapter、W、線性映射 | 本題的 adapter 就是額外加的那個小層 W，把圖像的 512 個數字重新混合成 512 個數字。 |
| 無 bias、identity | 無 bias 表示不額外加一組偏移量；identity 是單位矩陣，開始時讓輸入原樣通過。因此 epoch 0 指還沒更新 W 的起點。 |
| Token、tokenizer、context length | token 是詞或詞的一部分；tokenizer 把文字切成這些單位並轉成編號；context length 是一次最多讀多少 token。超出的文字被截斷，256 tokens 不等於 256 個單字。 |
| Checkpoint、快取特徵 | checkpoint 是存好的模型參數；快取特徵是存好的圖文向量，方便後面只訓練 W 時直接讀，不用反覆跑大模型。 |

模型名字也可以按角色記：**BiomedCLIP** 是整組配對圖文模型，裡面的 **ViT** 負責圖像、**PubMedBERT** 負責文字；**OpenCLIP** 是程式使用的載入工具。你不需要同時重做原 proposal 裡所有其他模型。

研究問題分成兩個：

1. **小層適配：**固定同一組預訓練特徵與資料設定，只學習影像端線性層，是否改善 IU 的配對報告檢索？
2. **側面片增益：加入側面片後，是否比只用正面片找得更準？**固定同一批檢查、文字、資料切分與候選報告庫，才比較輸入視角的差別。

目前主線已從原 proposal 的 DenseNet／Swin + CXR-BERT 收斂為一組 BiomedCLIP。milestone 要明確說明實際選型與理由：使用已對齊的影像文字模型、控制訓練量、先完成可比較的實驗。

### 2.1. 新增的雙視角方法：先寫成待驗證計畫

**單視角**是一張正面片代表一次檢查；**雙視角**是同一次檢查的一張正面片與一張側面片共同代表它，仍對應一份報告。

兩張圖各自通過同一個固定的圖像 encoder，得到兩個已正規化的 512 維向量。逐項取平均，再正規化為一個向量，用來檢索同一個報告庫。這稱為「平均特徵融合」，白話就是合併兩張圖的數字摘要。需訓練的版本在融合後加 W，其他設定沿用單視角方案。

```text
正面向量 = normalize(圖像 encoder 的正面片輸出)
側面向量 = normalize(圖像 encoder 的側面片輸出)
融合向量 = normalize((正面向量 + 側面向量) / 2)

不訓練：融合向量直接與報告向量比較
訓練 W：normalize(W 融合向量) 與報告向量比較
```

這是方法說明，尚未加入現有程式。融合本身沒有新增可訓練參數；兩個視角共用同一套圖像權重。可在報告的方法圖使用 [模型總覽](../figures/model_overview.png)，並將右半部標為 planned extension，意思是「計畫中的擴充」。

## 3. 把 contrastive objective 說明白。

每個訓練 batch 有 B 組影像—報告。影像 i 與同一 study 的報告 i 是正配對；其餘 study 的報告作為非配對負例。模型要讓正配對在這些候選中取得較高分。

本方案先用單向 image-to-text contrastive cross-entropy。這與主要檢索方向一致，也沿用六週計畫的設計。CLIP 原始方法採雙向對比目標；寫作時說清楚本專題採用的方向即可。[CLIP 原文](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf)

**這串名詞可以拆開讀：**image-to-text 是「一張圖在一組文字中找答案」；contrastive 是要求原配對相對其他報告得分更高；cross-entropy 是用來衡量模型是否把分數集中到正確選項的損失。本專題這種對比損失也常稱 **InfoNCE**。TA 要你寫清楚自己採用哪個目標，並不要求你發明新 loss。

**相似度矩陣／對角線：**例如一批有 A、B、C 三組，便做一張 3 x 3 的分數表。列放圖像，欄放報告，`第 A 列、第 B 欄` 是圖像 A 對報告 B 的分數；A–A、B–B、C–C 位在左上到右下的對角線，是這批的正例。每列各自做一次三選一，最後取平均損失。

Technical Approach 的公式先用純文字寫，避免 Markdown 未支援數學排版時出現一串反斜線。以下是數學關係說明，不是可執行程式碼：

```text
u_i = normalize(W image_encoder(x_i))
v_j = normalize(text_encoder(t_j))
s_ij = dot(u_i, v_j)

p_i = exp(s_ii / tau) / sum_j exp(s_ij / tau)
loss = -mean_i(log(p_i))
```

| 符號 | 白話意思 |
|---|---|
| `x_i`、`t_j` | 第 i 張胸片、第 j 份報告。 |
| `image_encoder`、`text_encoder` | 兩個固定的編碼器。 |
| `W`、`normalize` | 要學的小層，以及把向量縮放成長度 1 的處理。 |
| `u_i`、`v_j` | 處理後的圖像向量與報告向量。 |
| `dot`、`s_ij` | 向量內積，以及圖 i 對報告 j 的相似度。 |
| `s_ii` | 圖 i 和它原配對報告的相似度。 |
| `tau` | 溫度參數，起點固定為 0.07。 |
| `sum_j` | 把同一 batch 的全部報告 j 所對應的值相加。 |
| `p_i` | 這一列分配給原配對報告的訓練用權重。 |
| `mean_i`、`loss` | 對這批圖像取平均，以及最後的訓練損失。 |

分子對應原配對，分母包含 batch 的全部報告。直觀上，就是要求每張圖在這 B 份報告中認出自己的配對。未來的雙視角版本把圖像 encoder 的單張輸出換成第 2.1 節的融合向量，再經過 W；其餘損失與負例規則相同。一組正側面片共同算一個樣本，不拆成兩個。

**不用硬背公式，可以這樣看：**先把每份報告的相似度除以 tau，再用 exp 把它轉成正數；正配對的值除以整列總和，得到分配給正確選項的訓練用權重。這一步就是 **softmax**。正確選項拿到的權重越小，負 log 後的損失越大。**Temperature／tau** 控制分差被放大到什麼程度；tau 越小，同樣的分差會更突出。這些訓練權重不能當成報告在臨床上正確的機率。

第一版 temperature 固定 0.07，batch size 從 64 開始。這些是初始工程設定，不是已驗證的最佳值。理解正配對與相似度矩陣後，就足以開始，不必先推導所有梯度。

## 4. 把 negative sampling 說明白。

每個 epoch 打亂 train studies，不放回地組成 batch；同一 study 在同一 batch 只出現一次。每張影像使用 batch 內其他 B - 1 份報告作為負例。例如 batch 有 64 組，一張影像就有 1 份正配對、63 份非配對負例。最後較小的 batch 按實際 B 計算；程式會把只剩一組的尾批合併到前一批，避免只有正例卻沒有負例。

這叫 in-batch negatives。負例只來自 train，validation／test 的報告不參與訓練更新。本週不增加額外負例庫或困難負例挖掘。

**Negative sampling** 是「決定拿哪些其他報告來比較」的規則；**in-batch negatives** 是直接使用這批已抽到的其他報告。**負例庫** 是另存一批報告供比較；**hard-negative mining／困難負例挖掘** 是刻意挑分數高、容易混淆的非配對報告。本題採前面的簡單規則就足夠。

「非配對」不一定代表臨床上不相關。不同人的報告可能都寫沒有急性異常，也可能有相同病徵。這會造成 false negatives，是標準配對 loss 的限制；先統計重複文本並在分析中討論即可。本週維持同一規則，不擴充特殊遮罩方法。

**False negatives 在此的意思：**A、B 是不同檢查，但兩份報告都說「無急性異常」。訓練把 B 當成 A 的負例，內容卻可能很接近，因此比較規則有歧義。這裡說的是負例選取問題，不是在說疾病漏診。**遮罩／mask** 則是把某些圖文組合排除在損失之外；本題不額外加這種規則。

訓練時的負例集合與評估時的 gallery 是兩回事：loss 用 batch 內報告，正式 R@K 要查詢整個固定 validation gallery。

## 5. 把 baseline comparison 說明白。

| 版本 | 做什麼 | 用途 |
|---|---|---|
| 隨機排序 | 將同一候選庫隨機排列，或報告明確標註的理論期望 | 評估流程與任務難度參考 |
| Frozen BiomedCLIP | 使用預訓練特徵直接算 cosine similarity，沒有 IU 適配 | 主要基準 |
| Frozen BiomedCLIP + W | 在同一特徵上訓練影像線性層 | 檢查 IU 適配的影響 |

最重要的比較是後兩者。它們必須使用相同 study split、影像、文字區段、token 截斷方式、gallery 和評估規則；主要改變只有是否訓練 W。

**Baseline comparison／受控比較：**baseline 是拿來比較的起點；受控表示盡量固定其他條件，才比較得出差異來自 W。**Frozen BiomedCLIP** 在這裡就是直接用固定特徵排序的基準。像這種把題目、答案與算分方式先固定的實驗設定，也常稱 **benchmark**。

milestone 先以完整 validation 作評估，test 留到最終實驗。每張 validation 影像查詢全部 validation study 的報告，每個 study 一個候選，原配對報告存在候選庫。記錄 query 數與 gallery 大小 N。

排名指標先報 Recall@1、Recall@5、Recall@10 和 median rank。用 validation R@5 選 W 的 checkpoint，不以 test 選設定。相同文本若同分，固定與答案無關的排序規則。

**Top-K、Recall@K、median rank：**top-K 是每張圖返回的前 K 份報告；Recall@K（R@K）是有多少張 query 的原配對進入前 K。假設 100 張圖有 30 張的原配對進前五，R@5 就是 30%。median rank 是把每張圖的原配對名次排好後取中位數，越小越好。**Ties** 是同分，應按固定規則排，不可偷偷讓答案優先。

你原 proposal 的 CheXbert 可保留為後續臨床相關的文字標籤分析：比較 query 的參考報告與檢索報告。若 milestone 未執行，明確放在 planned evaluation，不放進已完成結果。TA 認為指標方向合理，不代表這週必須一次完成所有指標。

**CheXbert／clinical agreement：**CheXbert 讀報告文字，標記某些病徵被肯定、否定、不確定地提到，或沒有提到。比較原報告與 top-1 報告的這些標籤，就是本題的臨床文字一致性分析。**F1** 同時考慮找到的陽性有多少符合參考、參考中的陽性又找回多少；**micro-F1** 是合併各病徵的對錯數再算，**macro-F1** 是先各算再平均有定義的病徵類別；**coverage** 說明有多少參考標籤可明確計分。它們不是影像診斷正確率。**Planned evaluation** 是接下來預計做的評估；**preliminary results** 則必須是現在已實際做出的初步結果。

### 5.1. 雙視角的公平比較如何寫進 milestone

以下是最終實驗的設計表，不是目前已完成的結果：

| 代號 | 輸入 | 額外訓練 | 要比較的重點 |
|---|---|---|---|
| A | 正面片 | 無 | 共同資料上的原模型基準 |
| B | 正面片 | W | 和 A 比，查看小層訓練效果 |
| C | 正面片 + 側面片 | 無，僅平均融合 | 和 A 比，查看不訓練時的視角效果 |
| D | 正面片 + 側面片 | W | 和 B 比，查看都有訓練時的視角效果；和 C 比，查看雙視角適配效果 |

**共同資料**指四個方法都使用同一批有可讀正面片、可讀側面片和可用報告的 study，再共用同一份分組切分。A/B 即使只讀正面片，也不能額外加入缺側面片的 study。每個 study 在 query 與候選報告庫都只算一筆。兩個視角的重複圖像都要檢查，避免跨 split。

B、D 各自從 identity 訓練 W，使用相同的初始超參數、seed 與調參預算，分別用 validation R@5 選 checkpoint。比較時固定報告區段、候選數 N、排名規則與指標，另提供同一候選庫的隨機排序參考。原單視角全量資料的 baseline 若保留，要單獨成表，不能和雙視角子集的分數直接混比。

milestone 優先交付可信的單視角 baseline。雙視角尚未完成實測時，把本節放在 Technical Approach／Next Steps，明寫「將比較側面片是否改善檢索」；有實測數字才移入 Preliminary Results。不能把「資訊更多」直接寫成「已提升準確率」。

## 6. 七天怎樣安排？

| 天數與建議投入 | 具體工作 | 當天完成標準 |
|---|---|---|
| Day 1，約 2–3 小時 | 建立報告空白框架；下載 IU 整理版；看 metadata；讀 CLIP／BiomedCLIP 方法重點 | 知道影像與報告如何對應；手動核對 10 組；有三項方法設計筆記 |
| Day 2，約 2–3 小時 | 建立模型環境；載入 BiomedCLIP；測少量影像與文字 | 成功取得兩邊的 512 維向量，記錄軟體版本 |
| Day 3，約 3 小時 | 先完成單視角清理與固定 group split；記錄未來雙視角共同資料的納入規則 | 有資料清單、實際數量表、快取特徵及雙視角比較計畫 |
| Day 4，約 2–3 小時 | 核對評估器；跑隨機與 frozen baseline；保存 top-3 案例 | 一張實際 validation 指標表，知道 N 與正例定義 |
| Day 5，約 2 小時 | baseline 穩定後，用一個 seed 嘗試 W 訓練；保存曲線與最佳 checkpoint | 若成功，有初步適配比較；若尚未成功，有具體診斷與目前狀態 |
| Day 6，約 3 小時 | 整理案例與限制；填入真實結果，寫入雙視角研究問題及比較設計 | 完整初稿，已完成結果與雙視角待做部分清楚分開 |
| Day 7，約 1–2 小時 | 依指定模板排版；核對結果、引用、作者與頁數；上傳 Canvas | 可正常開啟、圖表可讀、2–3 頁的最終 PDF |

每天先做表中的工作，讀文獻只補當天需要的部分。文獻閱讀本週控制在約 2 小時，避免到最後只剩背景介紹。

你貼的要求沒有明訂必須完成新模型訓練，因此可把真實的預訓練基準作為 preliminary results，並具體描述接下來的 W 適配。若流程順利，完成一次 W 訓練會讓方法比較更完整。

## 7. Day 1 到 Day 4 的操作順序。

先從 [IU 的 Kaggle 整理版](https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university) 查看來源與下載說明；下載後核對實際檔案，保留來源與版本紀錄。常見版本的兩個 metadata 檔是 `indiana_reports.csv` 與 `indiana_projections.csv`，不要假設每個版本完全一致。

用 metadata 的 uid 建立影像與報告對應。按 view 欄位保留 frontal；一個 study 多張 frontal 時，用固定檔名順序取一張。文字先固定 Impression 在前、Findings 在後，至少一段有內容。保留否定、左右側、數字與原始文字。

先核對 10–20 組再處理完整資料。統計處理前後 study 數、缺文字、缺影像、視角排除及重複影像。按 group 固定 70/15/15 切分並保存 seed。有 patient ID 時按 patient；只有 study uid 時，需核對資料來源，依原始一位病人一個 study 的收集設計說明隔離依據，不把未知病人身份寫成已驗證。[IU 原始收集論文](https://academic.oup.com/jamia/article-pdf/23/2/304/34147537/ocv080.pdf)

使用官方 checkpoint 附帶的 transform 與 tokenizer，encoder 設為 evaluation mode，用不記錄梯度的方式擷取並正規化 global embeddings。從小 batch 開始，特徵與 UID 必須一起保存。環境細節依六週計畫第 4 步處理。

**這句操作話的白話版本：**用模型指定的縮放、裁切與數值處理規則（transform）準備圖像，切到評估模式（evaluation mode），把整張圖或整份報告算成最後的摘要向量（global embedding）並存檔。不要拿局部小塊的 patch feature，或模型內部的 hidden state 中間結果，直接替代用來比較圖文的最終向量。「不記錄梯度」是提取時不保存反向計算紀錄，用來節省記憶體。

先用固定的 100–200 組 validation 子集除錯，再對完整 validation gallery 計結果。如果最後只完成子集，清楚標示為 pilot，列出實際 query／gallery 大小，不與完整 gallery 的分數直接比較。這也不能取代全資料的正式 split 與統計。

**Metadata、seed、pilot：**metadata 就是原 CSV 的配對與視角對照資料；seed 是固定隨機流程的起始設定，便於重做；pilot 是先用小規模試跑、檢查流程的實驗。從 100 份報告中找答案與從 500 份中找，難度不同，所以小規模分數不能直接當成完整結果。

用 5 個人工排名核對指標：正配對名次若為 1、2、4、6、10，R@1=20%、R@5=60%、R@10=100%、median rank=4。正式單一正例隨機排序的 R@K 期望為 K/N，假設 K 不超過 N。理論期望與實際隨機排序結果要分開標示。

保存數個 query 的影像、原配對報告、top-3 候選、相似度及原配對 rank。先固定抽樣，例如 seed 42 隨機抽 10 個 validation queries；報告可另外展示一個找回與一個未找回原配對的案例，說明選取方式。

## 8. Day 5 的訓練做到什麼程度？

只用一個 training seed，例如 42。先確認 identity W 重現 frozen baseline，再用少量文本不同的 train pairs 檢查 loss 和排名是否會改變。

完整 train 的初始設定沿用六週計畫：AdamW、learning rate 0.0001、weight decay 0.0001、特徵 batch size 64、temperature 0.07、最多 1000 次更新。保存 step 0，每 50 次更新用完整 validation R@5 評估；連續 5 次檢查未改善就停止，同分選較早 step。

記錄訓練 loss、validation R@5、最佳 epoch 與耗時。milestone 一次訓練只能作初步結果。舊計畫提到的三 seeds，是在同一資料切分下改訓練隨機順序、檢查波動；文字區段消融（ablation）是只改 Findings／Impression 的輸入、觀察結果變化。兩者已不屬於目前精簡程式的必做項目，這週先不增加。

Day 5 若 baseline 尚未可信，當天用來修資料與評估。Day 6 開始整理已有成果並寫報告，不再增加新模型。就算 W 未優於 frozen baseline，也保留真實結果並解釋可能的過擬合或固定特徵限制。

## 9. 2–3 頁報告怎樣分配？

使用課程提供的 [CVPR 2022 Overleaf 模板](https://www.overleaf.com/latex/templates/cvpr2022-official-latex-template/bphmxkmtqzjh)。這份連結由你提供，本次工具未能開啟其內容；先在瀏覽器確認能建立副本。先把參考文獻也計入三頁預算，若課程另有說明再調整。

| 部分 | 建議篇幅 | 內容重點 |
|---|---|---|
| Title / Authors | 約 0.1 頁 | 確切題目與所有成員 |
| Introduction | 約 0.3 頁 | 胸片報告檢索的目的，以及小層適配與加入側面片兩個研究問題 |
| Problem Statement | 約 0.45 頁 | 實際 IU 版本、正側面與文字處理、group split、共同資料、query/gallery、評估指標 |
| Technical Approach | 約 0.5 頁 | 固定 encoder、W、平均融合計畫、對比目標、batch 內負例、A/B/C/D 比較；圖中區分已實作與尚未實測部分 |
| Preliminary Results | 約 0.85 頁 | 已完成資料統計、真實 validation 表、1–2 個案例、限制；未實作的雙視角列為下一步 |
| References | 約 0.3 頁 | 實際使用的論文、權重與工具來源 |

合計約 2.5 頁，圖表與換行仍須實際排版調整。這是寫作提綱，不是可直接提交的報告正文。

Introduction 不需要長篇醫學背景。Technical Approach 不只列模型名稱，要直接回答 TA 的三個問題。Preliminary Results 明確區分已完成與計畫中，不把預期提升寫成測得結果。

結果表可先設以下欄位，待執行後填入；所有「待測」都只是工作標記：

| 方法 | R@1 | R@5 | R@10 | Median rank |
|---|---|---|---|---|
| 隨機排序 | 待測或標註理論期望 | 待測或標註理論期望 | 待測或標註理論期望 | 待測 |
| Frozen BiomedCLIP | 待測 | 待測 | 待測 | 待測 |
| Frozen BiomedCLIP + W | 完成訓練後填入 | 完成訓練後填入 | 完成訓練後填入 | 完成訓練後填入 |

正式提交時只放實際完成的比較，尚未跑的 W 放入下一步。表註要有 validation query 數、gallery N、原配對定義；W 若已跑，標明 training seed 與 checkpoint 選擇規則。

這張簡化表可用於初步單視角結果；現有統一 Notebook 的正式比較使用第 5.1 節共同資料上的 A/B/C/D 和視角欄，另列语义目标与融合的受控对比，不把不同候選庫的分數混在一起。

案例可分析：原配對未排第一但文字相同、否定詞相反、左右側不同、常見正常報告被反覆檢索。這些是可核對的文字現象，不要求你自行判斷胸片真實病灶。

## 10. 本週的優先順序與卡住時的處理。

最先確保資料對應與 split、接著取得 frozen baseline 與可信的評估、最後嘗試 W。雙視角本週先完成研究問題與公平比較設計；CheXbert、Grad-CAM、文字區段比較、多 seeds 與展示介面不擠進本週的必要實作。最終專題再完成計畫中的分析。

**Grad-CAM／grounding：**Grad-CAM 是針對某個模型分數，用梯度畫出相關圖像區域的熱圖；本題的分數是胸片與檢索報告的相似度。grounding 是希望這些區域對應報告描述的解剖位置或病灶。熱圖可以幫助檢查模型是否受背景影響，但沒有位置標註時不能證明定位正確。這是最終專題的分析項目，可以在 milestone 之後完成。

本機環境一個工作時段仍無法進行模型推論，就先改用 Colab 測官方範例並擷取固定特徵；將成功的環境版本與特徵保存。特徵擷取顯存不足就減小 batch，影像與文字分開處理。

若 Day 4 只有少量推論、尚無正式指標，Day 5 優先補齊固定 gallery 的評估，不急著訓練。若只能得到 pilot 結果，報告中如實寫規模、完成的工作及目前阻礙。

如果到最後仍未跑出結果，就具體說明已完成的資料檢查、哪一步成功、哪一步失敗及下一個驗證步驟；這會少一項重要的實驗證據，不能用文獻中的數字補成自己的結果。

今日先完成：取得資料與核對 10 組、記下 TA 的三項方法設計、建立有五個指定部分的報告空白框架。明天目標是能載入模型並取出少量特徵。

## 11. 提交前逐項確認。

- [ ] 2–3 頁，使用課程指定模板，作者列齊。
- [ ] 說明實際資料版本、清理數量、group split 與病人隔離依據。
- [ ] 說明 query、gallery、正配對與候選數 N。
- [ ] Technical Approach 回答 loss、negative sampling、baseline comparison。
- [ ] 寫入「加入側面片後，是否比只用正面片找得更準」，並交代共同資料與固定候選庫的比較方法。
- [ ] 雙視角尚未完成實測時，方法圖、文字與表格均標為計畫，不寫成已完成結果。
- [ ] 明確區分 frozen baseline 與 IU 上學習的 W；沒有把外部預訓練說成自己訓練。
- [ ] 至少有已完成工作的實際證據；所有數字都能對應紀錄。
- [ ] 已完成與計畫中清楚區分；沒有預填或借用別人的結果。
- [ ] 圖表在正常 PDF 縮放下可讀，引用能對上使用的方法與資料。
- [ ] 說清楚目前限制及下一步，test 尚未用來選參數。
- [ ] 在 Canvas 核對提交規定、確切截止時間與上傳後的 PDF。

本文件只新增計畫與方法解釋，沒有執行資料下載、模型推論或訓練，也沒有替你填寫任何實驗結果。
