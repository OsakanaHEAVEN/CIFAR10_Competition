# CIFAR-10 Classification Competition

授業課題として配布されたAlexNetから出発し、CIFAR-10の分類精度向上を目指したプロジェクト。モデル選定・学習・推論・高速化の試行錯誤を記録する。

**最高検証精度：99.78%（4,989/5,000、誤分類11枚）**。公式訓練データ45,000枚・検証5,000枚に分割した開発実験の結果であり、公開する50,000枚全量学習版の公式Test Accは未測定。

## 最終採用構成の工夫

| 工夫 | 目的・実装 |
| --- | --- |
| 異種アンサンブル | 教師ありViT-L/16、ConvNeXt-Large、自己教師ありDINOv2-L/14の特徴表現の差を利用して誤りの補完を図る。 |
| 入力解像度 | 訓練データ由来の統計で正規化し、モデル内で32×32から224×224にbicubic補間する。 |
| 微調整 | ViT系のLLRD、DINOv2のCLSと平均パッチ特徴の連結（2048次元）・LP-FT、warmupとcosine減衰。 |
| 拡張の段階制御 | RandAugment・RandomErasing、DINOv2ではMixup/CutMixを利用。ConvNeXt継続学習とDINOv2終盤では強い拡張を停止し、label smoothingを0.05に弱める（Clean-Tail）。 |
| 推論 | ViT-LとDINOv2-Lの原画像・水平反転の確率を平均し、ConvNeXt-Lの通常推論と4:2:3の対数確率融合を行う。 |
| 安定化・効率 | EMA、fused AdamW、foreach EMA、BF16 AMP、DINOv2の勾配蓄積を使用。 |
| 全量学習 | 開発で固定した更新数を維持して公式訓練データ50,000枚で再学習する。 |

モデルID：`vit_large_patch16_224.augreg_in21k`、`convnext_large.fb_in22k`、`vit_large_patch14_dinov2.lvd142m`。

融合式（P=ViT-Lの2-view平均、Q'=継続学習後ConvNeXt-L、S=DINOv2-Lの2-view平均）：

$$p=\operatorname{softmax}\left(\frac{4\log P+2\log Q'+3\log S}{9}\right)$$

## 試行錯誤と採否判断

| 実験 | 内容 | 開発時Val Acc | 採否・知見 |
| --- | --- | ---: | --- |
| 初期 | 配布AlexNet | 75.27%（バッチ平均） | 基準 |
| 基礎改善 | optimizer再生成修正、BN、学習率制御、拡張、SGD | 85.04% | 基礎改善 |
| EXP-010 | ImageNet事前学習ResNet50 | 89.88%（バッチ平均） | 転移学習へ |
| EXP-012 | ViT-S/16・224px | 98.84% | 高精度化 |
| EXP-013/015 | ViT-B/16・LLRD等 | 99.28% | 大型化 |
| EXP-014 | ConvNeXt-B | 99.46% | 異種モデル候補 |
| EXP-016 | ViT-B・ConvNeXt-Bの確率平均 | 99.48% | 融合の改善を確認 |
| EXP-017/018 | Swin-Bを追加 | 99.44% | 不採用 |
| EXP-021/022 | ViT-L＋ConvNeXt-L、TTA・2:1確率平均 | 99.68% | 第1段階最高 |
| SP-001/002 | プロファイリング、fused AdamW、torch.compile | — | fused採用、compile見送り |
| E0 | 対数確率融合 | 99.70% | 採用 |
| E1 | ConvNeXt-L継続学習・Clean-Tail | 99.72% | 採用 |
| E2 | DINOv2-LとSigLIPの凍結特徴比較 | 99.60%（DINOv2 probe） | DINOv2採用（45k OOF 99.47%） |
| E3 | DINOv2のLP-FT | 99.72%（単体） | 採用 |
| E3 Slot 7 | 3モデルの4:2:3対数確率融合 | **99.78%** | 最終開発構成 |
| E4 | Multi-Scale 6-view TTA | 99.76% | 不採用 |
| 追加CPU比較 | DINOv2反転TTA除去／ConvNeXt除去 | 99.76%／99.66% | 不採用 |

初期のバッチ平均精度と後期の画像単位精度は集計方法が異なる。OOFとValも異なる母集団である。Clean-Tail導入時のNLL低下は実測されたが、複数条件を同時に変更しており個別の因果効果は分離できていない。短時間の高速化検証は精度の完全同等性の証明ではない。

### 融合重みの安定性診断

対数確率融合のクラススコアが融合重み $\alpha$ に関する一次関数になる性質に着目した。

$z_k(\alpha)=(1-\alpha)\log C_{\mathrm{cur},k}+\alpha\log S_k$

クラススコアの交点から予測ラベルが変わり得る重みを求め、区間単位で精度を評価する方法を設計案として検討した。

実際のE4検証では、保存済みの検証予測に対して $\alpha=0,0.01,\ldots,1$ の101点をCPUで評価し、誤分類数とNLLを記録した。最少誤分類数は11枚（Val Acc 99.78%）で、その最小値を取る走査点の両端は0.29と0.34だった。事前に定めた $\alpha=1/3$ でも99.78%を達成したため、採用済みの融合比率を維持した。

この診断は重みを後から最適化するためではなく、固定した重みの周辺における検証精度の感度を調べるために実施した。交点を厳密に列挙する区間探索の実行は確認できておらず、走査点の間を含む連続区間の精度や未知データに対する頑健性は保証しない。

## 実行方法・公開版の位置付け

- `CIFAR10_Final.ipynb` をColab等のCUDA・BF16対応GPU環境で開く。L4環境を想定。timm 1.0.31を使用し、PyTorch/torchvision等は環境に合わせる。
- 学習更新数：ViT-L 5,632、ConvNeXt-L 7,040＋2,112、DINOv2-L 704＋4,928。最終モデルは `tut3-model.pt` に保存する。
- 公式テストはデフォルトで無効。全量学習終了後、明示的に末尾セルの `RUN_FINAL_TEST=True` に設定した場合のみ実行する。
- 開発報告のL4学習・推論時間見積もりは約5.1時間。公開版そのものは未実行であり、完走・精度を保証しない。
- 公開用に元のモデル定義と学習セルを取り出し、学校配布の説明・可視化セル、Drive依存、履歴ID、不要な再評価を除去した。データ準備・公式評価相当処理を公開用に整理したため学校提出物そのものではない。公開版の公式評価相当処理は元のバッチ平均方式を維持する。元の提出用ファイルは変更していない。
- データセット、学習済み重み、学校資料、個人情報を同梱しない。コードと利用する外部モデルの配布条件は別途確認すること。

## 参考文献

- [How to train your ViT?](https://arxiv.org/abs/2106.10270)
- [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545)
- [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193)
- [Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution](https://arxiv.org/abs/2202.10054)
- [mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412)
- [CutMix](https://arxiv.org/abs/1905.04899)
- [Fixing the train-test resolution discrepancy](https://arxiv.org/abs/1906.06423)（Clean-Tailと同一手法ではなく関連する着想）

DINOv2原著はCIFAR-10の直接事前学習なし（Table 18）および評価データとの近重複除去（Appendix A.3）を報告している。検索利用の詳細、完全な非混入は独立に証明していない。
