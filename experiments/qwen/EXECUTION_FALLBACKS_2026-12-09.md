# Qwen3-4B GPU実行先の選択肢（2026-12-09確認）

この文書は、Colab CLIがGPUを割り当てない場合の実行先選択を支援する。記載価格は公式公開ページの表示を使った概算で、availability、checkout時の最終価格、利用者の税、永続disk/network等を含む確定見積もりではない。GPU VM・課金・Colab CUを新たに開始していない。

## 実験側の容量条件

- 対象は固定revisionのQwen3-4B、BF16基準重みの保存サイズは約8.06 GB、対象`layers.14.mlp.down_proj.weight`は24,903,680座標。これらは重み・対象行列の値であり、backward、optimizer、activation、CUDA workspaceを含むピークVRAMではない。
- 24 GB GPUで動作する可能性を排除はしないが、十分性を示す実機profileがない。初回F1/profileでは48 GB GPUがより余裕のある候補と推定する。OOMが起きないとの保証ではなく、実行後にピークVRAM・runtime・GPU型番を記録して判断する。
- ColabのGPU型番とavailabilityは動的で、CUが残っていても割当保証ではない。過去の割当失敗を繰り返し自動再試行しない。旧Colab予算scopeは期限切れとして扱い、再利用しない。

## 現在の候補

| 経路 | 公開仕様・表示価格 | 4時間の単純計算 | 利点と制約 |
|---|---|---:|---|
| Google Compute Engine G2 `g2-standard-12` | 1×L4 (24 GB)、12 vCPU、48 GB host RAM。VM全体の表示価格 $1.000416/h | 約$4.01 | Google Cloud内でzoneとGPU quotaを確認できる。GPU quota、billing、zone capacityが必要。VM価格以外のdisk/networkは別途確認。24GB GPUなのでfitは未確認。|
| Lambda Cloud A6000 | 48 GB VRAM、公開表示 $1.09/GPU-h、first-come access、価格に税別 | 約$4.36 + 税 | 24GB機より大きなVRAM余裕がある。アカウントと空き容量が必要で、first-comeのためavailabilityは保証されない。|
| Lambda Cloud A100 PCIe | 40 GB VRAM、公開表示 $1.99/GPU-h、価格に税別 | 約$7.96 + 税 | data-center GPUと40GB VRAM。A6000より公開価格が高く、availabilityもfirst-come。|
| Runpod L4 | 24 GB VRAM、料金ページの表示 $0.69/h | 約$2.76 | 公開価格の候補。料金ページのcloud tier・region・storageのcheckout明細を開始前に確認する。24GB fitは未確認。|

Googleの料金ページはG2をGPU、vCPU、memory等を含むVM全体の価格として説明する。4時間換算は`hourly × 4`のみで、disk・network・税などは含めない。LambdaはGPU-h価格を公開し、税別・first-comeを明記している。Runpodの一覧表示は実際のdeployment checkoutで条件を再確認する。

## 実行順の提案

1. 追加課金を避けるなら、新scope承認後にColab CLIで専用GPUの割当を一度だけ試す。失敗時は連続retryせず、CU残高が原因と決めつけない。
2. 4Bでprofileを通す可能性を優先し、課金上限が承認されたら、48 GB級のA6000または同等容量を第一候補にする。Lambdaの公開A6000料金なら4時間のGPU料金単純計算は$4.36+税。実際の時間はprofile前には見積もれない。
3. Google Cloudを使う場合はG2 L4のregion/global GPU quotaとbillingを事前確認する。Colab Marketplace経路はColabの動的制限を避けるが、GCP quota/capacity、VM lifecycle、課金管理が必要。GPU VMを起動したままにしない。
4. 実行先が決まっても、現行コードcommitで依存/driver/CUDAの実機preflight、F1、profile、profile decision、minimum trainingの順を守る。GPU型番、VRAM、CUDA/PyTorch、host RAM、disk、revision、commit、時間、請求実額を記録する。

## 公式資料

- [Google Colab FAQ: resource limits and GCP options](https://research.google.com/colaboratory/faq.html)
- [Colab on GCP Marketplace: GPU quota and VM lifecycle](https://research.google.com/colaboratory/marketplace.html)
- [Google Cloud accelerator-optimized VM pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized)
- [Google Cloud GPU machine specifications](https://docs.cloud.google.com/compute/docs/gpus/)
- [Lambda GPU instances and pricing](https://lambda.ai/instances)
- [Runpod GPU pricing](https://www.runpod.io/pricing)
