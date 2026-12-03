# IC-SWPL Qwen移植 進捗

更新日: 2026-12-04 JST

## 完了

- [x] 目標リポジトリを取得しHEAD・作業差分を確認。HEADは引き継ぎ指定 `0d149df4063adb6cdfffd3af96b493834c73b3f4` と一致、開始時の差分なし。
- [x] README、Qwen RUNBOOK/PROTOCOL/IMPLEMENTATION/READINESS_AUDIT/VERIFICATION、実装・設定・テストを監査。
- [x] Colab用5段階Notebookを追加。Notebookは既存CLIを呼ぶ薄い層とし、確認試験の明示ゲートとDrive保管を記載。checkpointのcommit/code hash照合により未コミットColab変更が後の復元を妨げ得る注意も記載。
- [x] Colab実行環境のPython/GPU/VRAM/CUDA/driver/パッケージ/RAM/ディスクとモデル・データrevision・設定hashを記録する補助コードを追加。
- [x] Driveへの成果run複写でファイルSHA-256を照合し、uploading一時名から完成名へ切替える処理を追加。
- [x] setup script/preflightのruntime provenance記録とBF16対応状況の報告を整備。
- [x] Windowsでmatrix dry-runを生成してもColab/Linux向けPOSIXパスを出力。
- [x] 研究上の恒久ルールとゴールを `AGENTS.md` / `GOAL.md` に記録。
- [x] `experiments/qwen` からオフラインテスト31件PASS（resume検査2件を追加）、Python compileall、Notebook JSON、補助Python構文、最小計算量dry-run、`git diff --check` を確認。
- [x] Ubuntu WSLで `bash -n experiments/qwen/setup_env.sh` PASS。Windows checkoutのCRLFでbashが失敗することを発見し、`.gitattributes`でシェル・Python・NotebookをLF固定。

## 未完了・未実施

- [ ] Colabで候補依存関係を解決・lock・installし、pip checkとpreflightを実行。
- [ ] Notebookを実際のColabランタイムで通す。現在の候補pin（torch 2.6.0 cu124、Transformers 4.52.4）が有効なColab runtimeと互換か未確認。
- [x] optimizer update単位でmodel/controller、optimizer、step、Python/NumPy/PyTorch/CUDA乱数、データ順序/cursor、config/base/data/code hash、学習ログ位置/hashを世代別atomic checkpointへ保存。schedulerは現状未使用。
- [x] checksum付きcheckpoint、atomic latest pointer、復元時のprovenance/log検証、失敗runから新規runへ続けるCLIを実装。
- [x] 小型人工モデルの8 update連続実行と3+5 update中断再開で重み完全一致を確認。破損checksumと異なるprovenanceの拒否を検査。
- [ ] GPU上のQwen F1統合検査、BF16/FP32数値検査、VRAM・時間実測。
- [ ] F2最小開発試験、F3開発実験、計測に基づく確認計画と研究者承認、F4/F5確認試験。
- [ ] 実結果に基づく図表、RESULTS.md、LIMITATIONS.md、論文原稿と再現報告。

## 検証上の注記

- 起動時にリポジトリ直下からpytestを実行すると、既存テストの `src` importが失敗した。RUNBOOKどおり `experiments/qwen` をcwdとして実行した結果は29件PASS。
- WSLにはpytestが未導入のためLinux側のテストsuiteは未実行。Windows Python側では31件PASS。WSL/Linuxで依存lock・統合検査も未実施。
- GPU・モデル・実験データへのアクセスはこの準備作業では行っていない。GPU実験・データ取得は研究者の明示承認と予算確認を待つ。
- GPU上の長時間中断・Drive上での復元・CUDA RNG topologyをまたぐ再開は未検証。完全一致保証は現段階では同一CPU backendの人工モデル試験に限る。
