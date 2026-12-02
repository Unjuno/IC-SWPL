# IC-SWPL follow-up 再現手順 — 2026-12-02

この文書は `experiments/followup_20261202` の実行、保存結果の再検証、中断後の再開を説明します。研究条件は `PROTOCOL.md`、確認試験の判定条件は `ANALYSIS_PLAN.md` に固定されています。ここに記載するコマンドは、その条件を変更しません。

## 1. 必要なソースと実行環境

新しいフォルダだけでは実行できません。旧実験の `core.py`、`run_pilot.py`、`EXECUTION_PROTOCOL.md` と、旧実験の保存状態が必要です。旧ソースの参照コミットは `0608772538917e0b64f17a892a4b34e08ffb3866`、リポジトリ内の場所は `experiments/continuous_pilot_20261129` です。旧ファイルを現在の内容に置き換えて実行する場合も、以下のハッシュと一致している必要があります。

| 依存ファイル | SHA-256 |
|---|---|
| 旧 `core.py` | `dc767ce448555751ca2e2c59a399bc040d957f6c67f01ba2200e257431ab56b5` |
| 旧 `run_pilot.py` | `9fcc436b68f28312987bdebee3c54657092e1a9dfb5859284d9d4be50639d859` |
| 旧 `EXECUTION_PROTOCOL.md` | `0d178bc3957374a717c58afb0d9674d7e83f67240ce066486b8bf0d69eb09ec9` |
| 新 `structured_core.py` | `835ee2a555446db17ebd78e3a16a51e2f65c4b01482cf9a2e08629b48bc9eb88` |
| 新 `run_extension.py` | `3ffd80f13aa833dc041d6c01b12f8d2977eddd7dbb50e8ea053e40e2b4c6bcdd` |
| 新 `PROTOCOL.md` | `cff37a14a69233577c202e8b64a6b2cfeaa005e478c3e71dba19dab50fe4dcf6` |

実際の実験で使用した環境は次のとおりです。

| 項目 | バージョン・条件 |
|---|---|
| Python | 3.12.16 |
| NumPy | 2.3.5 |
| SciPy | 1.17.0 |
| pandas | 2.2.3 |
| matplotlib | 3.10.8 |
| threadpoolctl | 3.6.0 |
| 数値計算 | CPU、NumPy の float64 |
| 学習バッチ | 64 入力 |
| 学習時の乱数標本 | 確率的方式は 1 入力あたり 4 標本 |
| 検証時の乱数標本 | 確率的方式は 1 入力あたり固定 16 標本 |
| 並列化 | 4 worker、各 worker の BLAS thread は 1 |

PyTorch、GPU、外部データセット、言語モデルの重みは使用しません。標準化は train データだけから計算します。異なる BLAS、CPU、NumPy の組み合わせでのビット単位の一致は保証しません。保存 ZIP の一致は配布物の同一性を確認するもので、別マシンで再学習した ZIP の一致を要求するものではありません。保存物には実測時間も含まれます。

## 2. 推奨する作業レイアウト

**配布チェックポイントを変更せずに検証・再開するには、元のフォルダ名を保った独立作業コピーを使用します。** リポジトリのルートから、以下の 2 つの絶対パスを自分の環境に合わせて設定してください。

```bash
export ICSWPL_REPO="$PWD"
export ICSWPL_WORK="/absolute/path/to/icswpl_reproduction_20261202"
export ICSWPL_ARCHIVES="/absolute/path/to/downloaded_archives"

python3 - <<'PY'
import os
import shutil
from pathlib import Path

repo = Path(os.environ['ICSWPL_REPO']).resolve()
work = Path(os.environ['ICSWPL_WORK']).resolve()
assert not work.exists(), 'Choose a new work directory; existing work is not overwritten.'
pairs = [
    ('continuous_pilot_20261129', 'icswpl_pilot_v1'),
    ('followup_20261202', 'icswpl_followup_20261202'),
]
for source, destination in pairs:
    assert (repo / 'experiments' / source).is_dir(), source
work.mkdir(parents=True)
for source, destination in pairs:
    shutil.copytree(
        repo / 'experiments' / source, work / destination,
        ignore=shutil.ignore_patterns('__pycache__', '.venv'),
    )
print(work)
PY
```

作業ディレクトリ直下に `icswpl_pilot_v1` と `icswpl_followup_20261202` が並びます。新フォルダはソースだけでなく、公開された `manifests/`、CSV、検証記録、計画書を含むフォルダ全体をコピーします。後述の軽量な再検証経路では、それらと別配布の NPZ 配列を組み合わせます。

Python 3.12.16 が利用できる環境で、依存関係を準備します。

```bash
python3.12 -m venv "$ICSWPL_WORK/.venv"
. "$ICSWPL_WORK/.venv/bin/activate"
python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 matplotlib==3.10.8 threadpoolctl==3.6.0

python - <<'PY'
import importlib
import platform
print('Python', platform.python_version())
for name in ['numpy', 'scipy', 'pandas', 'matplotlib', 'threadpoolctl']:
    print(name, importlib.import_module(name).__version__)
PY

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd "$ICSWPL_WORK/icswpl_followup_20261202"
```

### リポジトリ内で直接実行する場合のパス

新しいソースは `Path(__file__).resolve().parent` を自分のフォルダとし、その親にある `icswpl_pilot_v1` を探します。新規学習を公開フォルダ内で実行する場合は、リポジトリのルートから次の旧フォルダ用リンクを作成できます。

```bash
ln -s continuous_pilot_20261129 experiments/icswpl_pilot_v1
```

旧 ZIP の展開先は `experiments/continuous_pilot_20261129` です。このリンク経由でも同じ `results/` が参照されます。

さらに、配布済みチェックポイントの出所パスには `icswpl_followup_20261202/results/...` が保存されています。配布結果を公開フォルダ内で再検証する場合は、こちらの互換リンクも必要です。

```bash
ln -s followup_20261202 experiments/icswpl_followup_20261202
```

リンクが既にある場合は、既存の参照先を確認してください。この方法は配布物の検証に使えますが、配布済み状態からの学習再開には上の独立作業コピーを使ってください。学習ドライバは出所のパス文字列まで一致を確認するため、`followup_20261202` と `icswpl_followup_20261202` の表記差を同一視しません。また、新フォルダ自体を別の場所にリンクしても、`resolve()` は実体側の場所を使います。必要な旧フォルダのリンクは実体側の親に置く必要があります。

## 3. 配布アーカイブの復元

アーカイブの保存・取得状態は `ARTIFACTS.json` を確認してください。今回のZIPは作成・ハッシュ確認済みですが、永続保存の呼び出しがサービス側エラーで終了したため、新ZIPの永続的な取得先は未確定です。実行時の作業コピーを取得できる場合に、以下の復元手順を使用できます。

旧 156 チェックポイントの ZIP は、学習継続と独立検証の両方に必要です。

| 配布ファイル | バイト数 | SHA-256 |
|---|---:|---|
| `IC-SWPL_continuous_pilot_checkpoints_20261129.zip` | 155584441 | `f0871f4e242c52cce69c464a4dfa9ad0de57e803cb5979770f529ab8c10d19e2` |
| `IC-SWPL_followup_training_20261202.zip` | 128541363 | `a6446757c8770e163f2b520592925e1b2d0dd33a91d9e4d74ab0f286690c0924` |
| `IC-SWPL_followup_evaluations_20261202.zip` | 284089233 | `95441999144f8257bdfb144690110ae8d05b505af122a43df7283e50993685a9` |

旧アーカイブの参照メタデータは旧フォルダの `CHECKPOINT_ARCHIVE.json` です。旧 ZIP にはルート直下の `results/`、`CHECKPOINT_MANIFEST.json`、`README.txt` が入っています。`results/` をさらに `results/` の中へ展開しないでください。全 156 件を復元します。今回使う四次・正弦の一部だけを取り出すと、旧保存状態の受入検査が件数不一致になります。

新 training ZIP には 356 チェックポイントと 58 個のデータファイル、`TRAINING_CHECKSUMS.json` が入っています。新 evaluation ZIP には評価・機構診断の配列と評価グループの記録、`EVALUATION_CHECKSUMS.json` が入っています。ソース、全体の manifest、集計 CSV は公開フォルダ側のファイルと組み合わせます。

以下の復元処理は ZIP 全体と内部の個別ファイルのハッシュを確認します。既存ファイルと内容が異なる場合は停止し、異なる実験の出力を混ぜません。

**新しく学習し直す経路**では旧 ZIP だけを復元します。

```bash
export ICSWPL_RESTORE_FOLLOWUP=0
```

**配布済み結果を再検証する経路**では 3 つの ZIP を復元します。

```bash
export ICSWPL_RESTORE_FOLLOWUP=1
```

どちらかを選んでから、次を実行します。

```bash
python - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import zipfile

work = Path(os.environ['ICSWPL_WORK']).resolve()
archives = Path(os.environ['ICSWPL_ARCHIVES']).resolve()
plan = [(
    'IC-SWPL_continuous_pilot_checkpoints_20261129.zip',
    'f0871f4e242c52cce69c464a4dfa9ad0de57e803cb5979770f529ab8c10d19e2',
    work / 'icswpl_pilot_v1', 'CHECKPOINT_MANIFEST.json',
)]
if os.environ.get('ICSWPL_RESTORE_FOLLOWUP') == '1':
    plan += [(
        'IC-SWPL_followup_training_20261202.zip',
        'a6446757c8770e163f2b520592925e1b2d0dd33a91d9e4d74ab0f286690c0924',
        work / 'icswpl_followup_20261202', 'TRAINING_CHECKSUMS.json',
    ), (
        'IC-SWPL_followup_evaluations_20261202.zip',
        '95441999144f8257bdfb144690110ae8d05b505af122a43df7283e50993685a9',
        work / 'icswpl_followup_20261202', 'EVALUATION_CHECKSUMS.json',
    )]

for filename, expected_sha, destination, manifest_name in plan:
    archive_path = archives / filename
    with archive_path.open('rb') as stream:
        actual_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    assert actual_sha == expected_sha, f'Archive digest differs: {filename}'
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None, f'ZIP CRC check failed: {filename}'
        manifest = json.loads(archive.read(manifest_name))
        for entry in archive.infolist():
            target = (destination / entry.filename).resolve()
            assert target.is_relative_to(destination.resolve()), entry.filename
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            payload = archive.read(entry)
            if target.exists():
                assert target.read_bytes() == payload, f'Existing file differs: {target}'
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
        for row in manifest['files']:
            target = destination / row['path']
            assert target.stat().st_size == row['bytes'], row['path']
            with target.open('rb') as stream:
                actual_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
            assert actual_sha == row['sha256'], row['path']
        for source_name, expected in manifest.get('source_sha256', {}).items():
            with (destination / source_name).open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            assert actual == expected, f'Source digest differs: {source_name}'
    print('Verified and restored:', filename)
PY
```

## 4. 全学習を実行する経路

旧アーカイブを復元し、新実験の `results/` がまだない作業コピーで実行します。まず実装の受入検査を行います。検査は小モデルの独立 forward・勾配照合、optimizer の分割実行・保存復元、旧保存状態の出所と整合性を確認し、`checks/implementation_acceptance.json` を生成します。このファイルの成功状態とソースハッシュが一致しなければ学習ドライバは動きません。

```bash
cd "$ICSWPL_WORK/icswpl_followup_20261202"
python verify_extension.py --acceptance
python run_extension.py --stage continuation --workers 4
python run_extension.py --stage strong --workers 4
python run_extension.py --stage structure --workers 4
python run_extension.py --stage confirmation --workers 4
```

`strong` は `continuation` の B 16k 保存状態に依存します。`structure` の後の評価は `continuation` の保存状態も参照します。上の順序で全件を実行してください。

| stage | seed | 学習軌跡数 | 保存チェックポイント数 | この追加実験での更新回数 |
|---|---|---:|---:|---:|
| continuation | 100–102、2 task | 30 | 60 | 360000 |
| strong | 100–102、2 task | 24 | 24 | 96000 |
| structure | 100–102、2 task | 36 | 72 | 288000 |
| confirmation | 200–219、2 task | 200 | 200 | 800000 |
| 合計 | — | 290 | 356 | 1544000 |

continuation は旧 4k の**最終状態**から、Adam の大域 step と RNG を保って 8k・16k へ進みます。元の選択済み状態と検証履歴も保持します。strong は 16k の予算内で選ばれた B を新しい基準にし、追加方式を新規 4k 学習します。structure は旧 B を固定して独立・rank 4 update・rank 8 update を 4k・8k まで学習します。確認試験は事前固定した full 方式だけを新しい 20 seeds に適用します。開発段階の成績によって確認条件を変更しません。

学習ドライバは train と val を用い、test の性能計算は行いません。確認 200 軌跡が全て完了する前に確認試験の test 評価を始めないでください。

### 完了後の評価・独立検証・解析

```bash
python verify_outputs.py --stage all --workers 4
python evaluate_extension.py --self-check
python evaluate_extension.py --stage all --workers 4
python verify_outputs.py --stage all --evaluations --workers 4
python verify_outputs.py --final
python analyze_extension.py --verification checks/output_verification.json
```

最初の `verify_outputs.py` は、保存状態と選択済み val 性能を独立実装で照合します。`evaluate_extension.py --stage all` は全 stage の manifest が完了していることを確認してから IID・OOD test を読みます。主指標は 1 回の推論の損失の期待値です。32、64、128、256 回の乱数反復は、その期待値と paired MC 誤差を推定するためのもので、推論で複数予測を平均する方式への変更ではありません。

次の独立検証は保存された全評価配列を再計算し、最後の `--final` が CSV の一致と確認判定を点検して `checks/output_verification.json` を出力します。解析はこの出力と実際のファイルの対応を確認します。検証を省略した解析では主判定は `UNCERTAIN` になります。

### 既存 3 seeds の機構診断

こちらは旧学習済み状態の train・val に対する追加診断で、新規学習や test による条件選択は行いません。

```bash
python mechanism_probe.py --workers 4
python verify_extension.py --mechanism
```

出力は `mechanism/` と `checks/mechanism_independent_audit.json` です。入力依存の分布を縮小した曲線と、全入力に同じ重みを適用する方向の損失断面を別に記録します。

## 5. 配布済み結果を再検証する経路

3 アーカイブを復元した推奨レイアウトで、次を実行します。新たな学習はしません。公開された集計 CSV・manifest と復元配列をそのまま照合します。

```bash
cd "$ICSWPL_WORK/icswpl_followup_20261202"
python verify_extension.py --acceptance
python verify_extension.py --mechanism
python verify_outputs.py --stage all --workers 4
python verify_outputs.py --stage all --evaluations --workers 4
python verify_outputs.py --final
python analyze_extension.py --verification checks/output_verification.json
```

評価自体を計算し直す場合は、先に `python evaluate_extension.py --self-check`、続いて `python evaluate_extension.py --stage all --workers 4` を実行し、その後に評価の独立検証・最終検証・解析を再実行します。評価コードは既存評価を自動で省略せず、指定 stage の結果を再計算します。

## 6. 中断後の再開と保存状態の意味

中断した stage と同じコマンドを再実行します。例えば structure の途中で中断した場合は次です。

```bash
python run_extension.py --stage structure --workers 4
```

完成済みの保存状態は、ソース、データ、モデル仕様、固定基準、上限、Q、係数の shape、出所情報が一致するときだけ再利用します。8k まで必要な軌跡で 4k 保存があれば、4k の `final_phi`、Adam、RNG から続けます。保存されていない予算区間の途中からは再開しません。例えば 4k 保存後の 6k で停止した場合、最後の 4k 保存から 8k まで再計算します。学習ドライバの予算途中の状態を 100 step ごとに自動保存する機能はありません。

ソースや出所が不一致の場合は停止します。検証記録やチェックポイントのハッシュを書き換えて再利用しないでください。条件を変更する新実験は別の作業フォルダと計画で実行します。

| 保存フィールド | 意味 |
|---|---|
| `phi` | その予算までの val で選ばれた状態。test 評価に使用 |
| `final_phi` | 予算末尾の optimizer の状態。継続学習に使用 |
| `initial_phi` | その学習軌跡の初期状態 |
| `best_step` | 選択済み状態の学習 step |
| `step` | 保存予算の最後の step |
| `adam_m`, `adam_v`, `final_rng` | 最後の状態からの継続に必要な情報 |
| `theta0` | 追加方式の固定基準。B では初期基準であり、学習済み B そのものではない |
| `caps`, `basis_Q` | 実際に使用した絶対上限と、固定された共有方向 |

保存名の `budget16000` は 16k まで学習したことを表します。選択された `phi` が 16k の最終状態であるとは限りません。B の評価には選択済み `phi` を用います。

## 7. 確認すべき出力と解釈

| 出力 | 完成時に確認する内容 |
|---|---|
| `manifests/*.json` | 4 stage とも `complete: true`、計 290 軌跡・356 保存状態 |
| `checks/implementation_acceptance.json` | 現在の学習ソースに対応する実装受入結果 |
| `checks/checkpoint_verification_all.json` | 356 保存状態の独立照合 |
| `checks/evaluation_verification_all.json` | 70 評価グループ、440 モデル行に対応する独立照合 |
| `checks/output_verification.json` | 全体の出所・CSV・確認判定を結び付けた最終検証 |
| `evaluations/all_models.csv` | 440 行。各行に IID・OOD の測定値を保存 |
| `evaluations/paired_comparisons.csv` | 2264 行。比較差、MC 誤差、精度判定を保存 |
| `evaluations/state_probes.csv` | 1320 行。初期・選択・最終状態の診断 |
| `analysis/primary_decisions.csv` | 事前固定した IID の 8 比較 |
| `analysis/SUMMARY.json` | 判定、前提、入力ハッシュ、精度不達数 |

`FAIL` は定義した実用的な改善幅に対する不成立です。損失が必ず悪化した、あるいは方法全体が不可能であるという判定ではありません。3 seeds の開発結果、OOD、低ランク update、学習延長は探索・機構診断として報告します。20 seeds の確認判定も、この合成 2 task と固定条件の範囲です。言語モデルへの有効性はこの実験では検証していません。

rank 4・rank 8 は tanh 前の行列に加える update の rank を表します。全行列や tanh 後の共分散の rank ではありません。固定 Q も保存係数数に含めます。また現在の実装は update から密行列を構成するため、係数数の減少からそのまま実行時間・実メモリの削減を主張できません。
