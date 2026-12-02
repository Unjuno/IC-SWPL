#!/usr/bin/env python3
"""Write the Japanese report from verified, paired experimental results."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent


def table(headers, rows):
    return '\n'.join(['|'+'|'.join(headers)+'|',
                      '|'+'|'.join(['---']*len(headers))+'|']+
                     ['|'+'|'.join(map(str,row))+'|' for row in rows])


def number(x):
    return f'{x:.6f}' if abs(x) >= .0001 else f'{x:.3e}'


def range_text(row, prefix='ratio'):
    return f'{number(row[prefix+"_median"])} [{number(row[prefix+"_min"])}–{number(row[prefix+"_max"])}]'


def main():
    summary = json.loads((ROOT/'analysis/SUMMARY.json').read_text())
    if summary['independent_verification'] is not True:
        raise RuntimeError('Independent verification is required before issuing this report')
    primary = pd.read_csv(ROOT/'analysis/primary_decisions.csv')
    pair = pd.read_csv(ROOT/'analysis/paired_summary.csv')
    models = pd.read_csv(ROOT/'analysis/model_summary.csv')
    environment = json.loads((ROOT/'ENVIRONMENT.json').read_text())
    verify = json.loads((ROOT/'checks/output_verification.json').read_text())
    names = {'quartic':'四次', 'sine':'正弦'}
    labels = {'S0_full':'S0','S_full':'S','D_full':'D','C_full':'C','B':'B'}
    main_table = table(['課題','比較（対象÷参照）','MSE比：中央値 [最小–最大]',
                        '改善seed数','実用差超過seed数','事前規定の判定'],
        [[names[r.task],labels[r.arm]+' / '+labels[r.reference],range_text(r),
          f'{r.improved_seeds}/20',f'{r.practical_improved_seeds}/20',r.decision]
         for _,r in primary.iterrows()])
    mse_table = table(['課題','方式','IID MSE：中央値 [最小–最大]','OOD MSE：中央値 [最小–最大]'],
        [[names[r.task],labels[r.label],range_text(r,'iid_mse'),range_text(r,'ood_mse')]
         for _,r in models[models.stage=='confirmation'].iterrows()])
    mean = pair[(pair.stage=='confirmation') & (pair['split']=='iid') &
                (pair.arm=='S_full') & (pair.is_mean_weight_diagnostic==True)]
    mean_table = table(['課題','Sの一回抽出MSE ÷ 同じSの平均重みMSE','抽出した方が低誤差のseed数'],
        [[names[r.task],range_text(r),f'{r.improved_seeds}/20'] for _,r in mean.iterrows()])
    development = pair[(pair.stage=='continuation') & (pair['split']=='iid') &
                       (pair.reference=='B_frozen') & (pair.arm.isin(['S0_full','S_full','D_full','C_full']))]
    development_table = table(['課題','事後更新予算','方式','元の凍結Bに対するMSE比：中央値 [範囲]'],
        [[names[r.task],str(r.budget),labels[r.arm],range_text(r)] for _,r in development.iterrows()])
    strong = pair[(pair.stage=='strong') & (pair['split']=='iid') &
                  (pair.reference=='B_frozen') & (pair.arm.isin(['S0_full','S_full','D_full','C_full']))]
    strong_table = table(['課題','方式','16k予算のBに対するMSE比：中央値 [範囲]'],
        [[names[r.task],labels[r.arm],range_text(r)] for _,r in strong.iterrows()])
    structure = pair[(pair.stage=='structure') & (pair['split']=='iid') &
                     (pair.reference=='B_frozen') & (pair.budget==8000) &
                     pair.arm.str.startswith('S')]
    structure_table = table(['課題','方式・構造','8k事後更新でのMSE比：中央値 [範囲]'],
        [[names[r.task],r.arm,range_text(r)] for _,r in structure.iterrows()])
    counts = models[(models.stage=='structure') & (models.task=='quartic') & (models.budget==8000)]
    counts_table = table(['方式','学習する係数数','追加の固定基底係数数','基準を含む推論時保存係数数'],
        [[r.label,r.trainable_params,r.fixed_params,r.stored_params] for _,r in counts.iterrows()])
    text = f'''# IC-SWPL：本実験前の追加検証結果

2026-12-02 JST。元実験のcommitは `0608772538917e0b64f17a892a4b34e08ffb3866`。

## 1. 〈本論〉— 結論

**290本の学習軌跡、356個の保存checkpoint、440モデル評価を完了した。入力依存の重み分布を事後学習する方式は固定基準を改善したが、今回の構成では確率性による優位を確認できなかった。**

新規20 seedの両課題で、平均移動も学ぶSは元のBと通常追加学習Cに対する実用改善の判定を通った。一方、決定論的な入力依存調整Dに対する同じ判定は通らなかった。Sから推論時の揺らぎだけを除くと、両課題の全20 seedでMSEがさらに小さかった。

中心固定S0は、四次で10/20 seedが改善、実用差を超えたのは5/20 seedであり、事前判定はUNCERTAIN。正弦では実用改善の判定はFAILだった。これは指定した分布族、学習器、予算での結果である。基準重みの凍結は、条件付き平均をゼロにすることを要求しない。中心固定の結果をSや元の提案全体へ一般化しない。

**現在の研究上の評価：入力依存の事後重み調整には支持がある。そこへ学習した確率性を残す固有の利益と、言語モデルへの移植効果は未実証である。**

## 2. 何を実行したか

|区分|独立した学習軌跡|保存checkpoint|目的|
|---|---:|---:|---|
|旧学習を4kから16kへ延長|30|60|更新数の不足を検査|
|16k予算の基準から新規4k事後学習|24|24|基準の学習状態の影響|
|独立・rank4・rank8の分布構造|36|72|連動の役割と係数数|
|新規20 seed × 2課題 × 5方式|200|200|事前固定条件の独立確認|
|合計|290|356|開発3 seedと確認20 seedを分離|

別に旧checkpointの機構診断を行った。440評価行のうち84行は比較用の既存checkpointの再評価であり、新しい学習本数へ加算していない。追加更新は開発744,000、確認800,000、合計1,544,000更新。複数節目の保存を独立した学習と数えていない。

|方式|処理|
|---|---|
|B|通常学習した65係数のフィードフォワードモデル|
|S0|Bを凍結し、入力依存で、条件付き平均ゼロの重み摂動分布を学ぶ|
|S|Bを凍結し、入力依存で、平均移動と重みの揺らぎを学ぶ|
|D|Bを凍結し、入力依存の決定論的な重み調整を学ぶ|
|C|Bの65係数自体を通常の方法で追加学習する|

ベースは2入力→tanh16→1出力。全重み・全バイアスが摂動の対象で、内部状態へのノイズだけを試したものではない。Transformer、時系列モデル、Qwenは実行していない。

確認条件はcap0.50、初期振幅0.20、ベース4,000更新、各事後学習4,000更新。幅の上限は各層の基準重みRMSの0.50倍。平均移動と振幅はこの同じ座標別上限を共有する。推論時に正解から摂動を選んだり、勾配更新したりしない。

訓練1,024、検証1,024、IIDテスト8,192、OODテスト4,096入力/seed。ノイズのない人工回帰で、標準化の統計は訓練データだけから計算した。OODでは一方の元入力の絶対値を1〜1.5へ移し、もう一方は−1〜1とした。四次では出力が急増するためOOD MSEの絶対値はIIDより大きい。データ定義と選択手順は [PROTOCOL.md](PROTOCOL.md) を参照。

## 3. 独立確認の主要8比較

MSE比は同じseed内で計算してから20個の中央値と範囲を取った。小さいほど良い。範囲は観測された最小–最大であり、信頼区間ではない。

{main_table}

![主要確認結果](analysis/confirmation.png)

判定対象は「参照MSEの5%と絶対MSE0.0001の大きい方」を超える中央値改善である。PASSはこの限定命題を支持、FAILはこの限定命題に対する否定的な判定、UNCERTAINは規定の区間で確定できないことを表す。**FAILを、必ず悪化した、またはあらゆる実装で利得がない、という意味には使わない。** 四次S対Dには小さい改善のseedが1つあるが、絶対差の基準を超えていない。

各seedの実用差を差し引いた改善量を並べ、4番目が正ならPASS、17番目が負ならFAILとした。全20 seed完了、独立検証、必須MC精度の達成も要求した。順位区間の式・二項計算・変数定義は本稿末尾に記載した。

### MSEの絶対値とOOD（OODは副次評価）

{mse_table}

SとDはOODでも両課題の全20 seedで元のBより低誤差だった。ただし未観測領域全体への保証はなく、今回の限定した外挿分布での観測である。中心固定S0のOODでの典型的変化は小さい。

## 4. 揺らぎ自体の寄与

Sで学習した条件付き平均重みをそのまま使用し、推論時の確率的な揺らぎだけを除いた診断を行った。別モデルの再学習ではない。このため、S対Dより直接的に「学習済みSの推論時に揺らぎを残す必要があるか」を調べている。

{mean_table}

全40例で揺らぎを除いた方が低誤差だった。ノイズ付きMSEは平均重み使用時より、四次で中央値8.37%、正弦で0.30%大きい。対応MCSEに対する損失差の絶対値は最小でも約5.1倍だった。これは副次診断であり、後から主要成功判定を増やしていない。

この除去診断は推論時の揺らぎを調べている。確率的な訓練自体が最適化を助けたかは分離していない。

Sの学習済み重みノイズはゼロにはなっていない。固定検証プローブでの選択状態のノイズRMS中央値は四次約0.0317、正弦約0.00429。一方、予測分散は約0.000028、0.000029である。**重みが動く大きさだけから出力の変動や利得は判断できない。** 数値は標準化した無次元量で、詳細は [state_probes.csv](evaluations/state_probes.csv) に保存した。

## 5. 更新数と基準の学習状態

ここからは開発用の3 seedであり、20 seedの確認結果と混ぜない。

### 同じ凍結基準から事後学習を延長

{development_table}

![学習の延長](analysis/continuation.png)

四次S0は4k時点のMSE比中央値0.9648から16kで0.8716へ下がった。正弦S0は延長しても約1のままだった。SとDの両方が延長で改善し、Dが強い比較対象であることも変わらなかった。学習の再開には保存した最終係数・Adam一次/二次状態・乱数・global stepを使用し、評価には各予算内のvalidation選択checkpointを使用した。

### 基準を先に16kまで学習してから事後学習

{strong_table}

中心固定S0の四次での典型的な改善は、この条件では消えた。Sは改善を保った。絶対的な摂動上限は旧基準由来の値を維持しており、基準の変更と同時に摂動上限まで拡縮する混同を避けた。中心となる重みが変わるため、到達可能な重みの領域そのものは変わる。

これは「弱い基準で残っている誤差や曲率が中心固定方式の利得に関係する」という仮説を支持する開発所見である。ただし基準を変えると最適化の難しさも変わるため、基準の学習不足だけが原因だと断言しない。16k予算のBを収束済みとは呼ばない。

## 6. 分布の連動と係数数

8k事後更新での結果は次の通り。

{structure_table}

![連動構造の比較](analysis/structure.png)

Sは独立方式でも改善を保ち、この開発3 seedではフル方式よりMSE比の中央値が小さかった。中心固定S0では、四次の改善が独立化により弱まった。rank4/8の追加構造も検査したが、少数seedの結果だけで最適構造を選び終えたとは言わない。

{counts_table}

Sの独立方式は学習係数4,468、フル方式は10,708。Dは10,673とSに近い係数予算である。ただし計算量や構造を完全に一致させた比較ではない。ベースは65係数なので、追加学習器の容量を無視して「65係数のまま能力だけが上がった」と主張できない。

rank更新はtanh前の変換への追加部分のrankを制限する。固定直交基底も保存係数数に含めた。全変換やtanh後の共分散のrankが4/8になるという意味ではない。現在のコードはdense行列を構成するため、示したのは係数数の違いであり、実メモリや速度の優位ではない。

## 7. 「どの距離の摂動が有効か」の機構診断

旧四次S0のcap0.50で学んだ分布を、推論時に0.1倍へ縮めると、実効上限は層RMSの0.05倍以内になる。それでも3 seed全ての検証データで小さい改善が残り、MSE比は0.999533、0.999253、0.998073だった。改善幅は0.047〜0.193%であり、実用差5%には届かない。

したがって、狭いcap0.10での学習失敗を「その範囲内には改善する分布が存在しない」とだけ説明することはできない。広い範囲で良い方向・連動を学び、縮めても利得が残るという学習上の可能性がある。これは旧train/validationで行った探索的診断で、新しい確認testでの成功に置き換えていない。

この所見は摂動の範囲制約だけでは失敗を説明できないことを示す。同じcap0.10の有限サイズの生成器で、この縮小分布を厳密に表現・学習できることまでは証明していない。

旧基準の訓練・検証損失のHessianには負の固有値があり、勾配もゼロではなかった。独立な解析的二階微分と有限差分を照合した。この基準がすでに厳密な局所最小にいて遠い谷へ飛ぶ必要がある、という前提は支持されない。入力ごとに異なる重みを使う分布の振幅曲線と、全入力に共通の固定重み方向の損失断面は分けて測った。有限個の断面から谷の数を証明していない。

平均ゼロの重み摂動でも、非線形モデルの平均予測は動き得る。旧四次S0では、その平均予測誤差の減少が出力分散の増加を上回った場合があった。機構の全表と図は [FINDINGS_JA.md](mechanism/FINDINGS_JA.md) にある。

## 8. 実装・数値検証 — ERROR CHECK

- 2入力→tanh2→1出力、生成器幅3の縮小モデルで、S0/S×full/independent/rank2の6通り、計1,026係数を独立forwardと中央差分で照合し、最大勾配差は約2.50×10⁻¹⁰。実験本体の全生成器係数の中央差分検査と同一ではない。
- 保存・再開と連続実行の係数、Adam状態、乱数、更新番号は一致。旧checkpoint156個も復元・由来・選択状態を監査。
- 新356checkpointの選択validationを独立に再計算し、最大MSE差は約2.78×10⁻¹⁷。
- 全70評価群、440モデル、880 split出力ファイルを別実装・異なる入力chunkで再生。検証結果は [output_verification.json](checks/output_verification.json)。
- 摂動上限違反0、数値NaN/Inf0。有限標本のMSE分解残差は最大8.53×10⁻¹⁴。
- 判定前に、検証ファイルを現在のソース8本・CSV3本・検証コードのSHAと照合した。古いPASSファイルを流用していない。

### 実測条件

CPU **{environment['cpu']}**、論理CPU{environment['logical_cpus']}、観測クロック約2.596 GHz（固定していない）。Python {environment['python']}、NumPy {environment['numpy']}、SciPy {environment['scipy']}、float64、BLASは各worker1 thread。訓練4 workers、batch64、確率方式は訓練4抽出/入力、検証16抽出/入力。テストは全群32抽出/入力で必要精度を満たした。

**32抽出は一回抽出の期待損失を測るための評価回数で、32予測を平均して主得点を上げたものではない。** 開発評価は3 workersで訓練と、確認評価は4 workersで独立検証と並行した。実行ログの時間を単独の速度ベンチマークとして使わない。

## 9. H / T / D / C / U

|項目|今回の定義・結果|
|---|---|
|H：反証可能な仮説|上の固定環境・課題・予算で、主要8比較のseed効果の中央値が参照MSEの5%または絶対0.0001を超えて改善する。実施日2026-12-02。|
|T：最小検証|開発3 seed、独立確認は各課題20 seed。確認200学習をすべて完了してからテスト評価。有利な値による逐次停止なし。|
|D：合否|主要表の4 PASS、3 FAIL、1 UNCERTAIN。全20 seed・数値検証・対応MC精度を前提とする。|
|C：対立仮説|利得が平均移動、追加学習器の容量、基準の残差、最適化の経路で説明でき、確率性の固有利得ではない。今回のS対D・mean-weight診断はこの説明と整合。|
|U：不確かさ|seed/データ/最適化の複合変動、有限テスト入力、有限MC、検証選択ノイズ、分布族と人工課題の限定。順序区間と対応MCSEを別々に報告。合成標準不確かさu_cは未算出、包含係数kは未設定。|

MC精度を必須にした1,512比較行は全行達成した。必須でない副次比較61行は目標未達のフラグを残した。これらを都合よく消去したり確定的な成功として使ったりしていない。

## 10. 〈応用・転用例〉と次段階

|関連分野|今回の接続|次に転用する場合の検査|
|---|---|---|
|非凸最適化|学習経路、曲率、摂動の到達距離を分ける|狭い範囲での学習失敗と、改善分布の不存在を区別|
|確率的制御|入力から重みの条件付き分布を決めて一回実行|確率化の利得を、同じ学習器の平均重みで実行する場合と比較|
|統計的実験設計|開発と確認、対応seed、MC精度、事前判定|少数の良いseedから一般的成功を主張しない|

大きな言語モデルの本実験へ進むなら、最初は少数層・少数係数の摂動とし、入力依存の決定論的調整Dと通常の追加学習を残す。モデル全係数に密な依存行列を作る現在の実装を、そのまま0.6B規模へ持ち込む設計は採らない。生成途中の未来トークンを条件へ入れず、抽出した重みをいつ固定するか、キャッシュとどう整合させるかを先に検査する。

今回の結果から、Qwenの性能向上、新規性の確定、推論前の能力不足検出、Transformerの不要性を結論しない。これらは別の検証命題である。

## 11. 再現・成果物

実行手順は [REPRODUCE.md](REPRODUCE.md)。ソース、事前計画、全CSV、図、独立監査結果を同じディレクトリに置いた。学習・評価配列のアーカイブ情報は [ARTIFACTS.json](ARTIFACTS.json)。旧実験のソースとcheckpointは由来を固定して使用した。

- [主要判定CSV](analysis/primary_decisions.csv)
- [全対応比較CSV](evaluations/paired_comparisons.csv)
- [全モデル評価CSV](evaluations/all_models.csv)
- [集計CSV](analysis/paired_summary.csv)
- [事前固定プロトコル](PROTOCOL.md)

## 12. 〈次に考える問い〉

**確率性を残すことを研究の中心にするなら、同じ学習済みモデルの平均重みで実行する方法より、どの事前定義した評価量で優れることを要求するか。** 一回推論の精度を目的にする限り、この対照を省くと、平均移動の成功を確率性の成功と取り違える。

## 〈50字超要約〉

290本の追加学習と独立検証を終えた。平均移動を許す入力依存重み分布は固定基準を改善したが、今回の人工回帰では決定論的調整が優勢だった。中心固定の改善はseedと基準の学習状態に依存し、確率性の固有利得と実言語モデルでの有効性は今後の課題として残る。

---

# 付録：事前固定した式・変数・導出

事前固定文書の単位説明にある「重みを標準化した」という誤記だけを訂正して転載した。元文書は改変せず、訂正の内容は [REPORT_ERRATA.md](REPORT_ERRATA.md) に記録した。実験条件、判定式、数値は変えていない。

'''
    appendix = (ROOT/'ANALYSIS_PLAN.md').read_text()
    appendix = appendix.replace('入力・出力・重みが標準化された無次元量なので、',
        '入力・出力は訓練統計で標準化され、重みを含むモデル係数も無次元の座標系で扱うので、')
    text += appendix
    (ROOT/'README_JA.md').write_text(text)
    print(json.dumps({'report':'README_JA.md','characters':len(text),
                      'primary_decisions':primary.decision.value_counts().to_dict()}))


if __name__ == '__main__':
    main()
