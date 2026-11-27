# IC-SWPL Phase 4: 固定候補の制御器実験

2026-11-28 JST。Phase 3 の幅512・4方向・絶対上限0.05・2400更新の全10組を再利用。基礎モデルと16状態の候補を固定し、入力依存ゲートだけ変更した。新規80軌道・対照20件・合計100件。

## 主結果

全数値は seed ごとの比の中央値［最小,最大］（5 seed）。IID一回抽選の期待MSEと同じモデルのMAPは区別する。OODは第1入力の外挿。

|課題|方式|ゲート係数数（old・temperatureは再学習なし）|IID期待MSE/旧確率モデル|MAP MSE/旧MAP|OOD期待MSE/旧モデル|MAP-oracle gap回収率|
|---|---|---:|---:|---:|---:|---:|
|smooth2|cat32|624|0.9344 [0.8813, 1.0187]|0.9842 [0.9123, 1.0538]|0.9911 [0.9260, 1.0093]|0.0248 [-0.0798, 0.1282]|
|smooth2|cat_linear|48|1.0454 [0.9569, 1.0692]|1.0583 [0.9319, 1.0806]|0.9822 [0.9490, 1.0013]|-0.0947 [-0.1197, 0.1469]|
|smooth2|ce32|624|1.1593 [0.9789, 1.3066]|0.7913 [0.6895, 0.9454]|0.9945 [0.9870, 1.0984]|0.3098 [0.0799, 0.5149]|
|smooth2|cold_linear|12|1.0227 [1.0145, 1.0275]|1.0205 [1.0046, 1.0328]|0.9982 [0.9841, 1.0037]|-0.0375 [-0.0487, -0.0072]|
|smooth2|cost32|624|0.9867 [0.9054, 1.0733]|0.9884 [0.9366, 1.0694]|0.9455 [0.8935, 1.0582]|0.0251 [-0.1030, 0.0994]|
|smooth2|factor32|228|0.8813 [0.8155, 0.9397]|0.9144 [0.8540, 0.9770]|1.0090 [0.9847, 1.0332]|0.1253 [0.0382, 0.3150]|
|smooth2|factor88|620|0.8730 [0.8124, 0.9350]|0.9105 [0.8534, 0.9734]|1.0055 [0.9703, 1.0317]|0.1396 [0.0442, 0.3163]|
|smooth2|old|12|1.0000 [1.0000, 1.0000]|1.0000 [1.0000, 1.0000]|1.0000 [1.0000, 1.0000]|0.0000 [0.0000, 0.0000]|
|smooth2|temperature|12|0.9598 [0.9454, 0.9629]|1.0000 [1.0000, 1.0000]|0.9911 [0.9807, 0.9997]|0.0000 [0.0000, 0.0000]|
|smooth2|warm_linear|12|0.9571 [0.9362, 0.9724]|0.9537 [0.9103, 0.9897]|1.0036 [0.9994, 1.0074]|0.0686 [0.0171, 0.1935]|
|switch2|cat32|624|1.0022 [0.7251, 1.0642]|1.1076 [0.7973, 1.1514]|1.0305 [0.9392, 1.2854]|-0.1392 [-0.2059, 0.2671]|
|switch2|cat_linear|48|1.0744 [1.0605, 1.2230]|1.1518 [1.0480, 1.3371]|1.0074 [0.9570, 1.1212]|-0.2000 [-0.3971, -0.0816]|
|switch2|ce32|624|0.9552 [0.7598, 1.1084]|0.6961 [0.5266, 0.7963]|1.1577 [1.0135, 1.3299]|0.4758 [0.2770, 0.6240]|
|switch2|cold_linear|12|1.2073 [0.9997, 1.2583]|1.3035 [0.9769, 1.3971]|1.0174 [0.9464, 1.0578]|-0.4127 [-0.4677, 0.0267]|
|switch2|cost32|624|0.6643 [0.4646, 0.6832]|0.6755 [0.4904, 0.7584]|1.2781 [1.0188, 1.4625]|0.4464 [0.2845, 0.6716]|
|switch2|factor32|228|1.0280 [0.8123, 1.2732]|1.1417 [0.8429, 1.4335]|1.0269 [0.9505, 1.1517]|-0.1669 [-0.5895, 0.1820]|
|switch2|factor88|620|0.9923 [0.8016, 1.2727]|1.1012 [0.8316, 1.4353]|1.0426 [0.9820, 1.1067]|-0.1193 [-0.5920, 0.1950]|
|switch2|old|12|1.0000 [1.0000, 1.0000]|1.0000 [1.0000, 1.0000]|1.0000 [1.0000, 1.0000]|0.0000 [0.0000, 0.0000]|
|switch2|temperature|12|0.9047 [0.8863, 0.9591]|1.0000 [1.0000, 1.0000]|0.9973 [0.9947, 1.0035]|0.0000 [0.0000, 0.0000]|
|switch2|warm_linear|12|0.9612 [0.9172, 0.9666]|0.9882 [0.8845, 0.9960]|1.0016 [0.9988, 1.1023]|0.0156 [0.0047, 0.1338]|

## 判定

|課題|比較|IID期待MSE比|5%以上改善seed|判定|
|---|---|---:|---:|---|
|smooth2|factor32 / warm_linear|0.9209 [0.8711, 0.9664]|4/5|PASS|
|smooth2|cat32 / factor88|1.0800 [1.0095, 1.1141]|0/5|FAIL|
|smooth2|ce32 / cat32|1.1381 [0.9881, 1.4825]|0/5|FAIL|
|smooth2|cost32 / cat32|1.0536 [0.9653, 1.1196]|0/5|UNCERTAIN|
|smooth2|cat32 / old|0.9344 [0.8813, 1.0187]|3/5|UNCERTAIN|
|smooth2|cat32 / temperature|0.9884 [0.9183, 1.0580]|1/5|UNCERTAIN|
|smooth2|cat_linear / old|1.0454 [0.9569, 1.0692]|0/5|UNCERTAIN|
|smooth2|cat_linear / temperature|1.0893 [1.0096, 1.1136]|0/5|UNCERTAIN|
|smooth2|ce32 / old|1.1593 [0.9789, 1.3066]|0/5|UNCERTAIN|
|smooth2|ce32 / temperature|1.2040 [1.0195, 1.3613]|0/5|FAIL|
|smooth2|cold_linear / old|1.0227 [1.0145, 1.0275]|0/5|UNCERTAIN|
|smooth2|cold_linear / temperature|1.0685 [1.0622, 1.0840]|0/5|FAIL|
|smooth2|cost32 / old|0.9867 [0.9054, 1.0733]|1/5|UNCERTAIN|
|smooth2|cost32 / temperature|1.0281 [0.9578, 1.1147]|0/5|UNCERTAIN|
|smooth2|factor32 / old|0.8813 [0.8155, 0.9397]|5/5|PASS|
|smooth2|factor32 / temperature|0.9225 [0.8604, 0.9787]|4/5|PASS|
|smooth2|factor88 / old|0.8730 [0.8124, 0.9350]|5/5|PASS|
|smooth2|factor88 / temperature|0.9152 [0.8570, 0.9738]|4/5|PASS|
|smooth2|temperature / old|0.9598 [0.9454, 0.9629]|2/5|UNCERTAIN|
|smooth2|warm_linear / old|0.9571 [0.9362, 0.9724]|2/5|UNCERTAIN|
|smooth2|warm_linear / temperature|0.9956 [0.9874, 1.0128]|0/5|UNCERTAIN|
|switch2|factor32 / warm_linear|1.0641 [0.8857, 1.3499]|2/5|UNCERTAIN|
|switch2|cat32 / factor88|1.0100 [0.6934, 1.2313]|2/5|UNCERTAIN|
|switch2|ce32 / cat32|0.9853 [0.8976, 1.1059]|2/5|UNCERTAIN|
|switch2|cost32 / cat32|0.6407 [0.5994, 0.6902]|5/5|PASS|
|switch2|cat32 / old|1.0022 [0.7251, 1.0642]|1/5|UNCERTAIN|
|switch2|cat32 / temperature|1.1096 [0.8014, 1.1641]|1/5|UNCERTAIN|
|switch2|cat_linear / old|1.0744 [1.0605, 1.2230]|0/5|FAIL|
|switch2|cat_linear / temperature|1.1876 [1.1057, 1.3703]|0/5|FAIL|
|switch2|ce32 / old|0.9552 [0.7598, 1.1084]|2/5|UNCERTAIN|
|switch2|ce32 / temperature|0.9960 [0.8398, 1.2418]|1/5|UNCERTAIN|
|switch2|cold_linear / old|1.2073 [0.9997, 1.2583]|0/5|UNCERTAIN|
|switch2|cold_linear / temperature|1.3518 [1.0454, 1.4098]|0/5|FAIL|
|switch2|cost32 / old|0.6643 [0.4646, 0.6832]|5/5|PASS|
|switch2|cost32 / temperature|0.6961 [0.5135, 0.7654]|5/5|PASS|
|switch2|factor32 / old|1.0280 [0.8123, 1.2732]|2/5|UNCERTAIN|
|switch2|factor32 / temperature|1.1518 [0.8495, 1.4365]|2/5|UNCERTAIN|
|switch2|factor88 / old|0.9923 [0.8016, 1.2727]|2/5|UNCERTAIN|
|switch2|factor88 / temperature|1.1117 [0.8383, 1.4359]|2/5|UNCERTAIN|
|switch2|temperature / old|0.9047 [0.8863, 0.9591]|3/5|UNCERTAIN|
|switch2|warm_linear / old|0.9612 [0.9172, 0.9666]|2/5|UNCERTAIN|
|switch2|warm_linear / temperature|1.0624 [0.9591, 1.0825]|0/5|UNCERTAIN|

PASS: 4/5以上のseedが5%以上改善し、絶対差中央値>=0.0001。逆方向をFAIL、残りUNCERTAIN。探索的実用差基準であり、補正済み有意差検定ではない。

## 解釈

- smooth2: factor32/88 の期待MSEは旧モデルから11.9%/12.7%低下（5/5で5%以上改善）。温度だけの対照にもPASS。factor32はwarm linearにもPASS。624パラメータのcat32は620のfactor88に対してFAIL。非線形化と分布の自由度は区別する。
- switch2: cost32の期待MSEは旧モデルから33.6%低下、同じ出力数・幅のcat32に対し35.9%低下、温度対照にも30.4%低下。すべて5/5で5%以上改善。通常追加学習には期待MSEで2/5、MAPで3/5勝つが、期待MSE比中央値1.0078で優位性なし。OODでは旧モデルより27.8%悪化（5/5悪化、4/5で5%以上悪化、FAIL）。
- ce32: MAPは両課題で改善（旧MAP比0.7913/0.6961、5/5で5%以上改善）したが、一回抽選の期待MSEはsmooth2で悪化、switch2も優位性未確認。分類正答率と期待損失を同一視しない。
- 旧ゲート温度対照はMAPを一切変えずに期待MSEを中央値4.0%/9.5%改善。factor88(smooth2)とcost32(switch2)は温度対照も上回るので、単なる抽選抑制だけでは説明できない。両方式とも同一fitのMAPに対し全seedで一回抽選が劣る。
- 旧MAPからoracleまでのgapの回収中央値はsmooth2 factor88 14.0%、ce32 31.0%、switch2 cost32 44.6%、ce32 47.6%。oracleは正解参照の診断で実用性能ではない。

## 実験環境・ERROR CHECK

- AMD EPYC 9V74 80-Core Processor、表示2.596GHz（固定なし）、FP64、Python 3.13.5、NumPy 2.3.5、SciPy 1.17.0、OpenBLAS 0.3.30、4 worker、batch64。NumPy側は実際には5 BLAS threads、SciPy側1 thread（環境変数設定より先にNumPyロードされた可能性）。主実行30.18s（評価・保存込み）。速度比較には使わない。
- 独立検証: 4,476,020項目、最大絶対差 5.86e-14、許容1e-9。旧probe再現最大差 4.44e-15。係数配列80件完全一致、選択履歴100件確認。摂動制約最大超過 4.16e-17（丸め誤差）。勾配数値微分最大差 5.33e-11。
- 5 seed・2人工回帰課題のみ。候補生成を固定した探索的比較で、容量、目的関数、初期化、最適化の効果は完全には分離されない。H2のみゲートパラメータ数がほぼ同じ。出力16 logitsの実装は状態数に比例するので大きなKへの効率は未検証。主評価は一回抽選の期待MSEであり、出力平均のMSEではない。入力点の対応SEとseed間SEを別に保存、合成不確かさ・多重比較補正なし。

## 次段階

OODを悪化させずに、良い候補を選ぶことが課題。訓練データの追加、制御器の正則化、OOD境界での固定基盤・旧制御器へのフォールバックを事前に条件化して検証する。MAPと抽選を別に測る。今回の結果を見た後の計画であり、未実行。

## 再現方法

Phase 3 チェックポイントZIP（SHA256: 95e84c769cc998244c80302280e5a53253924149fc99950cea47efe17ec99d07）を用意する。保存済みPhase 4 groups/ を使えば学習を省略できる。

```bash
python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 threadpoolctl==3.6.0
python run_phase4.py --archive /path/to/IC-SWPL_phase3_checkpoints_20261128.zip
python verify_phase4.py --archive /path/to/IC-SWPL_phase3_checkpoints_20261128.zip
python analyze_phase4.py
```

ファイル: PROTOCOL.md、run_phase4.py、verify_phase4.py、analyze_phase4.py、all_results.csv、model_comparisons.csv、method_summary.csv、paired_comparisons.csv、hypotheses.csv、environment.json、verification.json、run_summary.json。全結果のZIPにはgroups/（凍結係数・学習済みゲート・検証履歴・入力別損失）を含む。
