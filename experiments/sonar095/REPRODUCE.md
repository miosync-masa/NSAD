# SONAR-09.5 の再集計

## 原記録からの再計算

固定HEADのチェックアウトか、配布ZIPを展開したルートを用いる。Gitからは `experiments/sonar095` だけを切り出さないこと。親のファイルは `PARENT.sha256` の相対位置に必要。Linux、CPython 3.13.5、NumPy 2.5.5、SciPy 1.18.1、1スレッドで再集計した。公開時計と照合結果だけを読み、NSAD、DB、予熱、較正、新規計測を実行しない。

```bash
cd experiments/sonar095
d=$(mktemp -d)
python3.13 -m venv "$d/env"
export PYTHON="$d/env/bin/python"
"$PYTHON" -m pip install numpy==2.5.5 scipy==1.18.1
bash recompute.sh "$d/out"
```

`sha256sum`、`diff`、`cmp` を使用。実験目録と親のファイルを検査し、旧09の長さ・確定内外、ラグの因果添字、旧08のMAEと係数、較正規則、割付、全時計・予測・判定・HTMLを再計算する。旧係数との一致を要求する。BLAS、CPU、バージョンの違いによる浮動小数点末尾の相違もバイト比較では停止する。入力の書換えや許容幅による事後調整はしない。HTMLはオフラインで閲覧できる。考察と開封前予測は固定テキストを使う。

## 測定手順の記録

実施済み測定の出所を示す。再集計時にこの区間は実行しない。計画固定時の `run95.py` が走行ごとに別プロセスと新規一時ディレクトリを作成した。試験DBやpickleは配布しない。元の実験を別途再現する場合には、信頼できる同じソース、一致する合成fixture、同じ上限とCPU割当を持つLinux環境が必要。SHA不一致時の自動置換はしない。計測値の一致は保証しない。

- 基準は `ac83c204a1f4da250344fcc1c5e009b46349bd07`、旧介入予測は `5a57dd618032abd2615d9f2b54ddc157c81a939d`。依存の `../sonar08/observe.py`、`paths08.py`、C2.5 kit の `measure.py` と `outer.py`、C2事前予約版の同梱ZIPを固定。C2.5 kitの `NSAD-C2-80fe8fa8.zip` から `NSAD-C2` を専用領域に展開。C2.6 requirementsに従う。計測時は既存の合成 `fixture.v2` を持ち込み、毎回SHA-256 `814354a93a16643e2ec5242520665a7c5521c4cc44e2b14032c9c2e6992473aa` を検査。生成元は同梱 `fixture.py` の `build()`、参照seed 20261208、薄支持seed 76。固定NSADの変更なし。
- 環境変数 `C2_BASE` はチェックアウトのルート、`C2_WORK` は既存fixtureがあるoverlayの実験領域、`C2_OUT` は独立出力先。`PYTHONPATH` に展開済みNSAD-C2、C2.5 kit、C2.7-A、sonar08の各絶対ディレクトリを順に置く。`PYTHONHASHSEED=0`、`PYTHONNOUSERSITE=1`、`PYTHONDONTWRITEBYTECODE=1`、`OPENBLAS_NUM_THREADS`、`NUMBA_NUM_THREADS`、`BLIS_NUM_THREADS`、`OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`VECLIB_MAXIMUM_THREADS` は各1。Numbaキャッシュは実験領域。Python最適化は禁止。CPU 1と2を別々に指定した。SMTや物理コアの専有を保証しない。
- 履歴順は下記。新しい測定を行う場合は各生成先が未作成の独立コピーに限る。固定した原記録を上書きしない。

```text
python predict.py prior
python design.py plan
計画コミット 152f7521310844e1b0a2744db2a4abaae24d62c0
python run95.py pilot
python design.py size
割付・集計器コミット 29cc2cb7fb7a72adfcfb4eca15d26be98e4ccda6
python run95.py AD
python run95.py E
python aggregate.py results
python extra95.py results
考察とSONAR-10予測を記入
python render95.py results report.html
```

## 生データと列の読み方

|対象|内容|
|---|---|
|`environment.json`、`pilot.json`、`AD.json`、`E.json`、`sizing.json`|事前環境、実施順、較正値から計算した反復数。seed 7609501、pilotは+1、Eは+2。|
|`pilot/`、`AD/`、`E/`|1走行1 JSON。時刻対は [壁ns, process ns, user μs, sys μs] の絶対読取り。timerの無効側は点別の後2列がnull。子と親のCPU原点は別。UTCは開始直前の記録。主処理は単調時計だけで計時。|
|`segments.csv`、`results/background.csv`|A2のヘッダ73 B、j件の受領80j B、v2、末尾32 B。Pythonレベルの4分割の要求長。OSシステムコールの分割・物理量は未測定。子のイベント番号で結合できる。無負荷での予定量は0で通知は共通。|
|`results/{AD,E}_host.csv`|待機直前・直後、開始、復元検査後。Dirty、Writeback、MemAvailableはKiB、loadは1/5/15分。毎回最低1秒待ち、上限は計画参照。|
|`results/{AD,E}_runs.csv`|走行単位、秒。preは初回前、betweenは確定間、tailは最終確定後のループ復帰。joinは終了時計より後の通知FDクローズ・子回収時間。子全体は通知待ちを含み、最後の読戻しは含まない。|
|`results/{AD,E}_phases.csv`|1確定につき直前空白・確定内、末尾はtail行。pはその確定の次位置。Eは事前登録1操作分を含む。state_BはA2内側v2またはC2動的状態長。pendingは空白開始時の残件。busyは背景書込み区間との積集合、remainingは重ならない経過時間。|
|`results/blocks.csv`、`contrasts.csv`|組別の6条件・6対比と集計。平均、両側t区間、dzは対応差平均/対応差標本SD、winsは差が正の組数。±3秒は確定外Wの解釈専用。他の列に同じ幅の計算結果があっても同等性判定には使わない。|
|`results/G.csv`、`thirds.csv`、`gaps.csv`、`gap_groups.csv`|先頭・末尾12点の中央値の変化、41点ごとの差、各確定の後の空白122区間、両側完了済み／片側以上未完の集計。総計に対する端数の扱いはPLAN参照。|
|`prior/`、`results/coefficients.json`|旧データによる係数固定・再現、経路除外時の感度。係数順は切片、各時計の直前までの累積、直前値をモデル名の文字順に繰返す。|
|`results/predictions_*.csv`、`errors_*.csv`、`MAE_rep.csv`、`MAE.csv`|点別予測と絶対誤差、走行別、反復別、経路別・群別。単位ms、gainはW−WC、relativeは平均改善/平均W誤差。08＝旧係数、process＝Cを旧読取りと同じCPU時計に変更、refit＝今回の参照3経路で再適合。refitのknownは学習外middleのみ。BはC2。|
|`results/decision.json`、`interpretation.json`、`forecast10.json`|機械判定、解釈、開封前予測。未取得の内部機構を推定値で埋めない。|


補助表 `results/clock_check.csv` はCPU読取り差、`clearance.csv` は各通知の完了から主確定終了までの余裕、`refit_check.csv` は再適合内のWおよびWCに対するWUSの誤差改善（ms）。読みやすさのため測定開始後に追加した記述集計で、判定器・選択規則・割付の変更はない。表の outside は各確定の直前、tail は別行。走行合計の outside は両方を含む。

`results/transfer_support.csv` は各予測の直前までに累積した確定内Rを、旧学習9走行の同一確定番号の範囲と照合した事後記述。above_at_j と below_at_j は全63点中での上抜け・下抜け数。誤差の符号は予測−実測。

子の最後の書込み後に、P3・P4は最終ファイルを1回読み戻しバッファと照合する。照合は子の記録した書込み区間の外で、親は自分の終了時計を取ってから回収を待つ。子の読戻し自体は親の末尾と並行し得る。読戻しの重なりは個別に計時していない。通知受信だけの条件にはファイル照合がない。先行条件・ブロック時刻・累積したホスト状態は有限反復では完全に分離できない。
