# 公開記録の再集計

Linux、CPython 3.13.5、NumPy 2.5.5、SciPy 1.18.1。固定HEADまたはZIPを展開し、親の相対位置を維持する。以下は新たな計測、負荷生成、モデル運転、SONAR-10の読取りを一切しない。

```bash
cd experiments/sonar096_097
d=$(mktemp -d)
python3.13 -m venv "$d/env"
export PYTHON="$d/env/bin/python"
"$PYTHON" -m pip install numpy==2.5.5 scipy==1.18.1
bash recompute.sh "$d/reports"
```

GNU sha256sum で公開物と依存95件を照合する。tests97.py は人工時刻による境界検査。phase.py は09.6の割付、完全性、確定外の添字、重なりと効果を再集計する。results97.py はモデル、較正対照、割付、警報ログの再生一致、未来差替え試験を再確認し、サービス時刻から事象を再構築する。summaries.py は公開メタデータと補助表、report.py は固定された解釈と予測を併せてHTMLを構成する。CSV・JSONは diff、HTMLは cmp で同一性を確認する。他の依存版やCPUで末尾の丸めが違う場合も検査は停止する。

## 計測時の構成

- 起点は ba346f1049eff6126348c4763676d0dd21f6ff21。合成fixture（生成手順はC2.5 kit内のC2 ZIPにある fixture.py、参照seed 20261208、薄支持seed 76）は持込み、毎回 host.json のハッシュと照合。計測入力・DB・pickleは頒布しない。再計測は同一ホスト条件と同一fixtureのある独立コピーでのみ可能。時刻の再現は保証しない。
- 依存ソースは PARENT.sha256。../c2_6_history_cost/requirements.txt と ../c2_5_checkpoint_crossover/kit/NSAD-C2-80fe8fa8.zip の NSAD-C2 ディレクトリを使う。環境変数 W を作業専用overlayの絶対パス、PY を実験用CPythonに設定。W内の fixture/fixture.v2、NSAD-C2、out、hidden（非公開0700）を準備し、実験ディレクトリで source env.sh。C2_BASEはリポジトリルート。保存先はoverlayと /dev/shm。CPU1・2、1スレッド。空き1 GiB、cgroupメモリ余裕4 GiB、書戻し待機1〜12秒。ページキャッシュ消去なし。
- 下記は生成先が空の時点で用いた順序。計測は上書き不可。キャリブレーションと確認に同じIDを割り当てない。将来の新しい測定では原記録を消さず、別の空の出力先を使う。010の外部中断を人為的に作らない。continue96.py は当該履歴の保存用。

```text
python allocate.py cal96
python bench96.py cal96
python allocate.py test96
予算と主比較、割付、解析コードを固定
python bench96.py test96
010で外部中断。変更履歴を固定し python continue96.py で未開始分だけ実行
python phase.py reports/phase
python plan97.py check97 meter97 train97 cal97 choose97 test97  （計測前に生成済み）
python tests97.py
python bench97.py check97
python bench97.py meter97 train97 cal97
上記4区分の $W/labels-区分 を各々同名ディレクトリとしてコピー
python learn.py labels-cal97
model.json 固定
python bench97.py choose97
$W/labels-choose97 を同名コピー
python scoring.py labels-choose97
choice.json 固定
python bench97.py test97
python results97.py lock
test97/ と freeze.json をcommitし公開
$W/labels-test97 を同名コピー
python results97.py reports/warning
python summaries.py reports
python descriptive.py reports
考察と SONAR-10 の開封前予測を記録
python report.py reports report.html
```

## 解釈用の列

- 各走行はステージ名-NNN。時刻は同一ホストの単調時計。loopまたはstart/end、各確定の境界配列は [wall ns, process ns, user μs, sys μs]。親子でCPUの原点は別。ホストの Dirty、Writeback、MemAvailable はKiB。主の処理前は user/sys → process → wall、後は逆順。C=U+S、R=W−C。負値も保存。Rには時刻読取り差と実行待ちが混ざる。
- 96は1走行123要求。予定・実施長はPythonレベルの論理量。物理転送やシステムコールの分割は不明。reports/phase の requests は通知・実働、windows は確定内・先頭・間・末尾を含む収支。j番の後の空白は09.5のj+1番の直前。edges は境界、aligned は同一位置の通知対照との差、phi2 は実時刻の位置対応。子の終了待ちをYに加えない。010未完走は interruption.json。計測を省略した較正点は欠測で、推定補完しない。
- 97の labels-* はサービス区間 [開始、信号直後、終了] と競合側の実活動。内部計装とは別。各点1024操作。生の保存位置は初期登録1を含み、集計のpは初期登録を除く。reports/warning の points はサービス時間と8指標、たとえば W・C は確定内秒、div・予測はms、latency_ms は確定内計測終了から通知可能になるまでの全費用。警報閾値は model.json。最終点は予告なし。mask の下位から div、share、drift、last、ewma、error、R、progress。
- events は事象と確認時刻、alarms は発報だけ、links は全事象×方法、paired は主候補と選定対照、blocks は走行群の対応差。j1・j2 は事象開始直前に完了した確定数。t0の位置は競合側からの共有進捗の読取りで非原子的。tₐは全方式共通の通知書込み直後。正の先行でも残り0確定はshort。空欄は測定不能または非該当。shiftは主評価と同じ試行からの記述対照。
- reports/capture_inventory.csv と各走行の sealed は別保管物の目録のみ。公開ハッシュは収集時の記録。開封しての再検査はしていない。集計・警報・分類には値を一切用いない。


## 初回集計の停止と列名の訂正

最初の公開表作成は results97.py の summarize 内で TypeError（dict() got multiple values for keyword argument 'R'）。秒単位の確定内残差とミリ秒単位のR単独検知器が同じ見出しだった。出力済みファイルは normal_calibration.csv だけで、再生成した同表とバイト一致。障害は記録の取得・採点定義とは独立。試行を再実行していない。

[warning-tables.sh](warning-tables.sh) は固定した results97.py のSHAを照合して、206行のCSV列名だけをメモリ上で `R_s` に変更する。Rはそのまま検知器のms、R_sは常にW−Cの秒。gap_Rは秒。元のコード、freeze.json、モデル、警報、採点条件は変更せず、この1行の出力訂正を全再集計で同じように適用する。

## 補助集計と範囲

- descriptive.py は事後の説明用。phase/segments.csv は端数を除いた1〜41、42〜82、83〜121の空白、natural.csv は通知だけの自然変動。warning/costs.csv は端点時計の差と警報処理費。機会の具体的時刻と、警報時点の公開特徴量も記録する。最短遅延は成功がなかった際の事後例示で、判定JSONの best は欠測を維持。
- auxiliary_volume.csv は計測区間のみ。96短縮は実要求長。97はA2のv2と105 B＋80 B×受領件数、C2は動的状態と更新種類ごとにキー12＋管理12 Bおよび受領80 Bを数えた論理換算。初期登録の処理とログの配布容量、SQLiteのページ管理、実ディスク書込みとは区別する。隔離試験であるためtmpfsは実運用の耐久保存を再現しない。
- 表生成用の公開スクリプト以外に解析時の入力を追加しない。forecast10.json は事象照合より前に固定した。封印記録を照合するには別途PI判断が必要。
