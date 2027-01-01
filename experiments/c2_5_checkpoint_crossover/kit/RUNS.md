# 実行手順

`data/report.html` をローカルで開く。解析のみなら元ソースも実行環境の再構築も不要。実験は合成専用。再現キットと既存の信頼済みNSADローカルGit、C2と同じPython環境を使う。GitHubへの通信・書込み、製品リポジトリでのcheckout・編集、wheelの作成は不要。

## 展開と既存データの再集計

ZIP展開先の最上位で実施。Macでは `shasum -a 256 -c SHA256SUMS`、Linuxでは `sha256sum -c SHA256SUMS`。再集計はコピーに対して行う。集計にはPython 3.13とNumPyを使う。

```sh
cp -R data analysis-copy
python3 -B kit/results.py analysis-copy
python3 -B kit/augment.py analysis-copy
python3 -B kit/report.py analysis-copy
```

`interpretation.html` と `budgets.html` は今回の測定に限る編集原稿。別ホストにコピーしない。各フォルダの `order.txt` が計時開始前の試行設計、隣のJSONが各方式の原記録。ファイル名の試行番号が同じ組。`trials.csv` は方式単位、`points.csv` は確定単位、`pairs.csv` は確定ごとの組差・比、`estimates.csv` は再標本化結果、`endpoints.csv` は最終点。時間列は末尾でns/sを区別。`avg_ack_batch_ns` は各走行内の区間**中央値**。`ack_ns` はA0では単に処理完了、A1では最後のAPI返却。`actual_sha` は位置列であり保存バイトではない。`median_sign_flips.csv` は中央値の全符号変化、`verified_brackets.csv` は確認で逆の優位を示した両端。`observed_regions.csv` は測定点の並び。未測定位置を含む区間全体の保証ではない。

## Mac / APFS

Python 3.13系、パッケージは `data/environment.json` の dependencies にあるC2環境を優先。Apple Siliconでは同一バージョンでも別OS・別実行環境として扱う。`repo` と `PYTHON` には実在する絶対パスを指定。既存のNSADクローン内に対象Gitオブジェクトが必要。出力先は新規、ローカルAPFS上で同期アプリ管理外の空き領域に置く。既存C2と別のフォルダを使う。

```sh
repo="$HOME/NSAD"
export PYTHON="$(command -v python3)"
bash kit/run.sh smoke "$repo" "$HOME/c25-smoke"
# 512行、256間隔、4方式各1回。完走・環境確認用。速度判定には使わない。
bash kit/run.sh mac "$repo" "$HOME/c25-mac"
# 100,000種類49回と混在4,099操作。各3組。4方式＋3方式、計21走行。
```

AppleのF_FULLFSYNC・親同期・APFS照合に失敗した場合はそこで停止する。永続要件を落とすフォールバックなし。SQLite fullfsyncはPRAGMA読戻し、各システムコールのトレースではない。smoke は小系列だけでSIGKILLを含まない。mac は隔離した子プロセスのSIGKILLを4件含む。`.trial.*` はOSごとに再生成し、終了時に一時モデル・DBとともに削除する。`*-results.zip` はDBやモデルを含まない。OS設定、パッケージ、合成入力の指紋、計時、照合結果だけを返す。

再集計する側は元のLinuxデータと分けて次を実行。旧データへ上書きしない。入力・確定位置・HOLD数・原版コードに差があれば取込みは止まる。環境差は `environment_differences.json` に保全する。

```sh
python3 -B kit/read_mac.py "$HOME/c25-mac-results.zip" new-mac-data data
```

LinuxとMacのペアを合算しない。追加確認が必要な場合のみ `extra` に `interval.json:10:A1,A2,B:confI:1` を指定する。新しい出力先を使う。

## Linux

出力先の親ディレクトリを先に用意し、十分な時間と書込み予算を確認。再現時も同じ合成参照をローカルで作る。モデルと入力指紋は実行後に比較。`data/environment.json` に元の環境と固定コミット、各実測JSONにCPU番号と処理順がある。今回のLinuxでは3.13.5、Xeon Platinum 8573C、SQLite 3.46.1、overlayfs。CPU割当0〜4、cgroup上限4 CPU・32 GiB、内部スレッド各1。CPU番号は仮想CPUであり物理コア分離の保証はない。

```sh
repo="$HOME/NSAD"
export PYTHON="$(command -v python3)"
bash kit/run.sh check "$repo" precheck
bash kit/run.sh initial "$repo" screen
bash kit/run.sh extra "$repo" ci-spacing interval.json:10:A1,A2,B:confI:3
bash kit/run.sh extra "$repo" ci-keys confirmK.json:10:A2,B:confK:3
bash kit/run.sh extra "$repo" ci-stops near.json:10:A2,B:confN:3
bash kit/run.sh extra "$repo" controls slab.json:3:A1,A2,B:slab:3 detail:3:A1,A2,B:detail:3
bash kit/run.sh extended "$repo" fullcheck
bash kit/run.sh extra "$repo" representative prelarge.json:3:A2,B:large:3
bash kit/run.sh extra "$repo" repeated rep3.json:3:A2,B:long:3
bash kit/run.sh extra "$repo" mixed mix:3:A1,A2,B:mixed:3
```

`initial` は初期の実験版を隔離コピーする。基本3組をCPU0,1,2の3列、次のgrid/sweepを4列、refine以降は3列。双方向のCPU競合があるため同一ホストであっても群間の生時間は直接比較しない。方式間では同じ試行の同じCPUに割り当て、順番を変えている。計時外の準備が重なる場合がある。`versions/` は初期バージョン。`pre0.py` は初期照合用、`measure0.py` はbase/grid/sweep、`baseline.py` と `grid.py` は当時の割当用。`refine.py` は確認群のローテーション追加前の控え。最終runnerは3組で同じ順番。`linux` は現行runnerによる簡略再現。`extra` は「設定:反復:方式:出力群:同時組数」。各方式に別プロセス・別作業先。計時に先立ち各ペアの列順を保存。異なるバッチを同時に起動しない。

実験側の主差分は `adapter.py` の上に計時を置く `outer.Timed` と、v2封入・同期の `outer.Outer`、独立計画・時計・記録の `measure.py`。C2原本は `kit/NSAD-C2-80fe8fa8.zip` 内のSHA256SUMSを照合して展開。計測の起点になったC2 benchからの差分と全コードのハッシュを同梱。既存製品・C2モジュール本体へ適用するパッチはない。実験用の巨大入力の全組合せは自動起動しない。`budget.py` は10万行の実測があるディレクトリに対する書込み量の事前見積り専用。`big1.json`・`big3.json` は候補の定義で、実行証明は `data` の原記録に限る。


追加の探索と確認のコマンドは以下。Linux側の実施順は initial → ci-spacing → ci-keys → ci-stops → controls → fullcheck → representative → repeated → mixed → gap → keys2 → scale2 → precision。今回は同一の固定bundle・同じ環境・原本照合済みの作業領域で `runner.py` を各バッチに使った。再現用シェルはバッチごとに環境照合と参照生成を行う。`kit/versions` と現在のスクリプトの差は再現用ZIPで検査可能。各 `order.txt` に実際の試行順を固定し、CPU空き順による開始時刻と同時負荷の差は残る。

```sh
bash kit/run.sh extra "$repo" gap gapI.json:10:A2,B:gapI:3 gapN.json:10:A2,B:gapN:3
bash kit/run.sh extra "$repo" keys2 gapK.json:10:A2,B:gapK:3
bash kit/run.sh extra "$repo" scale2 large8.json:3:A2,B:large8:3 long8.json:3:A2,B:long8:3
bash kit/run.sh extra "$repo" precision precision.json:20:A2,B:precision:3
```

- 各実験のBop・キー数・バイト数は `runner.py`、各JSON、`measure.limits` を参照。最終バッチは10組で不確実性が残った低K域と1,024間隔の上側を、別K（100 / 8,192 / 32,000）で各20組測定する設定。既出点のやり直しや早期打切りは行わない。探索で候補を選んだ後の点別区間で、系列全体の同時保証はない。詳細計測は別走行のため、通常走行との差にホスト負荷も含まれる。
- 大規模測定はA2対Bを優先。10万種類で2,048操作間隔と逆の優位方向が確認できた8,192を別の代表点に選択。100万・300万の全件新規で8,192の場合はバッファ上限も拡張。1種類反復では既定の2,048種類上限を保持し、8,192操作で確定。300万全件新規・2,048は書込み予算のため未測定。300万のほかの間隔への補間は行わない。大規模でのA1単独・A0の速度も未測定。
- `data/first_difference.json` のnullは実施した検査内で該当がないという意味。性能試行中に毎回全件復元することは避けた。`pre.json` の事前照合では小規模全操作、`fullcheck.json` の追加照合では10万種類と混在で全出力・各確定点を個別確認。性能走行は全確定位置と理由・末尾復元時の総数・種類数・最初の支持済み入力の実行を検査。照合とベンチの境界を変更しない。
- `data/provenance.json` に109ソースとC2の個別SHA、Git tree、C2の出所、モデル識別を保持。`data/host_logs` には開始・終了記録および完了順を収録。これらと `kit/versions` により前の測定条件を保存した。`outer.comparison.diff` は実験用アダプタとC2原本を横並びで読むための比較であり、既存C2に適用するファイルではない。`kit/NSAD-C2-80fe8fa8.zip` の原本は無変更。

