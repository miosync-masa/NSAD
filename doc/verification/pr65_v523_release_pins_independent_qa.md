# 管理PR #65（V5.2.3 正式タグ台帳登録）独立QA報告書

|項目|内容|
|---|---|
|依頼|PR #65（`5ecb0ee094b70eb7451b599b7b260604f353d252`）の独立QA。正式タグ・注釈タグID・製品ツリー・歴史的記録の固定確認|
|基準main|`7f5d4a453fdcd118f45d3181d497867d612d4cbd`（#64マージ後）|
|判定|**GO**|
|禁止事項の遵守|mainへのマージ：未実施。製品コード変更：なし（PR #65 の差分は凍結台帳と試験の3ファイルのみ）|

## 1. 正式タグ `v5.2.3` の独立検証

PR #63 の引渡し手順（`doc/releases/v5.2.3_freeze_preparation.md`）が定める8ガードを、タグ作成後の実体に対して独立に再実行した。

|ガード|実測|判定|
|---|---|---|
|対象がPR #63のマージ結果であること|`gh api pulls/63 → merge_commit_sha = e00697c0b26bf0e66d32d7fd9341b113a2f557b3`、`merged=true`、base=`main`、head=`release/v5.2.3-freeze-prep`。タグの指す先と完全一致|一致|
|承認済み製品がタグ対象の祖先|`git merge-base --is-ancestor 669699cd e00697c0` → OK|OK|
|タグ対象がmainの祖先|`git merge-base --is-ancestor e00697c0 origin/main` → OK|OK|
|製品バイト不変|`git diff --exit-code 669699cd e00697c0 -- lambda3_detector context_conditioned_nsad phase2_embedded pyproject.toml` → 空|OK|
|ダイジェスト照合|独立再計算 `0a326c023254dc66aa14dfee717a04e4c55942935ad2e010272118d774bfbaa4`。タグ注釈本文の値と一致|一致|
|多重タグ防止|作成前にリモートに `v5.2.3` は不在（PR #63 監査時に確認済み）|OK|
|注釈タグの指す先|`git rev-parse 'v5.2.3^{commit}' = e00697c0b26bf0e66d32d7fd9341b113a2f557b3`|一致|
|公開後の確認|`git ls-remote` でタグオブジェクト `128758fcd738018c5a89aa7782f26a946f0109ac`、被参照 `e00697c0…` を確認|OK|

注釈タグの実体：

```
object e00697c0b26bf0e66d32d7fd9341b113a2f557b3
type commit
tag v5.2.3
tagger miosync-masa <...> 1796812554 +0900

NSAD V5.2.3 approved product 0a326c023254dc66aa14dfee717a04e4c55942935ad2e010272118d774bfbaa4
```

タグ本文が製品ダイジェストを内包しており、タグ自身が製品同一性の証跡になっている。**手順書どおりに付与されたことを独立に確認した。**

タグ時点の製品ツリーSHAも承認済みmainと同一である。

|対象|`lambda3_detector`|`phase2_embedded`|`context_conditioned_nsad`|
|---|---|---|---|
|`e00697c0`（タグ）|`d91c1001e6a487bdbf3f645445b6d13cf83ce700`|`9ffbfbae024563b5f79e550e666dcca156b7ade2`|`e5f204d3d39bb37857f9cb5c4ad55ac21e55478c`|
|`669699cd`（承認済み）|同一|同一|同一|

## 2. PR #65 の差分

3ファイル・+36/-7。製品コードへの変更はない。

|ファイル|内容|
|---|---|
|`tests/freeze_guards/_freeze_manifest.py`|`v5.2.3` の RELEASES 行と PINNED_TAGS 項目を追加。`V523_APPROVED_PRODUCT_COMMIT` と `V523_ANNOTATED_TAG` を新設。`ACTIVE_TREE_BASELINE` を定数参照に変更（値は不変）|
|`tests/freeze_guards/_git.py`|`object_id()` を追加（`rev-parse --verify`。commitへ剥がさずにオブジェクトIDを取得する＝注釈タグオブジェクトの固定に必要）|
|`tests/freeze_guards/test_release_provenance.py`|`test_v523_promotes_approved_product_bytes` を追加。順序検査に `v5.2.3` を追加。重複検査の対象から `v5.2.3` を除外|

## 3. 製品ツリーの固定

新設 `test_v523_promotes_approved_product_bytes` は次を主張する。

```python
assert _git.is_ancestor(V523_APPROVED_PRODUCT_COMMIT, commit)
for path in ["lambda3_detector", "context_conditioned_nsad", "phase2_embedded", "pyproject.toml"]:
    assert _git.object_id(f"{commit}:{path}") == _git.object_id(f"{V523_APPROVED_PRODUCT_COMMIT}:{path}")
assert _git.object_id("refs/tags/v5.2.3^{tag}") == V523_ANNOTATED_TAG
```

これは**ツリーオブジェクトID単位**の固定であり、従来の16桁ダイジェスト固定より強い。ツリーSHAの同一性は配下の全バイト・全モード・全パスの同一性と同値で、ファイル列挙漏れの余地がない。加えて注釈タグオブジェクトIDそのものを固定するため、同一コミットへタグを張り替える（再注釈）操作も検知される。

## 4. 歴史的記録の保持

|対象|結果|
|---|---|
|RELEASES 既存5行（`v5.2`／`v5.2.1`／`v5.2.2-candidate`／`v5.2.3-candidate`／`pr57-candidate`）|コミット・ダイジェストとも**無変更**|
|`v5.2.3` 新規行|`e00697c0`、`CORE_ENGINE=f4af106cecb02f4d`、`CONTEXT_ENGINE=46049b6544f81b34`。タグ時点のバイトから**独立再計算して一致**|
|PINNED_TAGS 既存2件|`v5.2-frozen`→`44ad3bfb…`（軽量タグ、リモート実体と一致）、`v5.2.1`→`24d47b39…`（注釈タグ `ede4d02` の被参照、一致）|
|PINNED_TAGS 新規|`v5.2.3` → `RELEASES["v5.2.3"][0]`。台帳内で一意に束縛され、二重管理にならない|
|その他の歴史的タグ|`v5.1-frozen`／`v5.1-causal-sequential`／`v5.2-stateful-streaming`／`v5.2.1-preprod`／`v5-cycle5-frozen`／`v5-cycle5-candidate`／`v4-cycle4-frozen`／`v0.1.0` すべてリモートに存続。削除・移動なし|
|順序検査|`v5.2 → v5.2.1 → v5.2.2-candidate → v5.2.3-candidate → pr57-candidate → v5.2.3` の祖先連鎖を主張。`6028673 → e00697c0` の祖先関係を独立確認|

## 5. 緩和箇所の評価と補償

本PRは重複検査を緩和している。

```python
-def test_every_release_has_a_distinct_core_engine()
+def test_historical_candidates_have_distinct_core_engines()
+    historical = set(RELEASES) - {"v5.2.3"}
```

**緩和は必然である。** 正式凍結は承認済み製品のバイトをそのまま昇格させる操作であり、`v5.2.3` の `CORE_ENGINE` は `pr57-candidate` と必ず一致する。旧不変条件（全リリースの相互相異）は、正しい凍結によって破られる。

**緩和は補償されている。**

1. `test_release_digests_match_the_committed_bytes` は `v5.2.3` 行も含めてダイジェストをGitに対して検証する（除外されていない）。
2. `test_v523_promotes_approved_product_bytes` が製品4パスをツリーオブジェクトIDで固定する。16桁ダイジェストより強い同一性であり、「どのリリースか言えなくなる」という旧不変条件の目的は、より強い形で達成されている。
3. `test_pinned_tags_have_not_moved` がタグと行の束縛を主張する。
4. 除外は文字列リテラル `"v5.2.3"` 一件のみで、他リリース間の相互相異は従来どおり主張される。

### 緩和後の検知能力（突然変異検知）

台帳を変異させ、`tests/freeze_guards/test_release_provenance.py` の20試験が検知するかを独立に測定した。

|変異|内容|結果|
|---|---|---|
|—|未変異|20 passed|
|N1|`v5.2.3` 行を `f33f2e9`（**製品バイトが同一**の凍結準備PR先端）へ|**検知**（1 failed）|
|N2|`V523_ANNOTATED_TAG` を別値へ|**検知**|
|N3|`V523_APPROVED_PRODUCT_COMMIT` を `v5.2.1` のコミットへ|**検知**|
|N4|`v5.2.3` 行の `CORE_ENGINE` ダイジェストを破壊|**検知**|
|N5|`PINNED_TAGS["v5.2.3"]` を別コミットへ直書き|**検知**|

**5/5検知。** 特にN1は重要である。製品バイトが同一の別コミットを指しても拒否されるため、「正式タグは準備PRのマージ結果でなければならない」という不動性が実際に機能している。

統合状態（#50との併合）でも `tests/freeze_guards` は66 passed・3 skipped、タグ不動性関連5試験はすべて成功した。実Optimizedホスト（AMD EPYC 9V74）上でも同じ66 passed・3 skippedを確認した。

## 6. 観測（非阻害）

N1 の検知者は `test_pinned_tags_have_not_moved` のみである（`test_v523_promotes_approved_product_bytes` は製品バイト同一のため通過する）。タグと RELEASES 行の束縛は単一の試験で担保されており冗長性がない。欠陥ではないが、将来その試験が緩められた場合に気づきにくい。

## 7. 判定

|#|条件|結果|
|---|---|---|
|1|正式タグ|充足。手順書8ガードを独立再実行し全一致。タグ対象＝PR #63のマージ結果|
|2|注釈タグID|充足。`128758fcd738018c5a89aa7782f26a946f0109ac` を台帳に固定し、`object_id` で剥がさず照合。変異N2を検知|
|3|製品ツリー|充足。4パスをツリーオブジェクトIDで固定。独立確認でも承認済みmainと完全同一|
|4|歴史的記録の固定|充足。既存5行・固定タグ2件は無変更、他の歴史的タグも存続。新規行のダイジェストは独立再計算で一致|

### **GO**

PR #65 は V5.2.3 正式タグの来歴を正しく台帳へ登録している。重複検査の緩和は正しい凍結がもたらす必然であり、より強いツリーオブジェクトID固定で補償されている。検知能力は変異5件すべてで確認した。

**マージは所有者の判断に委ねる。本監査では実施しない。**
