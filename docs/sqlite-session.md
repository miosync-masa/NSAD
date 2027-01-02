# SQLiteSession · opt-in local storage candidate

Native core v3 and context v2 remain the defaults. SQLiteSession is a separate import.
It owns one engine, a trusted directory, one writer thread and a replayable source.
It never changes reference fitting, threshold selection or notification policies.
Use local files on a filesystem with supported SQLite locking and WAL semantics.
The Python sqlite3 module with SQLite 3.24+ is required for this option.

## Reference requirements

Use a continuous, representative interval of healthy operation for fitting. Check timestamps and sampling gaps before fitting. `reference_sufficient=True` indicates that the minimum computational requirements for the reference have been met. It does not guarantee that the reference covers all normal operating conditions or that future false-alarm rates will remain low.

Reserve the legacy practice of joining rows after filtering non-finite values for reproducing historical comparisons. Adjacent retained rows can span a gap. Validate coverage and detection performance separately on the target equipment.

Resuming a session restores the fitted models. It provides no additional evidence of reference coverage.

## Migration and restart

Save an ordinary engine with fitted models included at a known **next operation**
position. Before importing it, verify the file, the input prefix and the identity
of the producer independently. Keep the original as an immutable rollback anchor.
The caller must supply the same stream, unique generation and trusted SHA-256 of
this file (whole bytes, not the native payload digest) on restart.

```python
from context_conditioned_nsad.sqlite_store import SQLiteSession

# seed_hash comes from a trusted manifest for the fitted, unused model.
options = dict(kind="context", stream="line-1", generation="run-0001",
               seed_sha256=seed_hash)
with SQLiteSession.create("session.db", "seed.v2", position=0, **options) as s:
    output = s.step_frame(0, vector, "idle", frame_id=1, timestamp=10.)
    s.notify_comm_loss(1, 20., reason="timeout")
    ack = s.commit()                 # acknowledge [0, 2) only now
    s.backup("quiescent.db")

with SQLiteSession.resume("session.db", min_position=ack, **options) as s:
    summary = s.operational_summary()
    s.export_checkpoint("rollback.v2")
    final_events = s.flush(2)        # terminal operation, commits on success
    assert s.committed == 3
```

Use `kind="core"` and omit the tag for an unconditioned v3 seed. Pass one vector,
a Python int frame ID or None, and a float timestamp or None. Keep values and
outputs immutable during processing. Source offsets must count every step, loss
notification and flush, including HOLD and rejected timestamps. Persist any
upstream transformation state consistently at the same offset or reconstruct it
by replay outside the engine. No acknowledgement of downstream delivery is implied.

## What is durable

```text
trusted native seed → verified engine → step / loss / flush → provisional output
                             ↓                         ↓
                 HOLD on thin/unknown tag      ordered receipt digest
                             ↓                         ↓
        BEGIN IMMEDIATE → counts + receipt + head(state, position, chain) → COMMIT
                                                                                ↓
                                                                      next input ACK
```

The SQLite file plus any live WAL is authoritative. The seed holds the original
models and migration baseline. The head holds native dynamic state with an empty
tag history slot. The counts table stores exact totals. Recovery checks the
receipt chain, the head digest and per-tag totals against the seed plus held
receipts, then restores native model and numerical identity and reattaches the
delta sink. No model rebuild. The native CUSUM ledger stays in the engine.
Storage grows with receipts, distinct tags and native state. Startup verifies
all history. A full summary merges pending deltas and costs memory proportional
to the complete dictionary. Explicit export requires a committed frontier.

`position` includes provisional work. `committed` is the next durable input.
A duplicate committed operation with identical content returns None without
redelivery. A gap, pending duplicate, conflicting content, operation before the
migrated prefix or new input after flush fails. Replay starts at the recovered
frontier. A resumed source must still possess the missing suffix. A migrated
seed alone cannot attest its original stream position or prove it was unflushed.
Never import a terminal stream as a new live stream.

Default batch limits for this opt-in API are 2048 operations, 2048 changed
keys and 1048576 logical key bytes (12 plus UTF-8 length for each new pending
key). Override via `operations`, `keys`, `octets`. A potential new HOLD key
that would overflow commits **before** entering the engine. A key that alone
exceeds capacity fails without advancing it. Exact limits trigger commit after
the completed operation. The limits cover deltas, not process RSS or disk space.

## Failure and retirement

WAL, synchronous FULL, fullfsync on, auto-checkpoint 1000 pages, zero lock wait.
On a StoreError, native validation error, SQLite or filesystem error stop
delivery, close and reopen. A failed mutation or ambiguous commit invalidates the
session. Closing never commits pending work. Reconcile the last trusted ACK with
the recovered position. Reuse the same generation and exact operation payloads
for any uncertain replay. Never delete a sidecar to repair a failure or silently
create a new store. Keep failed creations and incomplete backup targets isolated.
Only one writer is supported. A competing stale commit is rejected. Provide
an independent monotone ACK floor to detect an obsolete copy. Whole-store
rollback without a trusted floor and hostile edits are outside this guarantee.
Native pickle checkpoints and DBs can execute code. Use trusted files only.
Unkeyed hashes detect accidental changes. They do not authenticate writers.

Back up to a fresh file with `backup` at quiescence and reopen the result to
verify it before retention. Never copy a live database file alone. For native
rollback export at quiescence and save its verified position and hash with the
source manifest. Load with the corresponding native class. Native export omits
SQLite receipts and terminal flag. Never pass a database to a native loader or
resume from an index. Keep the database for deduplication, resume the native
pipeline at the recorded prefix, or restore the verified original and replay
from its position in isolation. No promise of power-loss survival, network
filesystem support or exactly-once external alarms is made.
