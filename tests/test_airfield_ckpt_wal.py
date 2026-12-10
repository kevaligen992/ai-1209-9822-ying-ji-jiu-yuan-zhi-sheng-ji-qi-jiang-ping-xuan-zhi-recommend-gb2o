"""Unit tests for airfield_ckpt_wal SQLite WAL ledger, locking, retraction, and rollback."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import time
import unittest

from heli_pad_selector.airfield_ckpt_wal import (
    AirfieldCheckpointLedger,
    CheckpointLedgerError,
    IdempotencyConflictError,
    OptimisticLockError,
)
from heli_pad_selector.dispatch_grad_acc import DispatchGradientAccumulator
from heli_pad_selector.rotor_hazard_gate import GatedSiteRecord, HazardHoldRecord
from heli_pad_selector.sector_shard_fold import SectorShardFolder


def _make_gated(idx: int, epoch: int = 1) -> GatedSiteRecord:
    return GatedSiteRecord(
        f"SEC::LZ-{idx:02d}::1000", f"LZ-{idx:02d}", "RIDGE-NORTH", 1000 + idx,
        (0.1 * idx, -0.2, 0.3, 0.4), 0.85, 0.8, 1.0, 1.0, 1.0, 0.1, False, 1, "", epoch,
    )


class TestAirfieldCkptWal(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = SectorShardFolder()
        self.grad_svc = DispatchGradientAccumulator()

    def _prepare_wave(self, ledger: AirfieldCheckpointLedger, indices: list[int]):
        snap = ledger.get_active_version().to_snapshot()
        recs = [_make_gated(i, epoch=snap.policy_epoch) for i in indices]
        fold_state = self.folder.fold_records(recs, snap.weights, snap.bias, snap.policy_epoch)
        step = self.grad_svc.apply_accumulated_step(snap, self.grad_svc.accumulate_micro_batch(snap, recs))
        return snap, fold_state, step

    def test_idempotent_commit_and_optimistic_version_conflict(self) -> None:
        ledger = AirfieldCheckpointLedger(":memory:")
        try:
            snap, fold_state, step = self._prepare_wave(ledger, [1, 2, 3])
            first = ledger.commit_wave("wave-alpha", snap.version_id, step, fold_state, (), "digest-alpha", self.folder)
            self.assertFalse(first.idempotent_replay)
            self.assertEqual(first.version_id, 2)

            replay = ledger.commit_wave("wave-alpha", snap.version_id, step, fold_state, (), "digest-alpha", self.folder)
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.version_id, first.version_id)

            with self.assertRaises(IdempotencyConflictError):
                ledger.commit_wave("wave-alpha", first.version_id, step, fold_state, (), "digest-different", self.folder)
            with self.assertRaises(OptimisticLockError):
                ledger.commit_wave("wave-beta", 1, step, fold_state, (), "digest-beta", self.folder)
        finally:
            ledger.close()

    def test_wal_file_mode_and_rollback_bumps_policy_epoch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            ledger = AirfieldCheckpointLedger(os.path.join(tmp_dir, "airfield.sqlite3"))
            try:
                self.assertEqual(ledger.journal_mode, "wal")
                v1 = ledger.get_active_version()
                _, fold_state, step = self._prepare_wave(ledger, [1, 2])
                c1 = ledger.commit_wave("wave-1", v1.version_id, step, fold_state, (), "d1", self.folder)
                self.assertEqual(c1.version_id, 2)

                rb = ledger.rollback_to_version(v1.version_id)
                self.assertEqual((rb.new_version_id, rb.new_policy_epoch), (3, 2))
                self.assertEqual((rb.snapshot.weights, rb.snapshot.bias), (v1.weights, v1.bias))
                active = ledger.get_active_version()
                self.assertEqual((active.version_id, active.rolled_back_from), (3, 2))
            finally:
                ledger.close()

    def test_late_site_retraction_persisted_in_wal(self) -> None:
        ledger = AirfieldCheckpointLedger(":memory:")
        try:
            v1, fold_all, step = self._prepare_wave(ledger, [1, 2, 3, 4])
            c1 = ledger.commit_wave("wave-retract-src", v1.version_id, step, fold_all, (), "d-src", self.folder)
            retract = ledger.retract_from_commit("retract-lz04", "wave-retract-src", c1.version_id, ["LZ-04"], self.folder)
            self.assertFalse(retract.idempotent_replay)
            self.assertEqual((retract.retracted_count, retract.remaining_active_count), (1, 3))

            expected_clean = self.folder.fold_records([_make_gated(i) for i in [1, 2, 3]], v1.weights, v1.bias, v1.policy_epoch)
            self.assertEqual(retract.new_state_digest, expected_clean.state_digest)

            replay = ledger.retract_from_commit("retract-lz04", "wave-retract-src", c1.version_id, ["LZ-04"], self.folder)
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.version_id, retract.version_id)
        finally:
            ledger.close()

    def test_hazard_holds_persisted_and_queryable(self) -> None:
        ledger = AirfieldCheckpointLedger(":memory:")
        try:
            snap, fold_state, step = self._prepare_wave(ledger, [1, 2])
            holds = (
                HazardHoldRecord("LZ-WIRE", "RIDGE-NORTH", "wire_strike_clearance", 0.91, 1, 1005),
                HazardHoldRecord("LZ-DUST", "CANYON-WEST", "severe_brownout_dust", 0.87, 1, 1006),
            )
            receipt = ledger.commit_wave("wave-holds", snap.version_id, step, fold_state, holds, "d-holds", self.folder)
            self.assertEqual(receipt.hold_count, 2)
            rows = ledger.list_holds("wave-holds")
            self.assertEqual((len(rows), rows[0]["site_id"]), (2, "LZ-WIRE"))
        finally:
            ledger.close()

    def test_stale_policy_epoch_rejected_at_commit(self) -> None:
        ledger = AirfieldCheckpointLedger(":memory:")
        try:
            v1, fold_state, step = self._prepare_wave(ledger, [1, 2])
            ledger.commit_wave("w1", v1.version_id, step, fold_state, (), "d1", self.folder)
            rb = ledger.rollback_to_version(v1.version_id)
            with self.assertRaises(OptimisticLockError):
                ledger.commit_wave("w-stale-epoch", rb.new_version_id, step, fold_state, (), "d-stale", self.folder)
        finally:
            ledger.close()

    def test_rollback_unknown_version_raises_ledger_error(self) -> None:
        ledger = AirfieldCheckpointLedger(":memory:")
        try:
            with self.assertRaises(CheckpointLedgerError):
                ledger.rollback_to_version(999)
        finally:
            ledger.close()

    def test_consecutive_retractions_match_one_shot_removal(self) -> None:
        folder = self.folder
        ledger = AirfieldCheckpointLedger(":memory:")
        try:
            v1, fold_all, step = self._prepare_wave(ledger, [1, 2, 3, 4])
            c1 = ledger.commit_wave("wave-inc", v1.version_id, step, fold_all, (), "d-inc", folder)

            r1 = ledger.retract_from_commit("ret-a", "wave-inc", c1.version_id, ["LZ-03"], folder)
            self.assertEqual((r1.retracted_count, r1.remaining_active_count), (1, 3))
            r2 = ledger.retract_from_commit("ret-b", "wave-inc", r1.version_id, ["LZ-04"], folder)

            # Incremental withdrawal must equal one-shot removal of both sites and
            # must equal the state where neither site ever entered the ranking.
            clean = folder.fold_records(
                [_make_gated(i) for i in [1, 2]], v1.weights, v1.bias, v1.policy_epoch
            )
            self.assertEqual(r2.new_state_digest, clean.state_digest)
            self.assertEqual((r2.retracted_count, r2.remaining_active_count), (2, 2))

            one_shot_ledger = AirfieldCheckpointLedger(":memory:")
            try:
                v1b, fold_b, step_b = self._prepare_wave(one_shot_ledger, [1, 2, 3, 4])
                c1b = one_shot_ledger.commit_wave("wave-inc", v1b.version_id, step_b, fold_b, (), "d-inc", folder)
                r_one = one_shot_ledger.retract_from_commit(
                    "ret-both", "wave-inc", c1b.version_id, ["LZ-03", "LZ-04"], folder
                )
                self.assertEqual(r2.new_state_digest, r_one.new_state_digest)
                self.assertEqual(r2.remaining_active_count, r_one.remaining_active_count)
            finally:
                one_shot_ledger.close()

            # The first withdrawn site must not re-enter the ranking after the second
            # withdrawal, and surviving weights must match the never-ingested state.
            head = ledger.get_commit_record("ret-b")
            self.assertIsNotNone(head)
            restored = folder.deserialize_state(json.loads(head["fold_state_json"]))
            ranked_ids = [e.site_id for e in folder.rank_sites(restored)]
            self.assertEqual(ranked_ids, ["LZ-01", "LZ-02"])
            self.assertEqual(restored.total_weight_micro, clean.total_weight_micro)
            self.assertEqual(restored.weighted_score_sum_micro, clean.weighted_score_sum_micro)
        finally:
            ledger.close()

    def test_post_rollback_late_retraction_fenced_and_preserved(self) -> None:
        folder = self.folder
        ledger = AirfieldCheckpointLedger(":memory:")
        try:
            v1, fold_all, step = self._prepare_wave(ledger, [1, 2, 3, 4])
            c1 = ledger.commit_wave("wave-old", v1.version_id, step, fold_all, (), "d-old", folder)
            rb = ledger.rollback_to_version(v1.version_id)

            restored = ledger.get_active_version()
            versions_before = len(ledger.list_versions())
            late = ledger.retract_from_commit("ret-late", "wave-old", restored.version_id, ["LZ-04"], folder)

            # Rollback-restored ranking stays as-is: no new version, digest untouched.
            self.assertTrue(late.fenced)
            self.assertFalse(late.idempotent_replay)
            self.assertEqual(late.version_id, restored.version_id)
            self.assertEqual(late.new_state_digest, restored.state_digest)
            after = ledger.get_active_version()
            self.assertEqual((after.version_id, after.state_digest), (restored.version_id, restored.state_digest))
            self.assertEqual(len(ledger.list_versions()), versions_before)

            # Withdrawal evidence is persisted, not deleted.
            evidence = ledger.get_commit_record("ret-late")
            self.assertIsNotNone(evidence)
            self.assertEqual(evidence["status"], "FENCED")
            self.assertEqual(evidence["source_commit_key"], "wave-old")
            self.assertEqual(evidence["retracted_count"], 1)

            # Retrying the same withdrawal adds no version and replays the fenced receipt.
            replay = ledger.retract_from_commit("ret-late", "wave-old", restored.version_id, ["LZ-04"], folder)
            self.assertTrue(replay.idempotent_replay)
            self.assertTrue(replay.fenced)
            self.assertEqual(replay.version_id, late.version_id)
            self.assertEqual(len(ledger.list_versions()), versions_before)
            self.assertEqual(rb.new_policy_epoch, after.policy_epoch)
            _ = c1
        finally:
            ledger.close()

    def test_retraction_in_current_epoch_after_rollback_still_applies(self) -> None:
        folder = self.folder
        ledger = AirfieldCheckpointLedger(":memory:")
        try:
            v1, fold_all, step = self._prepare_wave(ledger, [1, 2, 3, 4])
            ledger.commit_wave("wave-pre-rollback", v1.version_id, step, fold_all, (), "d-pre", folder)
            rb = ledger.rollback_to_version(v1.version_id)

            # A new wave committed at the bumped epoch remains retractable.
            snap2 = ledger.get_active_version().to_snapshot()
            recs2 = [_make_gated(i, epoch=snap2.policy_epoch) for i in [5, 6, 7]]
            fold2 = folder.fold_records(recs2, snap2.weights, snap2.bias, snap2.policy_epoch)
            step2 = self.grad_svc.apply_accumulated_step(snap2, self.grad_svc.accumulate_micro_batch(snap2, recs2))
            c2 = ledger.commit_wave("wave-post-rollback", rb.new_version_id, step2, fold2, (), "d-post", folder)

            ret = ledger.retract_from_commit("ret-new-epoch", "wave-post-rollback", c2.version_id, ["LZ-06"], folder)
            self.assertFalse(ret.fenced)
            self.assertEqual((ret.retracted_count, ret.remaining_active_count), (1, 2))
            clean = folder.fold_records(
                [_make_gated(i, epoch=snap2.policy_epoch) for i in [5, 7]],
                snap2.weights, snap2.bias, snap2.policy_epoch,
            )
            self.assertEqual(ret.new_state_digest, clean.state_digest)
        finally:
            ledger.close()

    def test_restart_resume_retraction_batch_adds_no_growth(self) -> None:
        folder = self.folder
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = os.path.join(tmp_dir, "airfield.sqlite3")
            ledger = AirfieldCheckpointLedger(db_path)
            try:
                v1, fold_all, step = self._prepare_wave(ledger, list(range(1, 41)))
                c1 = ledger.commit_wave("wave-bulk", v1.version_id, step, fold_all, (), "d-bulk", folder)
                # Apply a batch of 30 consecutive single-site retractions.
                expected = fold_all
                head_version = c1.version_id
                for idx in range(1, 31):
                    site = f"LZ-{idx:02d}"
                    expected = folder.retract_sites(expected, [site])
                    ret = ledger.retract_from_commit(
                        f"ret-bulk-{idx:02d}", "wave-bulk", head_version, [site], folder
                    )
                    self.assertEqual(ret.new_state_digest, expected.state_digest)
                    head_version = ret.version_id
                self.assertEqual(ret.remaining_active_count, 10)
            finally:
                ledger.close()

            # Restart on the same WAL database and resume: replaying the whole batch
            # must be idempotent, adding no versions and no commit rows.
            ledger2 = AirfieldCheckpointLedger(db_path)
            try:
                versions_before = len(ledger2.list_versions())
                t0 = time.perf_counter()
                for idx in range(1, 31):
                    replay = ledger2.retract_from_commit(
                        f"ret-bulk-{idx:02d}", "wave-bulk", ledger2.get_active_version().version_id,
                        [f"LZ-{idx:02d}"], folder,
                    )
                    self.assertTrue(replay.idempotent_replay)
                    self.assertFalse(replay.fenced)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(len(ledger2.list_versions()), versions_before)
                # 30 idempotent replays are O(1) primary-key lookups; keep a generous
                # ceiling so the check stays stable on slow CI hosts.
                self.assertLess(elapsed_ms, 5000.0)
                # Evidence rows for the whole batch survived the restart intact.
                for idx in (1, 15, 30):
                    evidence = ledger2.get_commit_record(f"ret-bulk-{idx:02d}")
                    self.assertIsNotNone(evidence)
                    self.assertEqual(evidence["status"], "RETRACTED")
                    self.assertEqual(evidence["source_commit_key"], "wave-bulk")
                self.assertIsNone(ledger2.get_commit_record("ret-bulk-31"))
                # A fresh late retraction after restart still applies on the chain head.
                nxt = ledger2.retract_from_commit(
                    "ret-bulk-31", "wave-bulk", ledger2.get_active_version().version_id, ["LZ-31"], folder
                )
                expected_after_restart = folder.retract_sites(expected, ["LZ-31"])
                self.assertEqual(nxt.new_state_digest, expected_after_restart.state_digest)
                self.assertEqual(nxt.remaining_active_count, 9)
            finally:
                ledger2.close()

    def test_old_schema_database_is_migrated_and_backfilled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = os.path.join(tmp_dir, "airfield.sqlite3")
            conn = sqlite3.connect(db_path)
            try:
                conn.executescript(
                    "CREATE TABLE airfield_versions ("
                    "version_id INTEGER PRIMARY KEY AUTOINCREMENT, policy_epoch INTEGER NOT NULL, "
                    "wave_index INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, "
                    "state_digest TEXT NOT NULL, is_active INTEGER NOT NULL, rolled_back_from INTEGER, created_at_s INTEGER NOT NULL);"
                    "CREATE TABLE sortie_commits ("
                    "commit_key TEXT PRIMARY KEY, version_id INTEGER NOT NULL, policy_epoch INTEGER NOT NULL, "
                    "payload_digest TEXT NOT NULL, sector_count INTEGER NOT NULL, active_site_count INTEGER NOT NULL, "
                    "retracted_count INTEGER NOT NULL, grad_micro_json TEXT NOT NULL, fold_state_json TEXT NOT NULL, "
                    "status TEXT NOT NULL, created_at_s INTEGER NOT NULL);"
                    "CREATE TABLE hazard_holds ("
                    "hold_id INTEGER PRIMARY KEY AUTOINCREMENT, commit_key TEXT NOT NULL, site_id TEXT NOT NULL, "
                    "sector_id TEXT NOT NULL, reason TEXT NOT NULL, risk_score REAL NOT NULL, policy_epoch INTEGER NOT NULL, "
                    "created_at_s INTEGER NOT NULL);"
                    "INSERT INTO airfield_versions (policy_epoch, wave_index, weights_json, bias, state_digest, is_active, rolled_back_from, created_at_s) "
                    "VALUES (1, 0, '[-0.45, -0.25, -0.4, 0.55]', 0.15, 'genesis_airfield_state', 1, NULL, 1);"
                    "INSERT INTO sortie_commits (commit_key, version_id, policy_epoch, payload_digest, sector_count, "
                    "active_site_count, retracted_count, grad_micro_json, fold_state_json, status, created_at_s) "
                    "VALUES ('legacy-ret', 1, 1, '{\"source\": \"legacy-wave\", \"sites\": [\"LZ-01\"]}', 0, 0, 1, '{}', '{}', 'RETRACTED', 2);"
                )
                conn.commit()
            finally:
                conn.close()

            ledger = AirfieldCheckpointLedger(db_path)
            try:
                record = ledger.get_commit_record("legacy-ret")
                self.assertIsNotNone(record)
                self.assertEqual(record["source_commit_key"], "legacy-wave")
                # Reopening must be a no-op migration (idempotent).
                ledger.close()
                ledger = AirfieldCheckpointLedger(db_path)
                self.assertEqual(ledger.get_commit_record("legacy-ret")["source_commit_key"], "legacy-wave")
            finally:
                ledger.close()

    def test_list_versions_tracks_full_history(self) -> None:
        ledger = AirfieldCheckpointLedger(":memory:")
        try:
            v1, fold_state, step = self._prepare_wave(ledger, [1, 2])
            ledger.commit_wave("w1", v1.version_id, step, fold_state, (), "d1", self.folder)
            ledger.rollback_to_version(1)
            versions = ledger.list_versions()
            self.assertEqual(len(versions), 3)
            self.assertEqual([v.is_active for v in versions], [False, False, True])
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()
