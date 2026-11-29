"""Reader-fd source wiring checks, not native loader or thread execution."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


class FastReaderFdSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / "crates/spark-runtime/src/fast_weights/mod.rs").read_text()
        cls.ring = (ROOT / "crates/spark-runtime/src/fast_weights/zerocopy_ring.rs").read_text()
        cls.loader = cls.source.split("fn load_shards_zerocopy<", 1)[1].split("#[cfg(test)]", 1)[0]
        cls.scalar = cls.source.split("fn load_shard_expert_scalar_slab<", 1)[1].split("fn load_shards_zerocopy<", 1)[0]
        cls.reader = cls.ring.split("pub(super) fn worker_loop(", 1)[1].split("pub(super) fn take_ready(", 1)[0]

    def test_exact_selected_file_is_owned_per_shard_and_evicted_on_drop(self):
        acquire = self.ring.split("fn acquire(&self", 1)[1].split("fn finish_job(", 1)[0]
        self.assertIn("direct_io::open_direct(&self.path)", acquire)
        self.assertIn("File::open(&self.path)", acquire)
        self.assertIn("Arc::new(OpenedShard { file, using_direct })", acquire)
        drop_impl = self.ring.split("impl Drop for OpenedShard", 1)[1].split("impl ShardFdSlot", 1)[0]
        self.assertIn("if !self.using_direct", drop_impl)
        self.assertIn("evict_page_cache(&self.file);", drop_impl)

    def test_reader_derives_raw_descriptor_from_its_owned_arc_inside_worker(self):
        self.assertIn("shard.acquire(aligned).and_then(|opened| {", self.reader)
        self.assertIn("opened.file.as_raw_fd()", self.reader)
        self.assertLess(self.reader.index("opened.file.as_raw_fd()"), self.reader.index("shard.finish_job()"))
        self.assertNotIn("into_raw_fd", self.reader)
        self.assertNotIn("drop(opened)", self.reader)

    def test_synchronous_scalar_read_keeps_its_borrowed_descriptor(self):
        self.assertIn("let raw_fd = {", self.scalar)
        self.assertIn("file.as_raw_fd()", self.scalar)
        self.assertIn("read_expert_scalar_slab(raw_fd, false, tensors, layout)?", self.scalar)
        self.assertLess(self.scalar.index("file.as_raw_fd()"), self.scalar.index("read_expert_scalar_slab("))

    def test_reader_does_not_reopen_path_directly_and_stops_on_cancel(self):
        self.assertNotIn("File::open", self.reader)
        self.assertNotIn("open_direct", self.reader)
        self.assertIn("direct_io::read_into_slice(", self.reader)
        self.assertIn("if guard.cancelled || guard.next_job >= jobs.len()", self.reader)
        self.assertIn("guard.cancelled = true;", self.reader)

    def test_scoped_workers_cancel_on_drop_and_avoid_blocking_sync(self):
        self.assertIn("let _cancel_on_drop = CancelPoolOnDrop(pool_ref);", self.loader)
        self.assertLess(self.loader.index("run_result?;"), self.loader.index("submitter.drain()?;"))
        for forbidden in ("synchronize(", "process::exit", "process::abort"):
            self.assertNotIn(forbidden, self.loader)
            self.assertNotIn(forbidden, self.ring)

    def test_native_ownership_pattern_regression_is_defined_not_executed(self):
        native = self.source.split("fn reader_owned_clone_survives_parent_drop_and_path_removal", 1)[1].split(
            "fn meta(", 1
        )[0]
        self.assertIn("let reader_file = parent_file.try_clone()?", native)
        self.assertLess(native.index("remove_file(&path)?"), native.index("std::thread::spawn"))
        self.assertIn("let raw_fd = reader_file.as_raw_fd()", native)
        self.assertLess(native.index("drop(parent_file)"), native.index("ready.send(())?"))
        self.assertIn("wait.recv_timeout", native)
        self.assertIn("direct_io::read_tensor_aligned(raw_fd, 0, 4, false)?", native)


if __name__ == "__main__":
    unittest.main()
