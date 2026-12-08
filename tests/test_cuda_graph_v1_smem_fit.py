"""the v1 decode-graph bank is skipped, with one log line, when
`paged_attention_v1`'s shared memory cannot fit on the device.

`paged_attention_v1` stages one fp32 logit per KV token of the whole block table in
dynamic shared memory, so its need is fixed by `max_blocks_per_seq`, not by the
bucket. On sm_120 (101,376 B opt-in per block) a 2,048-block table at block_size 16
needs 131,584 B, and every v1 bucket used to fail and warn on its own. The device
opt-in maximum is mocked here, so this runs on CPU without a GPU.
"""
import types
import unittest
from unittest import mock

import tnd.attention as attn
from tnd.cuda_graph import CUDAGraphRunner, _v1_bank_unfit_reason

SM120_OPTIN = 101_376
SM90_OPTIN = 232_448


def _fake_runner(*, max_blocks=2048, head_dim=128, block_size=16, fi=True,
                 own_attention=False, buckets=(1, 2, 4)):
    calls = {"v1": [], "fi": []}
    fake = types.SimpleNamespace(
        buckets=list(buckets),
        _mla_template=None,
        _fi_template=object() if fi else None,
        _own_attention=own_attention,
        kv_cache=types.SimpleNamespace(head_dim=head_dim, block_size=block_size),
        max_blocks_per_seq=max_blocks,
        device="cuda:0",
        _graphs={}, _graphs_fi={}, _graphs_mla={},
        _capture_poisoned=False, _capture_root_error=None,
        _POOL_STILL_RECORDING=CUDAGraphRunner._POOL_STILL_RECORDING,
    )
    fake._note_capture_failure = (
        lambda b, f, e: CUDAGraphRunner._note_capture_failure(fake, b, f, e))

    def _capture(bucket):
        calls["v1"].append(bucket)
        fake._graphs[bucket] = object()

    def _capture_fi(bucket):
        calls["fi"].append(bucket)
        fake._graphs_fi[bucket] = object()

    fake._capture = _capture
    fake._capture_fi = _capture_fi
    return fake, calls


def _optin(value):
    return mock.patch.object(attn, "device_smem_optin_bytes", lambda idx: value)


class SmemSizeTest(unittest.TestCase):
    def test_matches_the_ticket_number(self):
        # The exact figure the sm_120 start log printed.
        self.assertEqual(attn.paged_attention_v1_smem_bytes(128, 16, 2048), 131_584)

    def test_fits_decision(self):
        with _optin(SM120_OPTIN):
            self.assertFalse(attn.paged_attention_v1_fits(128, 16, 2048))
            # 1,024 blocks: (128 + 16 * 1024) * 4 = 66,048 B, under the sm_120 cap.
            self.assertTrue(attn.paged_attention_v1_fits(128, 16, 1024))
        with _optin(SM90_OPTIN):
            self.assertTrue(attn.paged_attention_v1_fits(128, 16, 2048))
        with _optin(None):  # unknown cap: launch as before
            self.assertTrue(attn.paged_attention_v1_fits(128, 16, 2048))

    def test_under_the_default_cap_never_asks_the_device(self):
        def boom(idx):
            raise AssertionError("queried the device for a launch under 48 KiB")
        with mock.patch.object(attn, "device_smem_optin_bytes", boom):
            self.assertTrue(attn.paged_attention_v1_fits(128, 16, 512))


class UnfitReasonTest(unittest.TestCase):
    def test_sm120_long_table_is_unfit(self):
        fake, _ = _fake_runner()
        with _optin(SM120_OPTIN):
            reason = _v1_bank_unfit_reason(fake)
        self.assertIn("131584 B", reason)
        self.assertIn("101376 B", reason)

    def test_sm90_fits(self):
        fake, _ = _fake_runner()
        with _optin(SM90_OPTIN):
            self.assertIsNone(_v1_bank_unfit_reason(fake))

    def test_banks_that_do_not_run_v1_are_not_judged(self):
        with _optin(SM120_OPTIN):
            self.assertIsNone(_v1_bank_unfit_reason(_fake_runner(own_attention=True)[0]))
            # head_dim 96: decode takes the torch fallback, not v1.
            self.assertIsNone(_v1_bank_unfit_reason(_fake_runner(head_dim=96)[0]))


class CaptureAllSkipTest(unittest.TestCase):
    def test_sm120_skips_v1_with_one_line_and_fi_captures(self):
        fake, calls = _fake_runner()
        with _optin(SM120_OPTIN), self.assertLogs("tnd.cuda_graph", "WARNING") as logs:
            CUDAGraphRunner.capture_all(fake)
            CUDAGraphRunner.capture_all(fake)  # a second pass (fp8 rewarm) logs nothing new
        self.assertEqual(calls["v1"], [])
        self.assertEqual(sorted(fake._graphs_fi), [1, 2, 4])
        self.assertEqual(len(logs.records), 1)
        self.assertIn("Skipping the v1 CUDA-graph bank (3 buckets)", logs.output[0])
        self.assertFalse(fake._capture_poisoned)

    def test_sm90_still_captures_v1(self):
        fake, calls = _fake_runner()
        with _optin(SM90_OPTIN):
            CUDAGraphRunner.capture_all(fake)
        self.assertEqual(sorted(calls["v1"]), [1, 2, 4])
        self.assertEqual(sorted(calls["fi"]), [1, 2, 4])

    def test_capture_bucket_skips_v1_beside_flashinfer(self):
        fake, calls = _fake_runner()
        with _optin(SM120_OPTIN):
            CUDAGraphRunner.capture_bucket(fake, 4)
        self.assertEqual(calls, {"v1": [], "fi": [4]})

    def test_capture_bucket_without_flashinfer_raises_before_any_launch(self):
        fake, calls = _fake_runner(fi=False)
        with _optin(SM120_OPTIN):
            with self.assertRaisesRegex(RuntimeError, "cannot capture bucket=4"):
                CUDAGraphRunner.capture_bucket(fake, 4)
        self.assertEqual(calls["v1"], [])
        self.assertFalse(fake._capture_poisoned)


if __name__ == "__main__":
    unittest.main()
