import sys
import os
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

build_dir = os.path.join(os.path.dirname(__file__), '..', 'build')
if os.path.isdir(build_dir):
    sys.path.insert(0, build_dir)

try:
    import torch
    from tnd import LLM, SamplingParams
except ImportError:
    torch = None

class TestAdvancedContinuousBatching(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch is None:
            raise unittest.SkipTest("PyTorch is required")

    def test_mocked_macbook_flow(self):
        """Runs everywhere by stubbing out the CUDA parts and checking function calls."""
        with patch('tnd.llm.GenerationModelRunner') as MockRunner, \
             patch('tnd.llm.Tokenizer') as MockTokenizer, \
             patch('tnd.llm.AutoConfig') as MockAutoConfig, \
             patch('tnd.llm.PagedAttentionEngine'), \
             patch('tnd.llm.worker_disabled', return_value=True), \
             patch('tnd.llm.InferenceWorker'):
            MockAutoConfig.from_pretrained.return_value = MagicMock(
                max_position_embeddings=2048,
            )
            # Setup stubs
            mock_runner_instance = MockRunner.return_value
            mock_runner_instance.forward.return_value = {
                "req_ids": np.array([1], dtype=np.uint64),
                "req_indices": np.array([0], dtype=np.int32),
                "tokens": np.array([42], dtype=np.int32),
                "finished": np.array([True], dtype=bool)
            }
            
            mock_tokenizer_instance = MockTokenizer.return_value
            mock_tokenizer_instance.encode.return_value = [1, 2, 3]
            mock_tokenizer_instance.decode.return_value = "Mock response"
            
            # This shouldn't initialize CUDA because ModelRunner is mocked
            with patch('torch.cuda.is_available', return_value=True):
                llm = LLM(model="mock-model", max_num_seqs=1, max_num_batched_tokens=10)
                
                # Call generate
                outputs = llm.generate(["Test prompt"], SamplingParams(max_new_tokens=1))
                
                # Verify the stub was called
                self.assertTrue(mock_runner_instance.forward.called)
                
                # Verify step parameters
                args, kwargs = mock_runner_instance.forward.call_args
                batch = args[0]
                self.assertIn("req_ids", batch)
                self.assertIn("token_ids", batch)
                
                # Ensure output was decoded
                self.assertEqual(len(outputs), 1)
                self.assertEqual(outputs[0], "Mock response")

    @unittest.skipIf(torch is None or not getattr(torch.cuda, 'is_available', lambda: False)(), "Requires CUDA environment")
    def test_ci_cuda_flow(self):
        """Runs only on CI / CUDA environments."""
        llm = LLM(model="TinyLlama/TinyLlama-1.1B-Chat-v1.0", max_num_seqs=2)
        params = SamplingParams(max_new_tokens=5)
        outputs = llm.generate(["Hello world", "What is CUDA?"], params)
        
        self.assertEqual(len(outputs), 2)
        for out in outputs:
            self.assertGreater(len(out.output_tokens), 0)

if __name__ == '__main__':
    unittest.main()
