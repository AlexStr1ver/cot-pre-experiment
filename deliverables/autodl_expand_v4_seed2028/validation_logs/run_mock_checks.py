import time
import unittest
from unittest.mock import patch
import torch

modules = ('test_expanded_experiment', 'test_expansion_evidence', 'test_expansion_runner')
started = time.perf_counter()
with patch.object(torch.nn.Module, '_call_impl', side_effect=AssertionError('Neural model forward is forbidden in local checks')):
    suite = unittest.defaultTestLoader.loadTestsFromNames(modules)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
print('LOCAL_VALIDATION: mocked tests only; neural forward blocked; HF offline; seconds=%.3f' % (time.perf_counter()-started))
raise SystemExit(0 if result.wasSuccessful() else 1)
