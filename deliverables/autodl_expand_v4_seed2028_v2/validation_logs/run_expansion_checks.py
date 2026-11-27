import json
from pathlib import Path
import time
import unittest
from unittest.mock import patch
import torch

modules = ('test_expanded_experiment', 'test_expansion_evidence', 'test_expansion_runner', 'test_hardware_compatibility')
started = time.perf_counter()
with patch.object(torch.nn.Module, '_call_impl', side_effect=AssertionError('Neural forward is forbidden in local checks')):
    suite = unittest.defaultTestLoader.loadTestsFromNames(modules)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
summary = {'modules': list(modules), 'tests': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors), 'skipped': len(result.skipped), 'passed': result.wasSuccessful(), 'seconds': round(time.perf_counter()-started,3), 'neural_forward_blocked': True, 'model_inference_executed': False, 'AutoDL_experiments_executed': False}
Path('/workspace/work/seed2028-v2-checks/expansion-tests.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary))
raise SystemExit(0 if result.wasSuccessful() else 1)
