"""Recovery routing tests: no install, network or GPU work is performed."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import prepare_environment as recovery


HEALTHY = {'passed':True,'probe_exit_status':0,'dependencies_ok':True,'package_versions_match':True,
           'python_version_compatible':True,'cuda_ok':True,'hardware_compatible':True}
BROKEN = {'passed':False,'probe_exit_status':1,'dependencies_ok':False,'package_versions_match':False,
          'python_version_compatible':True,'cuda_ok':None,'hardware_compatible':None}


class PreparationTests(unittest.TestCase):
    def standalone_fixture(self, directory):
        root = Path(directory) / 'root without old runs'; root.mkdir()
        package = Path(directory) / 'standalone package'; package.mkdir()
        run = root / 'new run'; run.mkdir()
        contract = package / 'runtime_contract.json'
        contract.write_bytes(Path(__file__).with_name('runtime_contract.json').read_bytes())
        return root, package, run, contract

    def test_standalone_healthy_environment_needs_no_old_run(self):
        with tempfile.TemporaryDirectory() as d:
            root, package, run, contract = self.standalone_fixture(d)
            with patch.object(recovery, 'run_probe', return_value=HEALTHY) as probe, \
                 patch.object(recovery, 'install_new_environment') as install, \
                 patch.object(recovery.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout='[]', stderr='')):
                selected = recovery.prepare(root, package, run, expected_config=contract)
            install.assert_not_called()
            self.assertEqual(probe.call_count, 2)
            self.assertTrue(all(call.args[3] is None for call in probe.call_args_list))
            self.assertTrue(all(call.kwargs['expected_config'] == contract for call in probe.call_args_list))
            state = recovery.read(run / 'environment/preparation.json')
            self.assertTrue(state['completed'])
            self.assertEqual(state['reference_mode'], 'packaged_runtime_contract')
            self.assertIsNone(state['previous_run'])
            self.assertEqual(selected, root / 'venvs/infty-official/bin/python')
            self.assertFalse((run / 'results').exists())
            self.assertEqual(list(root.iterdir()), [run])

    def test_invalid_standalone_contract_blocks_probes_and_install(self):
        for contents in ('{}', '{"schema":"unknown"}', 'not JSON'):
            with self.subTest(contents=contents), tempfile.TemporaryDirectory() as d:
                root, package, run, contract = self.standalone_fixture(d)
                contract.write_text(contents)
                with patch.object(recovery, 'run_probe') as probe, \
                     patch.object(recovery, 'install_new_environment') as install:
                    with self.assertRaises(ValueError):
                        recovery.prepare(root, package, run, expected_config=contract)
                probe.assert_not_called(); install.assert_not_called()
                self.assertFalse((run / 'environment/selected_python.txt').exists())
                self.assertEqual(recovery.read(run / 'environment/preparation.json')['failed_stage'], 'starting')

    def test_standalone_dependency_failure_routes_to_new_environment_with_contract(self):
        with tempfile.TemporaryDirectory() as d:
            root, package, run, contract = self.standalone_fixture(d)
            repaired = root / 'venvs/new repair/bin/python'; repaired.parent.mkdir(parents=True)
            with patch.object(recovery, 'run_probe', side_effect=[BROKEN, BROKEN, HEALTHY]) as probe, \
                 patch.object(recovery, 'install_new_environment', return_value=repaired) as install, \
                 patch.object(recovery.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout='[]', stderr='')):
                selected = recovery.prepare(root, package, run, expected_config=contract)
            self.assertEqual(selected, repaired)
            install.assert_called_once()
            self.assertIsNone(install.call_args.args[3])
            self.assertEqual(install.call_args.kwargs, {'expected_config': contract})
            self.assertEqual(probe.call_args.kwargs, {'expected_config': contract})
            self.assertEqual(recovery.read(run / 'environment/preparation.json')['selection'], 'new_isolated_venv')
            self.assertFalse((root / 'venvs/infty-official').exists())

    def test_standalone_hardware_and_python_mismatch_still_block_install(self):
        for field in ('cuda_ok', 'hardware_compatible', 'python_version_compatible'):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as d:
                root, package, run, contract = self.standalone_fixture(d)
                with patch.object(recovery, 'run_probe', return_value={**HEALTHY, field: False, 'probe_exit_status': 1}), \
                     patch.object(recovery, 'install_new_environment') as install:
                    with self.assertRaisesRegex(RuntimeError, 'mismatch'):
                        recovery.prepare(root, package, run, expected_config=contract)
                    install.assert_not_called()

    def test_standalone_installer_reads_contract_not_prior_results(self):
        with tempfile.TemporaryDirectory() as d:
            root, package, run, contract = self.standalone_fixture(d)
            folder = run / 'environment'; folder.mkdir()
            with patch.object(recovery.sys, 'version_info', (3, 10, 8)), \
                 patch.object(recovery.shutil, 'disk_usage', return_value=SimpleNamespace(free=30 * 2**30)), \
                 patch.object(recovery.subprocess, 'run') as command:
                selected = recovery.install_new_environment(root, package, folder, None, {}, expected_config=contract)
            calls = [call.args[0] for call in command.call_args_list]
            self.assertEqual(len(calls), 4)
            self.assertIn('torch==2.6.0+cu124', calls[1])
            self.assertIn(str(package / 'requirements-recovery.txt'), calls[2])
            self.assertTrue(selected.parent.parent.is_relative_to(root / 'venvs'))
            self.assertFalse((root / 'venvs/infty-official').exists())
            self.assertFalse((root / 'results').exists())

    def test_standalone_probe_uses_expected_config_and_package_cwd(self):
        with tempfile.TemporaryDirectory() as d:
            root, package, run, contract = self.standalone_fixture(d)
            folder = run / 'environment'; folder.mkdir()
            with patch.object(recovery.subprocess, 'run', return_value=SimpleNamespace(returncode=1)) as command:
                recovery.run_probe(Path('/fixture/python'), package, folder, None, 'probe', True, expected_config=contract)
            argv = command.call_args.args[0]
            self.assertIn('--expected-config', argv)
            self.assertIn(str(contract), argv)
            self.assertNotIn('--expected-main', argv)
            self.assertEqual(command.call_args.kwargs['cwd'], str(package))

    def test_missing_legacy_reference_names_actual_missing_files(self):
        with tempfile.TemporaryDirectory() as d:
            root, package, run, contract = self.standalone_fixture(d)
            missing = root / 'missing old run'
            with patch.object(recovery, 'run_probe') as probe, patch.object(recovery, 'install_new_environment') as install:
                with self.assertRaises(RuntimeError) as failure:
                    recovery.prepare(root, package, run, previous=missing)
            message = str(failure.exception)
            self.assertIn(str(missing / 'results/run_config.json'), message)
            self.assertIn(str(missing / 'results/summary.json'), message)
            self.assertNotIn('gddcYOhk', message)
            probe.assert_not_called(); install.assert_not_called()

    def test_actual_two_MiB_capacity_difference_uses_original_environment_without_install(self):
        from environment_probe import compare_compatibility
        fixture = json.loads(Path(__file__).with_name('capacity_failure_fixture.json').read_text())
        replay = copy.deepcopy(fixture['report'])
        replay.update(compare_compatibility(replay, fixture['expected'], True))
        replay.update(passed=all(replay[k] is True for k in ['dependencies_ok', 'package_versions_match',
                      'python_version_compatible', 'cuda_ok', 'hardware_compatible']), probe_exit_status=0)
        with tempfile.TemporaryDirectory() as d:
            root, package, run, previous = self.fixture(d)
            with patch.object(recovery, 'run_probe', return_value=replay), \
                 patch.object(recovery, 'install_new_environment') as install, \
                 patch.object(recovery.subprocess, 'run', return_value=SimpleNamespace(returncode=0,stdout='[]',stderr='')):
                selected = recovery.prepare(root, package, run, previous)
                install.assert_not_called()
            self.assertEqual(selected, root / 'venvs/infty-official/bin/python')
            self.assertEqual(recovery.read(run/'environment/preparation.json')['selection'], 'existing_healthy')
            self.assertFalse((run/'results').exists())

    def test_zero_exit_without_passed_json_is_not_a_healthy_probe(self):
        self.assertFalse(recovery.usable({'probe_exit_status':0}))
        self.assertFalse(recovery.usable({'probe_exit_status':0,'passed':False}))
        self.assertTrue(recovery.usable(HEALTHY))

    def fixture(self, directory):
        root=Path(directory)/'root with spaces'; root.mkdir()
        package=Path(directory)/'package'; package.mkdir()
        run=root/'new run'; run.mkdir()
        previous=root/'completed main'; (previous/'results').mkdir(parents=True)
        (previous/'results/run_config.json').write_text(json.dumps({'mode':'main',
            'python':f'{sys.version_info.major}.{sys.version_info.minor}.0',
            'hardware':{'torch':'2.6.0+cu124'},'transformers':'4.51.3'}))
        (previous/'results/summary.json').write_text(json.dumps({'completed':True,'numerical_audit_passed':True}))
        return root,package,run,previous

    def test_healthy_isolated_python_avoids_install_despite_normal_shadowing(self):
        with tempfile.TemporaryDirectory() as d:
            root,package,run,previous=self.fixture(d)
            with patch.object(recovery,'run_probe',side_effect=[BROKEN,HEALTHY]), \
                 patch.object(recovery,'install_new_environment') as install,patch.object(recovery.subprocess,'run'):
                selected=recovery.prepare(root,package,run,previous)
                install.assert_not_called()
            state=recovery.read(run/'environment/preparation.json')
            self.assertTrue(state['completed']);self.assertEqual(state['selection'],'isolated_import_recovery')
            self.assertEqual(selected,root/'venvs/infty-official/bin/python')
            self.assertFalse((run/'results').exists())

    def test_broken_packages_build_new_environment_and_record_ready_marker(self):
        with tempfile.TemporaryDirectory() as d:
            root,package,run,previous=self.fixture(d)
            fixed=root/'venvs/new repair/bin/python';fixed.parent.mkdir(parents=True)
            with patch.object(recovery,'run_probe',side_effect=[BROKEN,BROKEN,HEALTHY]), \
                 patch.object(recovery,'install_new_environment',return_value=fixed) as install, \
                 patch.object(recovery.subprocess,'run'):
                self.assertEqual(recovery.prepare(root,package,run,previous),fixed)
                install.assert_called_once()
            marker=recovery.read(root/'venvs/infty-paired-v3_1-ready.json')
            self.assertEqual(marker['python'],str(fixed))
            self.assertFalse((root/'venvs/infty-official').exists())

    def test_hardware_or_python_mismatch_blocks_install(self):
        for field in ['cuda_ok','hardware_compatible','python_version_compatible']:
            bad={**HEALTHY,field:False,'probe_exit_status':1}
            with self.subTest(field=field),tempfile.TemporaryDirectory() as d:
                root,package,run,previous=self.fixture(d)
                with patch.object(recovery,'run_probe',return_value=bad),patch.object(recovery,'install_new_environment') as install:
                    with self.assertRaisesRegex(RuntimeError,'mismatch'):
                        recovery.prepare(root,package,run,previous)
                    install.assert_not_called()
                self.assertEqual(recovery.read(run/'environment/preparation.json')['stage'],'failed')
                self.assertFalse((run/'environment/selected_python.txt').exists())
        physical={**BROKEN,'mismatches':[{'kind':'hardware','name':'name','actual':'different GPU'}]}
        self.assertTrue(recovery.cannot_fix_with_dependencies(physical))
        self.assertTrue(recovery.cannot_fix_with_dependencies({**HEALTHY,'cuda_ok':None,'hardware_compatible':None}))

    def test_optional_inventory_failure_does_not_block_healthy_environment(self):
        with tempfile.TemporaryDirectory() as d:
            root,package,run,previous=self.fixture(d)
            with patch.object(recovery,'run_probe',return_value=HEALTHY), \
                 patch.object(recovery.subprocess,'run',return_value=SimpleNamespace(returncode=1,stdout='',stderr='pip unavailable')):
                recovery.prepare(root,package,run,previous)
            self.assertTrue(recovery.read(run/'environment/preparation.json')['completed'])
            self.assertFalse(recovery.read(run/'environment/inventory_status.json')['completed'])

    def test_existing_repair_marker_reused_instead_of_install(self):
        with tempfile.TemporaryDirectory() as d:
            root,package,run,previous=self.fixture(d)
            cached=root/'venvs/infty-paired-v3_1_cached/bin/python';cached.parent.mkdir(parents=True)
            recovery.dump(root/'venvs/infty-paired-v3_1-ready.json',{'python':str(cached)})
            with patch.object(recovery,'run_probe',side_effect=[BROKEN,BROKEN,HEALTHY,HEALTHY]), \
                 patch.object(recovery,'install_new_environment') as install,patch.object(recovery.subprocess,'run'):
                self.assertEqual(recovery.prepare(root,package,run,previous),cached)
                install.assert_not_called()

    def test_invalid_or_incomplete_source_blocks_any_install(self):
        with tempfile.TemporaryDirectory() as d:
            root,package,run,previous=self.fixture(d)
            (previous/'results/summary.json').write_text('{"completed":false,"numerical_audit_passed":true}')
            with patch.object(recovery,'run_probe') as probe,patch.object(recovery,'install_new_environment') as install:
                with self.assertRaisesRegex(RuntimeError,'completed main'):
                    recovery.prepare(root,package,run,previous)
                probe.assert_not_called();install.assert_not_called()

    def test_installer_commands_are_pinned_new_venv_outside_archive(self):
        with tempfile.TemporaryDirectory() as d:
            root,package,run,previous=self.fixture(d);folder=run/'environment';folder.mkdir()
            free=type('Disk',(),{'free':30*2**30})()
            with patch.object(recovery.shutil,'disk_usage',return_value=free),patch.object(recovery.subprocess,'run') as command:
                selected=recovery.install_new_environment(root,package,folder,previous,{})
            self.assertTrue(selected.parent.parent.is_relative_to(root/'venvs'))
            self.assertFalse(selected.is_relative_to(run))
            calls=[c.args[0]for c in command.call_args_list]
            self.assertEqual(len(calls),4)
            self.assertIn('torch==2.6.0+cu124',calls[1])
            self.assertIn('https://download.pytorch.org/whl/cu124',calls[1])
            self.assertIn(str(package/'requirements-recovery.txt'),calls[2])
            self.assertNotIn('--system-site-packages',calls[0])
            self.assertNotIn(str(root/'venvs/infty-official/bin/python'),sum(calls,[]))

    def test_installer_failure_has_no_selected_python_or_ready_marker(self):
        with tempfile.TemporaryDirectory() as d:
            root,package,run,previous=self.fixture(d)
            with patch.object(recovery,'run_probe',return_value=BROKEN), \
                 patch.object(recovery,'install_new_environment',side_effect=RuntimeError('download failed')):
                with self.assertRaisesRegex(RuntimeError,'download failed'):
                    recovery.prepare(root,package,run,previous)
            state=recovery.read(run/'environment/preparation.json')
            self.assertFalse(state['completed']);self.assertIn('download failed',state['error'])
            self.assertFalse((run/'environment/selected_python.txt').exists())
            self.assertFalse((root/'venvs/infty-paired-v3_1-ready.json').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
