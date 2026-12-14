"""Small fail-closed controls for the shared CI plan."""
import subprocess
import sys
import unittest
from unittest.mock import patch

import ci


class PlanTests(unittest.TestCase):
    def test_quality_uses_grouped_benchmark_checks(self) -> None:
        plan = ci.commands("quality")
        self.assertIn([sys.executable, "-B", "-m", "benchmarks.drivers.check_evidence"], plan)
        self.assertEqual(plan.count([sys.executable, "-B", ".github/scripts/python_checks.py"]), 1)
        self.assertFalse(any("unittest" in argv for argv in plan))

    def test_cross_plan_keeps_locked_all_feature_check_and_release_suite(self) -> None:
        check, tests = ci.commands('cross')
        self.assertEqual(check, ['cargo', 'check', '--locked', '--workspace', '--all-targets', '--all-features'])
        self.assertEqual(tests, ['cargo', 'test', '--locked', '--workspace', '--all-features', '--release', '--', '--nocapture'])
        with patch.object(ci, 'run') as run, patch.object(ci.verify_ci_binaries, 'main') as verify:
            ci.main(['cross'])
        self.assertEqual(run.call_count, 2)
        verify.assert_called_once_with()

    def test_cross_stops_before_artifact_verification_on_failure(self) -> None:
        with patch.object(ci, 'run', side_effect=subprocess.CalledProcessError(1, 'cargo')), \
                patch.object(ci.verify_ci_binaries, 'main') as verify:
            with self.assertRaises(subprocess.CalledProcessError):
                ci.main(['cross'])
        verify.assert_not_called()

    def test_kernel_profiles_share_the_same_portable_core(self) -> None:
        self.assertEqual(ci.commands('native')[:len(ci.KERNELS)], ci.KERNELS)
        self.assertEqual(ci.commands('scalar')[:len(ci.KERNELS)], ci.KERNELS)
        self.assertIn(ci.cargo_test('hashlife::node::packed_leaf::tests::', '--nocapture'), ci.KERNELS)
        self.assertEqual(len(ci.commands('native')), 11)
        self.assertEqual(len(ci.commands('miri')), 14)
        with self.assertRaises(ValueError):
            ci.commands('not-a-profile')

    def test_focused_library_tests_require_actual_passes_and_zero_exit(self) -> None:
        def fixture(summary: str, status: int = 0) -> subprocess.CompletedProcess[str]:
            script = f"print({summary!r}); raise SystemExit({status})"
            return ci.run([sys.executable, '-c', script, 'test', '--lib'])

        success = 'test result: ok. 1 passed; 0 failed; 0 ignored'
        with patch('builtins.print'):
            fixture(success)
            for output in ('', 'running 1 test', 'test result: ok. 0 passed; 0 failed; 1 ignored'):
                with self.assertRaisesRegex(RuntimeError, 'No passing'):
                    fixture(output)
            with self.assertRaises(subprocess.CalledProcessError):
                fixture(success, 1)

    def test_musl_fails_closed_when_static_cfg_is_absent(self) -> None:
        with patch.object(ci, 'run', return_value=subprocess.CompletedProcess([], 0, stdout='')) as run:
            with self.assertRaisesRegex(RuntimeError, 'static CRT'):
                ci.musl()
        self.assertEqual(run.call_count, 1)


if __name__ == '__main__':
    unittest.main()
