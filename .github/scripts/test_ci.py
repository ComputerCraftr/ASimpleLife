"""Small fail-closed controls for the shared CI plan."""
import subprocess
import unittest
from unittest.mock import patch

import ci


class PlanTests(unittest.TestCase):
    def test_cross_plan_keeps_locked_all_feature_check_and_release_suite(self):
        check, tests = ci.commands('cross')
        self.assertEqual(check, ['cargo', 'check', '--locked', '--workspace', '--all-targets', '--all-features'])
        self.assertEqual(tests, ['cargo', 'test', '--locked', '--workspace', '--all-features', '--release', '--', '--nocapture'])
        with patch.object(ci, 'run') as run, patch.object(ci.verify_ci_binaries, 'main') as verify:
            ci.main(['cross'])
        self.assertEqual(run.call_count, 2)
        verify.assert_called_once_with()

    def test_cross_stops_before_artifact_verification_on_failure(self):
        with patch.object(ci, 'run', side_effect=subprocess.CalledProcessError(1, 'cargo')), \
                patch.object(ci.verify_ci_binaries, 'main') as verify:
            with self.assertRaises(subprocess.CalledProcessError):
                ci.main(['cross'])
        verify.assert_not_called()

    def test_kernel_profiles_share_the_same_portable_core(self):
        self.assertEqual(ci.commands('native')[:len(ci.KERNELS)], ci.KERNELS)
        self.assertEqual(ci.commands('scalar')[:len(ci.KERNELS)], ci.KERNELS)
        self.assertIn(ci.cargo_test('hashlife::node::packed_leaf::tests::', '--nocapture'), ci.KERNELS)
        self.assertEqual(len(ci.commands('native')), 12)
        self.assertEqual(len(ci.commands('miri')), 14)
        with self.assertRaises(ValueError):
            ci.commands('not-a-profile')

    def test_musl_fails_closed_when_static_cfg_is_absent(self):
        with patch.object(ci, 'run', return_value=subprocess.CompletedProcess([], 0, stdout='')) as run:
            with self.assertRaisesRegex(RuntimeError, 'static CRT'):
                ci.musl()
        self.assertEqual(run.call_count, 1)


if __name__ == '__main__':
    unittest.main()
