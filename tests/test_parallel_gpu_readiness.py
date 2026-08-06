import unittest

from lessons.lesson_27_parallel_gpu_readiness.gpu_preflight import (
    GPUInfo,
    HardwareReport,
    assess_for_full_isaac_lab,
)
from lessons.lesson_27_parallel_gpu_readiness.parallel_sampling import (
    benchmark_sampling,
    run_benchmarks,
)


class ParallelSamplingTest(unittest.TestCase):
    def test_vector_sampling_shapes_and_transition_count(self) -> None:
        result = benchmark_sampling(environment_count=2, target_transitions=8)
        self.assertEqual(result.observation_shape, (2, 3))
        self.assertEqual(result.action_shape, (2, 1))
        self.assertEqual(result.vector_steps, 4)
        self.assertEqual(result.transition_count, 8)
        self.assertGreater(result.transitions_per_second, 0)

    def test_target_is_rounded_to_complete_vector_steps(self) -> None:
        result = benchmark_sampling(environment_count=4, target_transitions=9)
        self.assertEqual(result.vector_steps, 3)
        self.assertEqual(result.transition_count, 12)

    def test_environment_counts_must_be_unique(self) -> None:
        with self.assertRaises(ValueError):
            run_benchmarks([1, 1], target_transitions=4)

    def test_hardware_assessment_accepts_recommended_minimums(self) -> None:
        report = HardwareReport(
            operating_system="Ubuntu 22.04",
            architecture="x86_64",
            cpu_count=16,
            ram_gb=31.1,
            free_disk_gb=100.0,
            torch_version="test",
            torch_cuda_available=True,
            torch_cuda_version="test",
            gpus=(GPUInfo("test GPU", "test driver", 16 * 1024),),
        )
        findings = assess_for_full_isaac_lab(report)
        self.assertFalse(any(finding.startswith("BLOCKED") for finding in findings))

    def test_hardware_assessment_rejects_small_gpu_and_ram(self) -> None:
        report = HardwareReport(
            operating_system="Linux",
            architecture="x86_64",
            cpu_count=4,
            ram_gb=16.0,
            free_disk_gb=20.0,
            torch_version="test",
            torch_cuda_available=False,
            torch_cuda_version=None,
            gpus=(GPUInfo("small GPU", "test driver", 8 * 1024),),
        )
        findings = assess_for_full_isaac_lab(report)
        self.assertEqual(sum(finding.startswith("BLOCKED") for finding in findings), 2)


if __name__ == "__main__":
    unittest.main()
