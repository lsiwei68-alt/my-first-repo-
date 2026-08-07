import unittest

from lessons.lesson_29_project_pipeline.analyze_training import parse_log


class ProjectPipelineAnalyzerTest(unittest.TestCase):
    def test_parser_keeps_core_and_task_metrics(self):
        log = """
        Learning iteration 7/100
        Computation: 81234 steps/s (collection: 1.0s, learning 0.2s)
        Mean reward: 3.25
        Mean episode length: 900.0
        Curriculum/terrain_levels: 2.5
        Total timesteps: 786432
        Learning iteration 8/100
        Computation: 82000 steps/s (collection: 1.0s, learning 0.2s)
        Mean reward: 4.0
        Mean episode length: 950.0
        """

        rows = parse_log(log)

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["iteration"], 7)
        self.assertEqual(rows[0]["Computation"], 81234)
        self.assertEqual(rows[0]["Curriculum/terrain_levels"], 2.5)
        self.assertEqual(rows[1]["Mean reward"], 4.0)

    def test_parser_rejects_non_training_log(self):
        with self.assertRaises(ValueError):
            parse_log("Isaac Sim started")


if __name__ == "__main__":
    unittest.main()
