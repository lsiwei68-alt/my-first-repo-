import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from lessons.lesson_18_neural_imitation.neural_imitation import (
    PolicyNetwork,
    build_neural_dataset,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
    split_neural_dataset,
    train_neural_policy,
)


class NeuralImitationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        dataset = build_neural_dataset(position_samples=21, velocity_samples=15)
        train, validation = split_neural_dataset(dataset, seed=3)
        cls.training = train_neural_policy(
            train,
            validation,
            epochs=100,
            batch_size=128,
            seed=3,
        )

    def test_network_input_output_shapes_and_bounds(self) -> None:
        model = PolicyNetwork()
        output = model(torch.zeros((4, 5)))
        self.assertEqual(tuple(output.shape), (4, 1))
        self.assertTrue(torch.all(output >= -1.0))
        self.assertTrue(torch.all(output <= 1.0))

    def test_network_parameter_count(self) -> None:
        self.assertEqual(count_parameters(PolicyNetwork()), 1281)

    def test_dataset_shapes(self) -> None:
        dataset = build_neural_dataset(position_samples=5, velocity_samples=4)
        self.assertEqual(dataset.observations.shape, (60, 5))
        self.assertEqual(dataset.actions.shape, (60, 1))

    def test_training_reduces_train_and_validation_loss(self) -> None:
        self.assertLess(
            self.training.train_losses[-1],
            self.training.train_losses[0] * 0.2,
        )
        self.assertLess(self.training.validation_losses[-1], 0.01)

    def test_checkpoint_reload_preserves_prediction(self) -> None:
        sample = torch.tensor([[0.0, 1.0, 0.0, 0.8660254, 0.5]])
        self.training.model.eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.pt"
            save_checkpoint(self.training.model, path)
            restored = load_checkpoint(path)
            with torch.inference_mode():
                expected = self.training.model(sample)
                actual = restored(sample)
        torch.testing.assert_close(actual, expected)

    def test_fixed_seed_reproduces_training(self) -> None:
        dataset = build_neural_dataset(position_samples=9, velocity_samples=7)
        train, validation = split_neural_dataset(dataset, seed=5)
        first = train_neural_policy(train, validation, epochs=5, seed=5)
        second = train_neural_policy(train, validation, epochs=5, seed=5)
        np.testing.assert_array_equal(first.train_losses, second.train_losses)
        for first_parameter, second_parameter in zip(
            first.model.parameters(),
            second.model.parameters(),
        ):
            torch.testing.assert_close(first_parameter, second_parameter)


if __name__ == "__main__":
    unittest.main()
