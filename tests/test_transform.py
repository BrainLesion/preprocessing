import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path
from brainles_preprocessing.transform import Transform
from brainles_preprocessing.registration import (
    ANTsRegistrator,
    ElastixRegistrator,
    GreedyRegistrator,
    NiftyRegRegistrator,
)
from brainles_preprocessing.registration.registrator import Registrator


class TestTransform(unittest.TestCase):

    def setUp(self):
        self.transform_dir = Path("/tmp/fake_transform_dir")
        self.target_modality_name = "flair"
        self.target_modality_img = Path("/tmp/fake_target.nii.gz")
        self.moving_image = Path("/tmp/fake_moving.nii.gz")
        self.output_img_path = Path("/tmp/fake_output.nii.gz")
        self.log_file_path = Path("/tmp/fake_log.log")

    def test_default_registrator_is_ants(self):
        back = Transform(transformations_dir=self.transform_dir)
        self.assertIsInstance(back.registrator, ANTsRegistrator)

    @patch("brainles_preprocessing.transform.Path.exists", return_value=False)
    def test_missing_transformation_dir_raises_assertion(self, mock_exists):
        back = Transform(transformations_dir=self.transform_dir)
        with self.assertRaises(AssertionError):
            back.apply(
                target_modality_name=self.target_modality_name,
                target_modality_img=self.target_modality_img,
                moving_image=self.moving_image,
                output_img_path=self.output_img_path,
                log_file_path=self.log_file_path,
                inverse=True,
            )

    @patch("brainles_preprocessing.transform.Path.iterdir")
    @patch("brainles_preprocessing.transform.Path.exists", return_value=True)
    def test_inverse_transform_called_with_correct_args(
        self, mock_exists, mock_iterdir
    ):
        mock_registrator = MagicMock(spec=Registrator)
        back = Transform(
            transformations_dir=self.transform_dir,
            registrator=mock_registrator,
        )

        # Mock Transformation files
        fake_transforms = [
            Path("/tmp/fake_transform1.txt"),
            Path("/tmp/fake_transform2.txt"),
        ]
        mock_iterdir.return_value = fake_transforms

        back.apply(
            target_modality_name=self.target_modality_name,
            target_modality_img=self.target_modality_img,
            moving_image=self.moving_image,
            output_img_path=self.output_img_path,
            log_file_path=self.log_file_path,
            interpolator="linear",
            inverse=True,  # Test inverse transformation
        )

        # Check if inverse_transform was called with correct parameters
        expected_kwargs = {
            "fixed_image_path": self.target_modality_img,
            "moving_image_path": self.moving_image,
            "transformed_image_path": self.output_img_path,
            "matrix_path": list(reversed(fake_transforms)),  # Inverse order
            "log_file_path": str(self.log_file_path),
            "interpolator": "linear",
        }
        mock_registrator.inverse_transform.assert_called_once_with(**expected_kwargs)
        mock_registrator.transform.assert_not_called()

    @patch("brainles_preprocessing.transform.Path.iterdir")
    @patch("brainles_preprocessing.transform.Path.exists", return_value=True)
    def test_transform_called_with_correct_args(self, mock_exists, mock_iterdir):
        mock_registrator = MagicMock(spec=Registrator)
        forward = Transform(
            transformations_dir=self.transform_dir,
            registrator=mock_registrator,
        )

        # Mock Transformation files
        fake_transforms = [
            Path("/tmp/fake_transform2.txt"),
            Path("/tmp/fake_transform1.txt"),
        ]
        mock_iterdir.return_value = fake_transforms

        forward.apply(
            target_modality_name=self.target_modality_name,
            target_modality_img=self.target_modality_img,
            moving_image=self.moving_image,
            output_img_path=self.output_img_path,
            log_file_path=self.log_file_path,
            interpolator="linear",
            inverse=False,  # Test inverse transformation
        )

        # Check if transform was called with correct parameters
        expected_kwargs = {
            "fixed_image_path": self.target_modality_img,
            "moving_image_path": self.moving_image,
            "transformed_image_path": self.output_img_path,
            "matrix_path": list(reversed(fake_transforms)),  # Inverse order
            "log_file_path": str(self.log_file_path),
            "interpolator": "linear",
        }
        mock_registrator.transform.assert_called_once_with(**expected_kwargs)
        mock_registrator.inverse_transform.assert_not_called()

    def _apply_without_interpolator(self, registrator, inverse):
        """Call Transform.apply without an interpolator and return the kwargs forwarded to the registrator."""
        method = "inverse_transform" if inverse else "transform"
        with (
            patch("brainles_preprocessing.transform.Path.exists", return_value=True),
            patch(
                "brainles_preprocessing.transform.Path.iterdir",
                return_value=[Path("/tmp/fake_transform.txt")],
            ),
            patch.object(registrator, method) as mock_method,
        ):
            Transform(
                transformations_dir=self.transform_dir, registrator=registrator
            ).apply(
                target_modality_name=self.target_modality_name,
                target_modality_img=self.target_modality_img,
                moving_image=self.moving_image,
                output_img_path=self.output_img_path,
                log_file_path=self.log_file_path,
                inverse=inverse,
            )
        mock_method.assert_called_once()
        return mock_method.call_args.kwargs

    def test_interpolator_defaults_to_nearest_neighbor(self):
        # labels/segmentations must not be blended by the linear backend defaults
        for registrator_class in (
            ANTsRegistrator,
            NiftyRegRegistrator,
            GreedyRegistrator,
        ):
            for inverse in (False, True):
                with self.subTest(
                    registrator=registrator_class.__name__, inverse=inverse
                ):
                    kwargs = self._apply_without_interpolator(
                        registrator_class(), inverse=inverse
                    )
                    self.assertEqual(kwargs["interpolator"], "nearestNeighbor")

    def test_no_default_interpolator_for_elastix(self):
        # ElastixRegistrator raises for any explicitly passed interpolator
        for inverse in (False, True):
            with self.subTest(inverse=inverse):
                kwargs = self._apply_without_interpolator(
                    ElastixRegistrator(), inverse=inverse
                )
                self.assertNotIn("interpolator", kwargs)


if __name__ == "__main__":
    unittest.main()
