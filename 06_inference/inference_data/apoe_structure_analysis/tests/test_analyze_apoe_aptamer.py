import numpy as np
import pytest

from inference_data.apoe_structure_analysis.analyze_apoe_aptamer import kabsch_align


def test_kabsch_recovers_rigid_rotation_and_translation():
    mobile = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    reference = mobile @ rotation + np.array([7.0, -4.0, 3.0])
    aligned, rmsd = kabsch_align(mobile, reference)
    np.testing.assert_allclose(aligned, reference, atol=1e-10)
    assert rmsd == pytest.approx(0.0, abs=1e-10)


def test_kabsch_rejects_invalid_coordinate_shapes():
    with pytest.raises(ValueError, match="equal Nx3 arrays"):
        kabsch_align(np.zeros((2, 3)), np.zeros((2, 3)))
