import json

import numpy as np
from PIL import Image

from precision_cath.coco_viewer import load_viewer_records
from precision_cath.dicom_to_png import extract_dicom_metadata
from precision_cath.predict import calculate_error, calculate_vertical_distance_metrics


class FakeDicom:
    PixelSpacing = [0.5, 0.75]
    SliceThickness = "1.25"
    PatientID = "patient-123"
    StudyDate = "20250101"
    Modality = "DX"
    pixel_array = np.zeros((4, 5), dtype=np.uint16)


def test_extract_dicom_metadata_excludes_identifying_fields():
    metadata = extract_dicom_metadata(FakeDicom())

    assert metadata == {
        "pixel_spacing": [0.5, 0.75],
        "slice_thickness": 1.25,
        "modality": "DX",
        "is_multiframe": False,
    }
    assert "patient_id" not in metadata
    assert "study_date" not in metadata


def test_metric_calculations_use_pixel_spacing():
    error = calculate_error((13.0, 24.0), (10.0, 20.0), {"row": 2.0, "col": 3.0})

    assert error["error_pixels"] == {"x": 3.0, "y": 4.0, "euclidean": 5.0}
    assert error["error_mm"] == {"x": 9.0, "y": 8.0, "euclidean": 12.04}

    vertical = calculate_vertical_distance_metrics(
        {
            "PORTA": {"center": (10.0, 50.0)},
            "CARINA": {"center": (10.0, 20.0)},
        },
        {
            "PORTA": {"center": (10.0, 45.0)},
            "CARINA": {"center": (10.0, 15.0)},
        },
        {"row": 2.0, "col": 3.0},
    )

    assert vertical == {
        "predicted": {"pixels": 30.0, "cm": 6.0},
        "ground_truth": {"pixels": 30.0, "cm": 6.0},
        "error": {"pixels": 0.0, "cm": 0.0},
    }


def test_load_viewer_records_with_synthetic_coco(tmp_path):
    png_dir = tmp_path / "png"
    dicom_dir = tmp_path / "dcm"
    png_dir.mkdir()
    dicom_dir.mkdir()
    Image.fromarray(np.zeros((80, 100), dtype=np.uint8)).save(png_dir / "1.png")

    annotation_path = tmp_path / "annotations_coco.json"
    annotation_path.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "id": 1,
                        "file_name": "1.png",
                        "width": 100,
                        "height": 80,
                        "original_width": 120,
                        "original_height": 100,
                        "crop": {"left": 10, "top": 5, "right": 10, "bottom": 15},
                        "pixel_spacing": {"row": 0.5, "col": 0.5},
                    }
                ],
                "annotations": [
                    {
                        "image_id": 1,
                        "keypoints": [20, 30, 2, 60, 70, 2],
                    }
                ],
            }
        )
    )

    records = load_viewer_records(annotation_path, png_dir, dicom_dir)

    assert len(records) == 1
    record = records[0]
    assert record.image_id == 1
    assert record.png_path == png_dir / "1.png"
    assert record.dicom_path is None
    assert record.png_porta_x == 20.0
    assert record.png_carina_y == 70.0
    assert record.dicom_porta_x == 30.0
    assert record.dicom_porta_y == 35.0
    assert record.dicom_carina_x == 70.0
    assert record.dicom_carina_y == 75.0
    assert record.pixel_spacing == {"row": 0.5, "col": 0.5}
