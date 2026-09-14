# PPE model

This demo uses the repository-level Ultralytics Hailo-8 export:

```text
../../../../models/ppe_hailo_model/ppe.hef
```

Its class order is read from `models/ppe_hailo_model/metadata.yaml` and represented
in `app/detector.py`. The exported HEF includes per-class NMS.

Dataset reference: [Construction Site Safety Image Dataset Roboflow on Kaggle](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow).
