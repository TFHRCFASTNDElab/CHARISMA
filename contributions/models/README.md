# Model Documentation & Specifications

This directory contains trained machine learning and deep learning models (or weight specifications) associated with this NDE data analysis contribution.

---

## Model Inventory

| Model File Name | Architecture / Algorithm | Framework & Version | Format | File Size | Target Metric |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `sample_model.onnx` | [e.g., ResNet-50 / XGBoost / Custom UNet] | [e.g., PyTorch 2.1 / ONNX Runtime] | `.onnx` / `.pt` | [e.g., 14 MB] | [e.g., $R^2 = 0.94$, IoU = 0.85] |

---

## External Weights Download (For Models > 50 MB)

GitHub enforces strict file size limits. If your trained weights exceed 50 MB, do not commit them directly to Git. Provide an external download link below:

* **External Storage DOI / Link:** [e.g., https://doi.org/10.5281/zenodo.XXXXX or Hugging Face Hub link]
* **Target Local Directory:** Download the `.pt` / `.h5` file and place it in `models/` prior to running full notebook evaluations.

---

## Model Specifications & Tensor Shapes

### 1. `sample_model.onnx`
* **Objective:** [e.g., Predict pavement fatigue life ratio from structural inputs and TSDD measurements]
* **Training Dataset:** [e.g., 5,000 synthetic profiles generated via physics-guided simulation + field validation data]
* **Input Specifications:**
  * **Tensor Shape:** `(Batch_Size, Num_Features)` — e.g., `(1, 12)` or `(Batch_Size, Channels, Height, Width)`
  * **Input Features:** [List input parameters, e.g., Layer thickness, Elastic Modulus, Surface Deflection, Vehicle Speed, Temperature]
  * **Preprocessing:** [e.g., Inputs must be scaled using `StandardScaler` saved in `main.ipynb`]
* **Output Specifications:**
  * **Tensor Shape:** `(Batch_Size, Num_Classes)` or `(Batch_Size, 1)`
  * **Output Target:** [e.g., Continuous Fatigue Life Ratio value $N_f / N_{f,\text{base}}$ or binary defect mask]

---

## Quickstart: Loading and Running Inference

Example Python code using ONNX Runtime for lightweight, framework-agnostic inference:

```python
import os
import numpy as np
import onnxruntime as ort

# 1. Define model path
MODEL_PATH = os.path.join("models", "sample_model.onnx")

# 2. Initialize inference session
session = ort.InferenceSession(MODEL_PATH)

# 3. Prepare sample input features (match your input shape & data type)
input_name = session.get_inputs()[0].name
sample_input = np.random.randn(1, 12).astype(np.float32)

# 4. Run model inference
outputs = session.run(None, {input_name: sample_input})
print("Inference Output:", outputs[0])