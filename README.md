# NEXERA 2D (3D is under active development, will update soon)

NEXERA 2D is a research prototype for 2D brain MRI classification and tumor
segmentation. Its Python package includes preprocessing and dataset utilities,
classification and segmentation model builders, inference helpers, Grad-CAM
explainability, and evaluation and safety-analysis modules.

This repository is a research codebase, not a clinically validated diagnostic
product. It is not intended for autonomous diagnosis or treatment decisions.

## Objectives

- Classify MRI slices as glioma, meningioma, pituitary tumor, or no tumor.
- Produce 2D tumor segmentation masks where segmentation labels are available.
- Provide a multitask TrustSeg model interface with classification and
  segmentation outputs.
- Support dataset checks, model inference, Grad-CAM visualization, and
  evaluation analyses.

## Implementation

The code uses 256-pixel MRI inputs and a four-class mapping defined in
`nexera_2d/config/settings.py`. Model builders are provided for EfficientNet-B0
and ConvNeXt-Tiny classification, U-Net and U-Net++ with ResNet-34 encoders,
and the custom `TrustSegXAI` multitask architecture. Inference helpers are in
`nexera_2d/inference/predict.py`.

Preprocessing utilities handle transforms, dataset loading, splits, audits,
and verification. `nexera_2d/explainability/gradcam.py` provides Grad-CAM
support. The analysis package contains calibration, classification and
segmentation metrics, statistical summaries, causal analyses, and no-tumor
safety summaries.

There are no standalone training entry-point scripts. A recovered Jupyter
research workflow notebook in `notebooks/` contains the staged experiment and
analysis workflow, including training and evaluation phases. Its saved outputs
were cleared; review its local dataset, checkpoint, and environment setup
before running cells.

The local project has no editable backend or frontend source. The repository
includes the surviving compiled frontend distribution under `frontend/dist/`
because no frontend source or source maps are available. The backend directory
contains only Python bytecode and test caches, so a backend implementation
cannot be restored from the available files. The compiled frontend expects a
local API at `http://127.0.0.1:8000`.

## Repository layout

```text
nexera_2d/
  analysis/          Metrics, calibration, statistics, safety and causal analysis
  config/            Runtime settings and data-root resolution
  explainability/    Grad-CAM utilities
  inference/         Model loading, preprocessing and prediction helpers
  models/            Classification, segmentation and TrustSeg architectures
  preprocessing/     Dataset loading, transforms, splitting, audit and checks
notebooks/
  NEXERA_2D_research_workflow.ipynb
                     Recovered source-only experiment workflow (phases 0–16)
frontend/dist/       Surviving compiled frontend assets; editable source absent
models/trustseg/
  config.json        Class names and recorded experiment metadata
requirements.txt     Python dependencies
```

## Requirements and installation

Python 3.10 or newer is recommended. A working PyTorch and torchvision pair is
required; install a build suited to your operating system and CUDA setup using
the [official PyTorch instructions](https://pytorch.org/get-started/locally/),
then install the remaining project dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Some model builders request pretrained ImageNet encoders through `timm` or
`segmentation-models-pytorch`. Their first use may download upstream pretrained
weights. This repository does not bundle those weights.

## Dataset configuration

Datasets are not included. Dataset loading helpers support `NEXERA_DATA_ROOT`;
if unset, they use a project-local `data/` directory when present. The current
dataset verification script checks a project-local `data/` directory directly
and does not use that environment variable. Inspect
`nexera_2d/preprocessing/verify_dataset.py` and the loader functions for the
expected file layout and naming rules before running experiments.

PowerShell example:

```powershell
# The verifier currently expects D:\Nexera\BrainTumor_2D\data.
python -m nexera_2d.preprocessing.verify_dataset
```

The dataset verifier reports expected class folders and segmentation image and
mask pairs. Dataset availability is required for data-backed checks; unit tests
that need a local dataset may skip those checks when the data is absent.

## Inference and model weights

The inference API exposes five model names: `trustseg_xai`, `efficientnet_b0`,
`convnext_tiny`, `unet_resnet34`, and `unetplusplus_resnet34`. A checkpoint can
be supplied explicitly to `build_model` in
`nexera_2d/inference/predict.py`. Missing checkpoints are not replaced with
fabricated weights. Checkpoints are excluded from Git, so obtain a compatible
checkpoint from your authorized training or model-artifact storage and pass
its local path to the API. The tracked `models/trustseg/config.json` records
class names and experiment metadata; it is not a model checkpoint.

Example from Python after installing dependencies and placing a compatible
checkpoint locally:

```python
from nexera_2d.inference.predict import build_model, preprocess_image

model = build_model("trustseg_xai", checkpoint_path="/path/to/trustseg.pth")
image_batch = preprocess_image("/path/to/brain_mri.jpg")
```

Refer to `BrainMRIInferenceEngine` and the prediction helpers in
`nexera_2d/inference/predict.py` for prediction methods and output formats.

## Tests

Run the available pytest suite from the repository root:

```bash
python -m pytest nexera_2d
```

Model-forward tests may require substantial memory and pretrained encoder
downloads. Dataset-backed checks require a configured dataset. Tests are
research checks and do not establish clinical performance.

## Current limitations

- This is research software and has not been validated for clinical use.
- No standalone training scripts, bundled datasets, or model checkpoints are
  included. The experiment notebook contains training workflow cells.
- The frontend source and backend source are missing locally. Only the compiled
  frontend distribution remains; backend bytecode is not published.
- Model architecture availability does not imply trained task-specific weights
  are available. Supply a compatible checkpoint for trained inference.
- Results depend on dataset provenance, preprocessing, checkpoint compatibility,
  and hardware/software versions.
