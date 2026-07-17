# Lung Cancer AI Prognosis System

A multimodal deep learning system for lung cancer risk assessment, combining:

- **CT imaging** — ResNet50-based binary (cancer/normal) and 4-class subtype
  classification with Grad-CAM visualization (`models/ct_model.py`)
- **Clinical data** — a fully connected network over patient symptom/history
  features (`models/clinical_model.py`)
- **Genomic data** — a Variational Autoencoder over gene expression data
  (`models/genomic_vae.py`)
- **Fusion** — a small network combining outputs from all three modalities
  into a final risk level, survival estimate, and clinical suggestions
  (`models/fusion_model.py`)

Built with Flask, PyTorch, and ReportLab (for PDF report generation).

## Status

⚠️ **Work in progress.** The Flask app, templates, model architectures, and
preprocessing code are in place. Two integration modules are still needed
before `/prediction` will run end-to-end:

- `fusion/fusion_pipeline.py` — needs a `FinalFusionPipeline` class with a
  `.predict(ct_result, clinical_data, genomic_data)` method that loads
  trained checkpoints and calls the four models above.
- `utils/ct_inference.py` — needs a `run_ct_inference(image_path, username)`
  function that runs the CT model and produces the Grad-CAM images.

## Project layout

```
app.py                        Flask app / routes / PDF report generator
frontend/
  templates/                  Jinja2 HTML templates
  static/                     CSS, uploaded CT scans, Grad-CAM outputs
models/                       Model architectures (CT, clinical, genomic, fusion)
preprocessing/                Dataset loaders and preprocessing scripts
fusion/                       Fusion pipeline glue code (to be added)
utils/                        CT inference glue code (to be added)
requirements.txt
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # venv\Scripts\activate on Windows
pip install -r requirements.txt
python app.py
```

By default the app binds to `127.0.0.1:5000`. If you're running inside
Docker/WSL/a VM, set `FLASK_HOST=0.0.0.0` before starting it.

## Disclaimer

This system is for academic/research purposes only and does not constitute
medical advice or diagnosis.
