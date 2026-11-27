# IndusSLM — Run 002

Executed CPU-only Jupyter notebook comparing a 73,752-parameter autoregressive GRU encoder–decoder against Run 001's logistic-regression classifier plus multilingual rule decoder. The original 4,000/1,000 split and label SHA-256 are identical. External pretrained weights were unavailable, so pretraining was local and synthetic, not a fine-tune of an existing foundation model.

## Reproduce

Install `torch numpy scikit-learn matplotlib jupyter`, then run all cells in [`IndusSLM_Run002.ipynb`](../../notebooks/IndusSLM_Run002.ipynb), or execute `python run2.py` from this directory. The notebook has saved outputs. No API key, GPU or external model/data download needed (dependencies must be installed). Outputs include model weights, blind data, labels, predictions, and JSON metrics. The checkpoint is a PyTorch state dictionary with vocabulary; only load trusted checkpoints.

## Results

| Metric | Rules | SLM English | SLM Tamil | SLM Hindi |
|---|---:|---:|---:|---:|
| Structure / exact output | 91.6% | 90.0% | 89.7% | 89.6% |
| Novel-sequence structure | 96.5% | 96.2% | 96.2% | 96.2% |
| Random-control false positive | 15.6% | 14.4% | 14.4% | 14.4% |
| Fish ambiguity (64 cases) | 100% | 100% | 100% | 100% |
| Explicit hints (128 cases) | 100% | 100% | 100% | 100% |

648 synthetic pretraining rows, 13,542 supervised examples. Training time 22.55 seconds on the measured CPU, excluding data preparation, notebook startup, and evaluation. No pretraining ablation or confidence intervals were run.

## Scientific scope

No authentic Indus inscriptions or historically reconstructed Proto-Dravidian forms are tested. English, Tamil, and Hindi glosses are illustrative and closed-vocabulary. A/B are observationally identical; the ambiguity task is supervised to return both readings. Context hints explicitly provide the intended interpretation and are not archaeological evidence. Test reuse supports comparison but does not constitute new independent confirmation. The simulation is computationally blinded, not genuinely independent double blind. Neither model identifies the historical language or sign meanings. The rule decoder uses the generator's categories and dictionary; the SLM receives raw synthetic tokens. No claim of general-purpose multilingual model capability or superiority is made.

[Run 001](../README.md) · [Open in Colab](https://colab.research.google.com/github/smkalle/ai_notebooks/blob/main/notebooks/IndusSLM_Run002.ipynb) · [Recorded metrics](results.json)
