# Indus script and Proto-Dravidian — Run 001

A reproducible blinded **synthetic** benchmark inspired by the Indus-script fish/star rebus hypothesis. It tests whether artificial sign-order patterns distinguish language-like, administrative and shuffled sequences, and whether structure alone identifies the semantics of a rebus.

[Open notebook on GitHub](../notebooks/Indus_Proto_Dravidian_Blind_Benchmark.ipynb) | [Open in Colab](https://colab.research.google.com/github/smkalle/ai_notebooks/blob/main/notebooks/Indus_Proto_Dravidian_Blind_Benchmark.ipynb)

## Research question and method

Generate 4,000 training observations and 1,000 test observations from four balanced groups:

| Group | Synthetic encoding |
|---|---|
| A | Dravidian-inspired fish → star rebus |
| B | Literal fish reading, identical grammar to A |
| C | Reordered administrative pattern |
| D | Random permutation of the same tokens |

The generator writes sign sequences and ground truth to separate files. It computes a SHA-256 commitment to the labels before decoding. A logistic regression classifier uses token categories, positions and adjacent pairs. A/B are pooled into L, with a seeded coin flip for four-way predictions. The decoder does not use test labels, and unblinding takes place only after prediction files are written.

## Reproduced results

| Metric | Run 001 |
|---|---:|
| Three-way structural accuracy | 91.6% |
| Three-way balanced accuracy | 88.8% |
| Four-way accuracy | 66.7% |
| A/B accuracy among actual linguistic calls (coin flip) | 50.2% |
| Shuffled controls classified as language-like | 15.6% |
| Language vs other ROC AUC | 0.978828 |
| Test observations with sequences absent from training | 315/1,000 |

Four-way confusion matrix, rows actual and columns predicted:

| | A | B | C | D |
|---|---:|---:|---:|---:|
| A |129|121|0|0|
| B |128|122|0|0|
| C |0|0|250|0|
| D |23|16|45|166|

Ground-truth CSV SHA-256: `4a0a24331981c3b84f39cdc15c9fe55c9bc7c818b06826a7aa1bfe5b1b8ec21d`.

The original Python experiment was rerun before publication and reproduced these results. The notebook contains the same core logic, organized into cells with additional integrity checks.

## Run locally

```bash
git clone https://github.com/smkalle/ai_notebooks.git
cd ai_notebooks
python -m pip install jupyter numpy==2.3.5 scikit-learn==1.8.0 matplotlib
jupyter notebook notebooks/Indus_Proto_Dravidian_Blind_Benchmark.ipynb
```

Run all cells in order. Tested original script with Python 3.13.5. No API key, GPU or data download is required. The notebook generates `indus_run001/` containing:

- `blind_inscriptions.csv` — test IDs and artificial glyph-token sequences.
- `sealed_truth.csv` — labels and synthetic meanings.
- `predictions.csv` — predictions, probabilities and alternative readings.
- `results.json` — metrics and truth hash.

## What the experiment does and does not show

The classifier learns a hand-designed grammar from features that explicitly encode its token categories. The 100% administrative accuracy reflects the simplified generation rules, not real archaeology. A and B are statistically indistinguishable by design: their chance-level distinction is expected. Shuffled controls can accidentally match the grammar. The test split is independently seeded, but 685 of 1,000 observations have a sequence seen in training. No separate novelty-slice accuracy is claimed.

**This is not a decipherment of the Indus script, evidence for Proto-Dravidian, a reconstruction of historical phonology, or a genuinely independent double-blind study.** It is a computationally blinded synthetic demonstration; the label file and seed are accessible to the notebook operator. The original attempt to retrieve an authentic corpus failed. No authentic inscription was tested. The historical script remains undeciphered.

## Next experiment

Use provenance-tracked authentic sign sequences; independently sourced archaeological metadata; reconstructed roots and sound correspondences; matched alternative linguistic and nonlinguistic hypotheses; artifact/site/sequence-disjoint holdouts; and independently isolated encoder, decoder and adjudicator processes. Freeze hypotheses and evaluation criteria before unblinding.

## Background reading

- [Asko Parpola, A Dravidian solution to the Indus script problem (2010)](https://tuhat.helsinki.fi/ws/portalfiles/portal/127256525/Parpola_A_2010._A_Dravidian_solution_to_the_Indus_script_problem.pdf).
- [Burrow and Emeneau, Dravidian Etymological Dictionary](https://dsal.uchicago.edu/dictionaries/burrow/).

These are research starting points, not sources of the generated data.

Run 001 developed with AI assistance, November 2026.

## Follow-up: Run 002

[CPU multilingual generative benchmark](run002/README.md) compares the original classifier with a 73,752-parameter GRU on the same test split. [Executed notebook](../notebooks/IndusSLM_Run002.ipynb) · [Colab](https://colab.research.google.com/github/smkalle/ai_notebooks/blob/main/notebooks/IndusSLM_Run002.ipynb).
