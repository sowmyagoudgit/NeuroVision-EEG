# Data

## Source
**Stanford EEG visual-object dataset** — Kaneshiro B., Perreau Guimaraes M., Kim H.-S., Norcia A.M., Suppes P. (2015).
*A Representational Similarity Analysis of the Dynamics of Object Processing Using Single-Trial EEG Classification.* PLoS ONE 10(8): e0135697.
Download: https://purl.stanford.edu/bq914sc3730 (CC BY 3.0). This is the "Stanford [73]" dataset in Table II/III of the reference IEEE paper.

| Property | Value |
|---|---|
| Subjects used | S1, S2, S3 (of 10) |
| Trials | 5,188 / 5,185 / 5,186 (15,559 total) |
| Electrodes | 124 (EGI 128-channel HydroCel net, 4 face channels removed) |
| Sampling rate | 62.5 Hz, 32 samples per trial (0–496 ms after image onset) |
| Labels | 6 categories (Human Body, Human Face, Animal Body, Animal Face, Fruit/Vegetable, Inanimate Object), 72 images |
| Preprocessing by authors | band-pass filtered, downsampled, average-referenced, artifact-cleaned |

## Why not the THINGS-EEG figshare link?
The figshare THINGS-EEG release is ~50 GB and contains time-resolved **RDMs** (275 × 1854 × 1854), not single EEG trials, so CNN/LSTM/GAN models cannot be trained on it. The Stanford dataset is a smaller benchmark used in the same paper.

## Folder layout
```
raw/        S1.mat, S2.mat, S3.mat (original files, MATLAB v5)
processed/  processed_splits.npz  – standardised train/val/test arrays (float16)
            sample_inputs.npz     – 12 raw held-out test trials + true labels (for the prediction notebook)
            new_trial_example.csv – one trial exported as CSV by the prediction notebook
```

## Important note on the provided raw files
The three `.mat` files supplied for this project are **incomplete downloads** (~140 MB each; the compressed `X_2D` stream inside each file is cut off at ~88–89 %).
MATLAB stores `X_2D` column-major with electrode-major features, so the missing part is the last electrodes. The training notebook's loader recovers every **complete** electrode directly from the compressed stream (no values are invented):

| Subject | Electrodes recovered |
|---|---|
| S1 | 110 / 124 |
| S2 | 109 / 124 |
| S3 | 111 / 124 |

Electrodes **E1–E109** (common to all subjects, all 32 time samples, all trials) are used. They include all occipital/parietal visual electrodes (e.g. E70≈O1, E75≈Oz, E83≈O2); E110–E124 lie mainly over the right temporal / fronto-temporal region.
If complete files are placed in `raw/`, the notebook automatically loads them normally and uses all 124 electrodes.
