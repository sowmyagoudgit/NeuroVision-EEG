# EEG-Based Visual Object Classification using CNN, LSTM, CNN-LSTM and Conditional GAN

## Problem Statement
The task is to decode **which kind of object a person is looking at** from a single 0.5-second EEG recording taken while they view the image. It is a 6-class classification problem: Human Body, Human Face, Animal Body, Animal Face, Fruit/Vegetable and Inanimate Object.

## IEEE Paper
W. Li, P. Zhao, C. Xu, Y. Hou, W. Jiang, A. Song, **"Deep Learning for EEG-Based Visual Classification and Reconstruction: Panorama, Trends, Challenges and Opportunities,"** *IEEE Transactions on Biomedical Engineering*, vol. 72, no. 11, pp. 3374–3390, Nov. 2025. doi: 10.1109/TBME.2025.3568282 (IEEE Xplore 10993346).

The paper is a review. It describes a general **encoder–decoder framework** (Fig. 1):

- EEG feature **encoders**: CNN, LSTM, Transformer and hybrid LSTM+CNN models.
- **Classification decoders**: FC, MLP or SVM layers.
- **GAN decoders**, both standard and conditional (Fig. 2).

Its benchmark datasets are listed in Table II, and accuracy is the main classification metric (Table III).

## Dataset
**Stanford EEG visual-object dataset** (Kaneshiro et al., PLoS ONE 2015), listed as "Stanford [73]" in the paper's Tables II and III. Subjects S1–S3 are used:

- 15,559 trials in total;
- 124-electrode EGI net, recorded at 62.5 Hz with 32 samples per trial (0–496 ms after image onset);
- 72 images across 6 categories.

The THINGS-EEG link originally provided is ~50 GB and contains representational dissimilarity matrices rather than EEG trials, so it cannot be used to train these models. Details are in [`data/README.md`](data/README.md).

> **Data note:** the supplied `S1.mat`–`S3.mat` are incomplete downloads (cut at ~88 %). The loader recovers every intact electrode, so **E1–E109 are used**. These include all occipital and parietal visual electrodes. If complete files are put in `data/raw/`, all 124 electrodes are used automatically.

## Proposed System (GAN + LSTM + CNN)
| Component | Role (paper mapping) | Implementation |
|---|---|---|
| **CNN** | CNN-based EEG encoder + FC decoder | Temporal conv → depthwise spatial conv over all electrodes → separable conv → softmax |
| **LSTM** | LSTM-based encoder + FC decoder | 2 stacked LSTMs (128, 64) over 32 time steps → dense → softmax |
| **CNN-LSTM** | Hybrid LSTM+CNN encoder (e.g. RLN, TSCNN) | CNN temporal/spatial filters → 2 stacked LSTMs (64, 32) → softmax |
| **cGAN** | Conditional GAN (paper Fig. 2b) for EEG generation | Conditional WGAN-GP with an auxiliary classifier. The generator turns noise + category into an EEG trial (32 × 109); the critic outputs a Wasserstein score and a class prediction. |
| **cGAN-augmented CNN-LSTM** | GAN-based data augmentation | The best encoder retrained on real trials plus 5,130 synthetic trials |

## Algorithms and Pipeline
1. **Loading:** reads the MATLAB v5 files, with recovery of truncated files. `X_2D` is reshaped to (trials, electrodes, time).
2. **EDA:**
   - class balance;
   - number of repetitions per image;
   - average responses (ERPs) at E70, E75 and E83 (≈O1, Oz, O2);
   - power spectral density (PSD);
   - global field power;
   - PCA plot.
3. **Cleaning:** checks for NaN/Inf, duplicate trials and flat electrodes. Artifact trials are rejected by peak-to-peak amplitude (Q3 + 3·IQR), with the threshold learned on the training set only.
4. **Split:** stratified 70/15/15 split by subject × category, made **before** any fitting so no information leaks from validation or test data.
5. **Preprocessing:** a per-electrode `StandardScaler` fitted on training data only, saved for reuse at prediction time.
6. **Feature analysis:** ANOVA F-scores per electrode and per time point. Information peaks at ~160 ms over occipito-parietal electrodes.
7. **Training:**
   - classifiers: Adam optimiser, early stopping on validation accuracy, learning-rate reduction when the validation loss stalls;
   - cGAN: WGAN-GP (n_critic = 2, gradient penalty 10, auxiliary class loss), 40 epochs, with a faster critic learning rate than the generator's.
8. **Evaluation:**
   - classifiers: accuracy, top-2 accuracy, macro precision/recall/F1, Cohen's κ, one-vs-rest ROC-AUC and confusion matrices;
   - GAN: ERP and PSD correlation between real and synthetic trials, and how often the real-data classifier assigns synthetic trials to their intended class.
9. **Selection:** the best model is chosen on **validation** accuracy. The test set is used only for reporting.

## Folder Structure
```text
PROJECT_MAIN/
├── code/
│   ├── 01_Data_Preprocessing_and_Model_Training.ipynb
│   └── 02_Best_Model_Prediction.ipynb
├── data/
│   ├── raw/                 S1.mat, S2.mat, S3.mat
│   ├── processed/           processed_splits.npz, sample_inputs.npz, new_trial_example.csv
│   └── README.md
├── models/
│   ├── cnn_model/                   cnn.keras, metadata.json
│   ├── lstm_model/                  lstm.keras, metadata.json
│   ├── cnn_lstm_model/              cnn_lstm.keras, metadata.json
│   ├── cgan_model/                  cgan_generator.keras, cgan_critic.keras, cgan_training_log.csv, metadata.json
│   ├── cgan_augmented_classifier/   cgan_aug_cnn_lstm.keras, metadata.json
│   ├── preprocessing/               eeg_standard_scaler.joblib, preprocessing_config.json
│   ├── best_model/                  best_model.keras, eeg_standard_scaler.joblib, best_model_metadata.json
│   └── model_evaluation_results/    model_comparison.csv, all_results.json, report + plots
├── webapp/                  Flask web application (see "Web Application" below)
├── requirements.txt
└── README.md
```

## Installation
```bash
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
Tested with Python 3.13, TensorFlow 2.21 / Keras 3.15 (CPU), scikit-learn 1.9, NumPy 2.5.

## How to Run the Training Notebook
1. Put `S1.mat`, `S2.mat` and `S3.mat` in `data/raw/`. They can be downloaded from https://purl.stanford.edu/bq914sc3730.
2. Run:
   ```bash
   cd code
   jupyter notebook 01_Data_Preprocessing_and_Model_Training.ipynb   # then Run All
   ```
   The notebook regenerates `data/processed/` and everything in `models/`. A full run takes about 60 minutes on a 2-core CPU.

## How to Run the Prediction Notebook
```bash
cd code
jupyter notebook 02_Best_Model_Prediction.ipynb   # Run All
```
The notebook loads only `models/best_model/` and applies the saved scaler. It then predicts:

- 12 held-out sample trials from `data/processed/sample_inputs.npz`;
- one trial loaded from a CSV file.

For each trial it reports the category, the confidence and the probability of every class. To predict your own trial, point `NEW_INPUT` at a `.csv` or `.npy` file. The file must hold either an array of shape (electrodes ≥ 109, 32) or a flat Stanford `X_2D` row.

## Model Results
These results come from the executed notebook. Test set: 2,333 real held-out trials; chance level = 16.7 %.

| Model | Val Acc | Test Acc | Macro-F1 | ROC-AUC (OvR) | Cohen κ |
|---|---|---|---|---|---|
| CNN | 0.4145 | 0.4089 | 0.4032 | 0.7536 | 0.2907 |
| LSTM | 0.3416 | 0.3288 | 0.3271 | 0.6795 | 0.1945 |
| **CNN-LSTM** | **0.4586** | **0.4333** | **0.4287** | **0.7836** | **0.3200** |
| cGAN-augmented CNN-LSTM | 0.4252 | 0.4016 | 0.3989 | 0.7540 | 0.2819 |

**cGAN fidelity** (synthetic vs real training data):

- spatio-temporal ERP correlation: 0.680;
- log-PSD correlation: 0.956;
- 61.3 % of synthetic trials are classified as their intended class by the real-data CNN-LSTM.

Best-model per-class F1 scores: Human Face 0.58, Animal Face 0.49, Animal Body 0.46, Inanimate Object 0.38, Human Body 0.37, Fruit/Vegetable 0.30.

For reference, the paper's Table III reports 50–56 % 6-category accuracy on the same dataset. Those methods used **per-subject 10-fold cross-validation** with all 124 electrodes. This project trains one model pooled across three subjects with 109 electrodes and a held-out test split, so the numbers are not directly comparable.

## Best Model
**CNN-LSTM** (selected on validation accuracy). It is saved in `models/best_model/best_model.keras` together with `eeg_standard_scaler.joblib` and `best_model_metadata.json`.

## Conclusion
- Every proposed model decodes object category from single-trial EEG far above chance.
- The hybrid **CNN-LSTM** encoder performs best (43.3 % test accuracy, ROC-AUC 0.78). This supports the paper's view that combining convolutional spatial–temporal filtering with recurrent temporal modelling gives stronger EEG features.
- The pure LSTM is weakest, because it has no spatial filtering across 109 electrodes.
- The conditional GAN learned realistic and class-specific EEG. However, adding its synthetic trials to training **did not improve** accuracy: the generated trials are more prototypical than noisy real single trials. This reflects the challenge the paper highlights, that GANs struggle with small, noisy EEG data.
- Possible next steps:
  - use complete 124-electrode files;
  - train per-subject models with 10-fold cross-validation, as the paper does;
  - mix synthetic data at a lower ratio, or add noise to it.

---

# Web Application — NeuroVision EEG

A Flask web app that serves the saved best model (`models/best_model/`, CNN-LSTM) with user accounts, admin approval, history and charts.

## What it does
- **Public pages:** Home, About, User Login, Admin Login, Register.
- **Registration:** asks for name, email and password. New accounts are created as `role=user`, `status=PENDING`; the server sets these values, so a form can never create an admin.
  - Pending users see an "awaiting approval" message and cannot log in.
  - Rejected users cannot log in.
- **User area:** available only to approved users.
  - **Dashboard:** your prediction count, average confidence, accuracy on labelled trials, a category chart and an activity-per-day chart, plus a chart of the real test metrics of every trained model.
  - **Classify EEG:** pick one of the 12 held-out test trials from `data/processed/sample_inputs.npz`, or upload a `.csv`/`.npy` trial. The app applies the saved scaler, runs the CNN-LSTM, and shows the category, confidence, class probabilities and the occipital ERP.
  - **History:** your own records only.
  - **Profile:** change your name or password.
  - **Logout.**
- **Admin area:**
  - dashboard with user-status and prediction charts;
  - approve, reject, set pending or delete users;
  - every user's prediction records;
  - a full activity log (registrations, logins, failed or blocked logins, predictions, admin actions, profile changes).
- **JSON APIs:**
  - `GET /api/history`: your own records, or all records for the admin.
  - `POST /api/predict` with body `{"trial": [[...109 x 32...]]}` and an `X-CSRFToken` header.

## Security
- Passwords are hashed with Werkzeug (scrypt), and password strength rules are enforced.
- Every protected page and API checks login, role and `APPROVED` status on the server, on every request. Rejecting or deleting a user ends their current session.
- **Sessions:** HttpOnly, SameSite=Lax cookies; the session is reset at login; 30-minute lifetime. Set `SESSION_COOKIE_SECURE=1` when serving over HTTPS.
- **CSRF:** every POST needs a token; logout is POST-only.
- **Login lockout:** 15 minutes after 5 failed attempts.
- **Uploads:** 2 MB limit, `.csv`/`.npy` only, shape and NaN checks. Uploaded files are never written to disk.
- **Headers:** a strict Content-Security-Policy (`script-src 'self'`, no inline scripts) plus anti-framing and nosniff headers. Users get a 404 for other users' records.
- Bootstrap 5.3, Bootstrap Icons and Chart.js 4.4 are bundled in `webapp/static/vendor/`, so the app needs no CDN or internet access.

## Setup and run
```bash
cd PROJECT_MAIN
pip install -r requirements.txt
cd webapp
python app.py                      # http://127.0.0.1:5000
```
- On first start the app creates the SQLite database `webapp/instance/neurovision.db` (tables plus the default admin) and a random `instance/secret_key`. Set the `SECRET_KEY` environment variable to override the key.
- To change the address, set `HOST=0.0.0.0` and/or `PORT=8000`.
- To reset everything, stop the app and delete `webapp/instance/`.

**Default administrator** (created automatically, password stored hashed):

| Username | Password |
|---|---|
| `admin` | `Admin@123` |

Change this password before any real deployment. There is no change-password page for the admin yet; see Known limitations below.

## Tests
```bash
cd webapp
python -m pytest -q tests          # 20 tests
```
The tests cover:

- **Main flow:** registration → PENDING → blocked login → admin login → approval → user login → dashboard → prediction (sample, CSV, NPY and API). Each prediction is checked to match the model's direct output.
- **Access rules:**
  - history shows only the user's own records;
  - a second user cannot see the first user's records;
  - the admin can see all records and the activity log;
  - a rejected user is logged out and blocked;
  - deleting a user removes their records.
- **Security checks:** CSRF rejection, role separation, unauthorised redirects and 401/403 responses, the login lockout, and the security headers.

## Web app structure
```text
webapp/
├── app.py            routes, access control, CSRF, security headers
├── db.py             SQLite schema + default admin seeding
├── predictor.py      loads models/best_model + scaler (same preprocessing as notebook 02)
├── templates/        Bootstrap pages (public, user, admin)
├── static/           css, js (Chart.js wiring), vendor libraries, favicon
└── tests/test_app.py
```

## Known limitations
- The admin password can only be changed in the database. There is no admin profile page.
- Uses Flask's built-in development server. For production, run it behind a WSGI server such as `gunicorn "app:create_app()"`, use HTTPS, and set `SECRET_KEY`.
- Times are stored and shown in UTC.
- Uploaded trials must already be preprocessed the way the Stanford dataset is: 62.5 Hz, 32 samples, EGI electrode order. Raw EEG recordings are not supported.
- The model is about 43 % accurate on unseen single trials (chance is 16.7 %), so individual predictions are often wrong. This is a research demonstration, not a medical device.

---

# Project Screenshots

## NeuroVision EEG Web Application

### Screenshot 1
![Screenshot 1](screenshots/Screenshot%202026-12-21%20130817.png)

### Screenshot 2
![Screenshot 2](screenshots/Screenshot%202026-12-21%20130849.png)

### Screenshot 3
![Screenshot 3](screenshots/Screenshot%202026-12-21%20130922.png)

### Screenshot 4
![Screenshot 4](screenshots/Screenshot%202026-12-21%20130936.png)

### Screenshot 5
![Screenshot 5](screenshots/Screenshot%202026-12-21%20131642.png)
