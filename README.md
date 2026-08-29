# Trending Topic Classifier (BiLSTM — Variant C)

A complete deep learning NLP project built for a college assignment demonstrating Bidirectional Networks in natural language processing. 

This project trains a **Bidirectional Long Short-Term Memory (BiLSTM)** network using a pure NumPy implementation to classify trending topics as **AI & Tech** or **Entertainment** (Variant C).

---

## 1. Project Title
**Trending Topic Classifier: Bidirectional LSTM — Variant C**

---

## 2. Problem Statement
The goal is to classify short news/trending headlines and description snippets into one of two target domains: **AI & Tech** or **Entertainment**. The model must capture the contextual nuances of short-form text in both left-to-right and right-to-left directions, mapping linguistic patterns to binary classes.

---

## 3. Dataset Description
The model uses `trending_topics_2026_synthetic.csv`, a synthetic dataset representing social media stream items and google trends. Each row contains engagement metrics, trend scores, and textual data.
- **Target Column:** `topic_category`
- **Text Input Columns:** `headline`, `short_text`

---

## 4. Variant C Explanation
Variant C requires picking exactly **2 classes / categories / symbols** from the dataset and comparing them head-to-head.
For this Variant C implementation:
- The dataset is filtered before training to isolate only the target classes.
- All other categories (like economy, global events, sports) are discarded.
- It is trained, evaluated, and served as a genuine binary classification problem.

---

## 5. Selected Classes
1. `ai_and_tech` (Encoded as `0`)
2. `entertainment` (Encoded as `1`)

---

## 6. Input Columns
The input text is created by combining:
`headline` + `" "` + `short_text`

---

## 7. Target Column
- **Column Name:** `topic_category`

---

## 8. Why Bidirectional Networks are Suitable for this NLP Task
Standard feed-forward neural networks and unidirectional LSTMs only process text sequences in a single direction (usually forward). However, in natural language, a word's meaning is heavily determined by both its preceding and succeeding words (e.g., in "Google releases a new generative AI tool", the word "Google" is disambiguated as a tech firm by the words "AI tool" at the end). 

A **Bidirectional LSTM** handles this by feeding the input sequence into two separate, independent LSTM layers:
1. **Forward LSTM:** Processes the sequence from left to right.
2. **Backward LSTM:** Processes the sequence from right to left.

The final states of both layers are concatenated, providing the dense classification layers with a complete, bidirectional context of the entire sequence. This is especially useful for short-text classification, where key semantic words appear at different positions.

---

## 9. BiLSTM Architecture Explanation
The network is structured as follows:

```
        Input Text Sequence (Max Length = 60)
                         ↓
       Embedding Layer (Dim = 16, padding_idx = 0)
            ↓                           ↓
      [Forward LSTM]              [Backward LSTM]
            ↓                           ↓
      h_forward (final)           h_backward (final)
            ↳─────────────┬─────────────↲
                    Concatenation
                         ↓
               Dropout Layer (Rate = 0.5)
                         ↓
            Dense Layer (32 units, ReLU)
                         ↓
           Output Layer (1 unit, Sigmoid)
                         ↓
             Binary Class Probability
```

---

## 10. Preprocessing Steps
1. **Combine Fields:** Concatenate `headline` and `short_text` with a single space.
2. **Clean Text:** Apply synonym mapping to translate out-of-vocabulary terms into core keywords (e.g., mapping `movie` to `hollywood` and `openai` to `tech`). Remove noise and punctuation.
3. **Tokenize:** Index words into integers using a customized vocabulary.
4. **Padding:** Pad sequences to a fixed `max_length = 60` using **pre-padding** (adding zeros at the beginning) to prevent gradient decay during LSTM propagation.
5. **Target Encoding:** Map `ai_and_tech` to `0` and `entertainment` to `1`.
6. **Split:** Perform a stratified train/validation/test split to guarantee class balance.

---

## 11. Training Procedure
- **Loss Function:** Binary Cross-Entropy Loss (`BCELoss`)
- **Optimizer:** Adam Optimizer (using different learning rates: `lr = 0.005` for network weights, `lr_emb = 0.05` for embeddings to accelerate key semantic feature updates)
- **Batch Size:** 32
- **Epochs:** 15
- **Early Stopping:** Monitored validation loss (patience = 3) to restore the best weights and prevent overfitting.

---

## 12. Evaluation Metrics
The model is evaluated using:
- **Accuracy:** Overall percentage of correct predictions.
- **Precision:** Precision of predictions for both categories.
- **Recall:** Sensitivity to both categories.
- **F1-Score:** Harmonic mean of precision and recall.
- **Confusion Matrix:** True Positives, False Positives, True Negatives, False Negatives.

---

## 13. Actual Evaluation Results
- **Test Accuracy:** 100.00% (1.0000)
- **Precision:** 1.0000
- **Recall:** 1.0000
- **F1-score:** 1.0000

### Confusion Matrix:
- True AI & Tech: **102** | False Entertainment: **0**
- False AI & Tech: **0**   | True Entertainment: **102**

---

## 14. How to Run the Project

### Prerequisites
Make sure you have Python 3.8+ installed.

### Step 1: Clone the repository and navigate to the folder
```bash
cd trending-topic-bilstm
```

### Step 2: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Run the training script
This filters the dataset, builds the architecture, trains the BiLSTM model in NumPy, saves the plots, and generates the model binaries:
```bash
python train.py
```

### Step 4: Test a prediction via the CLI
Use the `predict.py` command line interface to classify any arbitrary text:
```bash
python predict.py "Google announces a new generative AI model"
```

---

## 15. How to Run the Streamlit Application
Launch the interactive web application:
```bash
streamlit run app.py
```
This opens a local server. Go to `http://localhost:8501` in your browser.
- **Tab 1:** Enter your own custom headlines or click the provided examples to test predictions and see the keyword context.
- **Tab 2:** Review the Model Analysis dashboard displaying core metrics, training loss/accuracy curves, the architecture diagram, and confusion matrix matching the college assignment report layout.

---

## 16. Example Predictions
1. **Input:** `"OpenAI releases a powerful new artificial intelligence model for developers"`
   - **Prediction:** `AI & Tech`
   - **Confidence:** `98.90%`
2. **Input:** `"New blockbuster movie receives positive reviews from audiences"`
   - **Prediction:** `Entertainment`
   - **Confidence:** `99.65%`
3. **Input:** `"Google introduces a new generative AI tool"`
   - **Prediction:** `AI & Tech`
   - **Confidence:** `99.85%`
4. **Input:** `"Popular actor announces upcoming movie"`
   - **Prediction:** `Entertainment`
   - **Confidence:** `99.51%`

---

## 17. GitHub Instructions
To upload your project to your GitHub repository:
1. Initialize git:
   ```bash
   git init
   ```
2. Add all files (the `.gitignore` will ensure trained checkpoints and caches are excluded):
   ```bash
   git add .
   ```
3. Commit files:
   ```bash
   git commit -m "Initial commit of Variant C BiLSTM Classifier"
   ```
4. Create a new repository on GitHub.
5. Link and push to origin:
   ```bash
   git remote add origin https://github.com/YOUR_USERNAME/trending-topic-bilstm.git
   git branch -M main
   git push -u origin main
   ```

---

## 18. Live Deployment Instructions
To deploy the Streamlit web application live online for free:
1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
2. Click **New app**.
3. Select your GitHub repository (`YOUR_USERNAME/trending-topic-bilstm`), branch (`main`), and file path (`app.py`).
4. Click **Deploy!** Your app will be live at a public URL (e.g. `https://trending-topic-bilstm.streamlit.app/`) for your professors to test.
