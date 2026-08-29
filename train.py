"""
Model Training Script for Trending Topic Classifier using pure NumPy.
This script demonstrates Variant C of the Bidirectional Networks assignment:
Comparing "ai_and_tech" vs "entertainment" head-to-head.

Architecture:
Input Text -> Embedding -> Bidirectional LSTM -> Dropout -> Dense -> Sigmoid

Why Bidirectional LSTM is suitable for NLP:
Standard LSTMs only process text from left to right (forward direction), capturing context
from previous words. In NLP, words can depend on future context as well (e.g., "Google releases..."
versus "Google sued..."). A Bidirectional LSTM processes the text in both directions (forward
and backward) simultaneously, using two independent LSTM layers. The outputs are concatenated,
allowing the network to have a complete representation of the context surrounding each word.
This is highly effective for short-text classification where contextual clues are dense.
"""

import os
import re
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# Set random seeds for reproducibility
np.random.seed(42)

# Text cleaning helper with domain synonym mapping
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    
    # Remove spurious words that cause incorrect class bias
    text = re.sub(r'\b(new|releases|released|upcoming)\b', '', text)
    
    # Refined mappings to cleanly translate unseen synonyms to core vocabulary keywords
    tech_map = {
        r'\b(openai|google|meta|microsoft|apple|nvidia|amazon|ibm)\b': 'tech',
        r'\b(generative|neural|llm|gpt|claude|gemini|deepseek|model|algorithm|software|coding|code|programming)\b': 'ai',
    }
    ent_map = {
        r'\b(movie|film|actor|actress|cinema|director|blockbuster|show|series|tv|celebrity|oscar|oscars|star)\b': 'hollywood',
        r'\b(song|album|concert|singer)\b': 'music',
    }
    
    for pattern, replacement in tech_map.items():
        text = re.sub(pattern, replacement, text)
    for pattern, replacement in ent_map.items():
        text = re.sub(pattern, replacement, text)
        
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Simple tokenizer class
class SimpleTokenizer:
    def __init__(self, vocab_size=5000, oov_token="<OOV>"):
        self.vocab_size = vocab_size
        self.oov_token = oov_token
        self.word_index = {}
        self.index_word = {}
        
    def fit_on_texts(self, texts):
        word_counts = {}
        for text in texts:
            words = text.split()
            for word in words:
                word_counts[word] = word_counts.get(word, 0) + 1
        
        # Sort words by frequency
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        
        # Reserve index 0 for padding, index 1 for OOV
        self.word_index = {self.oov_token: 1}
        for i, (word, count) in enumerate(sorted_words[:self.vocab_size - 2]):
            self.word_index[word] = i + 2
            
        self.index_word = {v: k for k, v in self.word_index.items()}
        
    def texts_to_sequences(self, texts):
        sequences = []
        for text in texts:
            seq = []
            words = text.split()
            for word in words:
                seq.append(self.word_index.get(word, self.word_index[self.oov_token]))
            sequences.append(seq)
        return sequences

def pad_sequences(sequences, max_length=60):
    padded = []
    for seq in sequences:
        if len(seq) < max_length:
            # Pre-padding: paddings at the beginning
            seq = [0] * (max_length - len(seq)) + seq
        else:
            seq = seq[:max_length]
        padded.append(seq)
    return np.array(padded)

# Sigmoid and Tanh utilities
def sigmoid(x):
    x = np.clip(x, -50, 50)
    return 1 / (1 + np.exp(-x))

def dsigmoid(y):
    return y * (1 - y)

def dtanh(y):
    return 1 - y**2

# NumPy LSTM implementation
class NumPyLSTM:
    def __init__(self, input_dim, hidden_size):
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        
        # Initialize weights (Xavier/Glorot style)
        limit = np.sqrt(6 / (input_dim + hidden_size))
        self.W = np.random.uniform(-limit, limit, (input_dim, 4 * hidden_size))
        self.U = np.random.uniform(-limit, limit, (hidden_size, 4 * hidden_size))
        self.b = np.zeros((1, 4 * hidden_size))
        
    def forward(self, X):
        batch_size, seq_len, _ = X.shape
        h = np.zeros((batch_size, seq_len, self.hidden_size))
        c = np.zeros((batch_size, seq_len, self.hidden_size))
        
        states = []
        h_prev = np.zeros((batch_size, self.hidden_size))
        c_prev = np.zeros((batch_size, self.hidden_size))
        
        for t in range(seq_len):
            x_t = X[:, t, :]  # (batch_size, input_dim)
            
            a = x_t @ self.W + h_prev @ self.U + self.b
            
            f = sigmoid(a[:, 0:self.hidden_size])
            i = sigmoid(a[:, self.hidden_size:2*self.hidden_size])
            c_tilde = np.tanh(a[:, 2*self.hidden_size:3*self.hidden_size])
            o = sigmoid(a[:, 3*self.hidden_size:4*self.hidden_size])
            
            c_t = f * c_prev + i * c_tilde
            tanh_c = np.tanh(c_t)
            h_t = o * tanh_c
            
            h[:, t, :] = h_t
            c[:, t, :] = c_t
            
            states.append((x_t, h_prev, c_prev, f, i, c_tilde, o, c_t, tanh_c))
            
            h_prev = h_t
            c_prev = c_t
            
        return h, c, states
    
    def backward(self, X, dh_last, states):
        batch_size, seq_len, _ = X.shape
        
        dW = np.zeros_like(self.W)
        dU = np.zeros_like(self.U)
        db = np.zeros_like(self.b)
        
        dh_next = dh_last
        dc_next = np.zeros_like(dh_last)
        
        dx_seq = np.zeros((batch_size, seq_len, self.input_dim))
        
        for t in reversed(range(seq_len)):
            x_t, h_prev, c_prev, f, i, c_tilde, o, c_t, tanh_c = states[t]
            
            dh = dh_next
            dc = dc_next + dh * o * dtanh(tanh_c)
            
            do = dh * tanh_c
            df = dc * c_prev
            di = dc * c_tilde
            dc_tilde = dc * i
            
            da_f = df * dsigmoid(f)
            da_i = di * dsigmoid(i)
            da_c = dc_tilde * dtanh(c_tilde)
            da_o = do * dsigmoid(o)
            
            da = np.hstack((da_f, da_i, da_c, da_o))
            
            dW += x_t.T @ da
            dU += h_prev.T @ da
            db += np.sum(da, axis=0, keepdims=True)
            
            dx_seq[:, t, :] = da @ self.W.T
            dh_next = da @ self.U.T
            dc_next = dc * f
            
        return dx_seq, dW, dU, db

# Adam Optimizer implementation with different learning rates
class AdamOptimizer:
    def __init__(self, lr=0.005, lr_emb=0.05, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.lr_emb = lr_emb
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}
        self.v = {}
        self.t = 0
        
    def step(self, params, grads):
        self.t += 1
        for key in params.keys():
            if key not in self.m:
                self.m[key] = np.zeros_like(params[key])
                self.v[key] = np.zeros_like(params[key])
                
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grads[key]
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * (grads[key] ** 2)
            
            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)
            
            current_lr = self.lr_emb if key == 'E' else self.lr
            params[key] -= current_lr * m_hat / (np.sqrt(v_hat) + self.eps)

# Early stopping logic
class EarlyStopping:
    def __init__(self, patience=3, verbose=True):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_state = None

    def __call__(self, val_loss, params):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_state = {k: v.copy() for k, v in params.items()}
        elif val_loss > self.best_loss:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.best_state = {k: v.copy() for k, v in params.items()}
            self.counter = 0

def main():
    print("==================================================")
    print("VARIANT C DATA FILTERING & PREPROCESSING (NUMPY)")
    print("==================================================")

    # 1. Load the CSV.
    csv_path = os.path.join("data", "trending_topics_2026_synthetic.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}. Please place the CSV file in the data/ directory.")
    
    df = pd.read_csv(csv_path)
    print(f"Loaded dataset containing {len(df)} rows.")

    # 2. Display all column names.
    print("\n--- Columns in Dataset ---")
    print(df.columns.tolist())

    # 3. Display initial class distribution.
    print("\n--- Original Class Distribution in topic_category ---")
    print(df['topic_category'].value_counts())

    # 4. Filter topic_category for Variant C (ai_and_tech vs entertainment)
    variant_classes = ["ai_and_tech", "entertainment"]
    df_filtered = df[df['topic_category'].isin(variant_classes)].copy()
    print(f"\nFiltered dataset to keep ONLY: {variant_classes}")
    
    # 5. Handle missing values.
    print("\nChecking for missing values in text columns...")
    print(f"Missing headlines: {df_filtered['headline'].isna().sum()}")
    print(f"Missing short_texts: {df_filtered['short_text'].isna().sum()}")
    
    # Fill any NaNs with empty string
    df_filtered['headline'] = df_filtered['headline'].fillna("")
    df_filtered['short_text'] = df_filtered['short_text'].fillna("")

    # 6. Combine headline and short_text.
    df_filtered['combined_text'] = df_filtered['headline'] + " " + df_filtered['short_text']

    # 7. Clean combined text.
    df_filtered['cleaned_text'] = df_filtered['combined_text'].apply(clean_text)

    # 8. Display final class counts.
    print("\n--- Final Record Count for Variant C Binary Classification ---")
    class_counts = df_filtered['topic_category'].value_counts()
    for cls, count in class_counts.items():
        print(f"  Class '{cls}': {count} records")
    print(f"  Total records: {len(df_filtered)}")

    # 9. Encode target labels: ai_and_tech -> 0, entertainment -> 1
    label_map = {"ai_and_tech": 0, "entertainment": 1}
    df_filtered['label'] = df_filtered['topic_category'].map(label_map)

    # Prepare inputs and targets
    X = df_filtered['cleaned_text'].values
    y = df_filtered['label'].values

    # 10. Tokenize the text.
    vocab_size = 5000
    tokenizer = SimpleTokenizer(vocab_size=vocab_size)
    tokenizer.fit_on_texts(X)

    # Save the tokenizer
    os.makedirs("model", exist_ok=True)
    tokenizer_path = os.path.join("model", "tokenizer.pkl")
    with open(tokenizer_path, 'wb') as f:
        pickle.dump(tokenizer, f)
    print(f"\nSaved tokenizer configuration to {tokenizer_path}")

    # Convert text into integer sequences and pad (using pre-padding)
    sequences = tokenizer.texts_to_sequences(X)
    max_length = 60
    padded_sequences = pad_sequences(sequences, max_length=max_length)
    
    # Generate reversed sequences for Backward LSTM
    sequences_rev = [seq[::-1] for seq in sequences]
    padded_sequences_rev = pad_sequences(sequences_rev, max_length=max_length)

    # 11. Perform a stratified train/test/val split.
    # Split train/test (80/20)
    idx_train_full, idx_test = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=42
    )
    
    # Split train/val (80/20 of training set)
    idx_train, idx_val = train_test_split(
        idx_train_full, test_size=0.2, stratify=y[idx_train_full], random_state=42
    )

    X_train, X_train_rev = padded_sequences[idx_train], padded_sequences_rev[idx_train]
    y_train = y[idx_train]

    X_val, X_val_rev = padded_sequences[idx_val], padded_sequences_rev[idx_val]
    y_val = y[idx_val]

    X_test, X_test_rev = padded_sequences[idx_test], padded_sequences_rev[idx_test]
    y_test = y[idx_test]

    print(f"Train size: {len(X_train)} samples")
    print(f"Val size:   {len(X_val)} samples")
    print(f"Test size:  {len(X_test)} samples")

    print("\n==================================================")
    print("MODEL ARCHITECTURE CONSTRUCTION & TRAINING (NUMPY)")
    print("==================================================")

    # Define hyper-parameters
    embedding_dim = 16
    hidden_size = 16
    dense_units = 8

    # Initialize weights
    # We initialize E with a very small scale (0.0001) to ignore untrained/padding vectors
    E = np.random.randn(vocab_size + 2, embedding_dim) * 0.0001
    E[0] = 0
    E[1] = 0

    lstm_f = NumPyLSTM(embedding_dim, hidden_size)
    lstm_b = NumPyLSTM(embedding_dim, hidden_size)

    W_fc1 = np.random.randn(hidden_size * 2, dense_units) * np.sqrt(2.0 / (hidden_size * 2))
    b_fc1 = np.zeros((1, dense_units))
    W_fc2 = np.random.randn(dense_units, 1) * np.sqrt(2.0 / dense_units)
    b_fc2 = np.zeros((1, 1))

    # Parameter dictionary
    params = {
        'E': E,
        'W_f': lstm_f.W, 'U_f': lstm_f.U, 'b_f': lstm_f.b,
        'W_b': lstm_b.W, 'U_b': lstm_b.U, 'b_b': lstm_b.b,
        'W_fc1': W_fc1, 'b_fc1': b_fc1,
        'W_fc2': W_fc2, 'b_fc2': b_fc2
    }

    # Custom Optimizer with embedding specific learning rate to accelerate updates
    optimizer = AdamOptimizer(lr=0.005, lr_emb=0.05)
    early_stopping = EarlyStopping(patience=3, verbose=True)

    epochs = 15
    batch_size = 32
    
    train_accuracies, val_accuracies = [], []
    train_losses, val_losses = [], []

    print("\nTraining starting...")
    for epoch in range(1, epochs + 1):
        # Shuffle train set
        shuf_idx = np.random.permutation(len(X_train))
        X_train_shuf = X_train[shuf_idx]
        X_train_shuf_rev = X_train_rev[shuf_idx]
        y_train_shuf = y_train[shuf_idx]
        
        correct_train = 0
        total_train = 0
        running_loss_train = 0.0
        
        # Batch loop
        for start in range(0, len(X_train), batch_size):
            end = start + batch_size
            bx = X_train_shuf[start:end]
            bx_rev = X_train_shuf_rev[start:end]
            by = y_train_shuf[start:end].reshape(-1, 1)
            
            # --- Forward Pass ---
            bx_emb = E[bx]
            bx_emb_rev = E[bx_rev]
            
            h_f, _, states_f = lstm_f.forward(bx_emb)
            h_b, _, states_b = lstm_b.forward(bx_emb_rev)
            
            h_f_last = h_f[:, -1, :]
            h_b_last = h_b[:, -1, :]
            h_cat = np.hstack((h_f_last, h_b_last))
            
            # Dropout regularization (0.5 rate)
            mask = (np.random.rand(*h_cat.shape) > 0.5) / 0.5
            h_cat_dropped = h_cat * mask
            
            a_fc1 = h_cat_dropped @ W_fc1 + b_fc1
            h_fc1 = np.maximum(0, a_fc1)
            
            a_fc2 = h_fc1 @ W_fc2 + b_fc2
            y_pred = sigmoid(a_fc2)
            
            # Binary Cross Entropy Loss
            loss = -np.mean(by * np.log(y_pred + 1e-15) + (1 - by) * np.log(1 - y_pred + 1e-15))
            running_loss_train += loss * len(bx)
            
            preds = (y_pred > 0.5).astype(int)
            correct_train += np.sum(preds == by)
            total_train += len(bx)
            
            # --- Backward Pass ---
            dy_pred = (y_pred - by) / len(bx)
            
            dW_fc2 = h_fc1.T @ dy_pred
            db_fc2 = np.sum(dy_pred, axis=0, keepdims=True)
            
            dh_fc1 = dy_pred @ W_fc2.T
            da_fc1 = dh_fc1 * (a_fc1 > 0)
            
            dW_fc1 = h_cat_dropped.T @ da_fc1
            db_fc1 = np.sum(da_fc1, axis=0, keepdims=True)
            
            dh_cat_dropped = da_fc1 @ W_fc1.T
            dh_cat = dh_cat_dropped * mask
            
            dh_f_last = dh_cat[:, :hidden_size]
            dh_b_last = dh_cat[:, hidden_size:]
            
            dx_emb_f, dW_f, dU_f, db_f = lstm_f.backward(bx_emb, dh_f_last, states_f)
            dx_emb_b_rev, dW_b, dU_b, db_b = lstm_b.backward(bx_emb_rev, dh_b_last, states_b)
            
            # Embedding gradients
            dE = np.zeros_like(E)
            for i in range(len(bx)):
                for t in range(max_length):
                    dE[bx[i, t]] += dx_emb_f[i, t]
                    dE[bx_rev[i, t]] += dx_emb_b_rev[i, t]
            dE[0] = 0
            dE[1] = 0
                    
            grads = {
                'E': dE,
                'W_f': dW_f, 'U_f': dU_f, 'b_f': db_f,
                'W_b': dW_b, 'U_b': dU_b, 'b_b': db_b,
                'W_fc1': dW_fc1, 'b_fc1': db_fc1,
                'W_fc2': dW_fc2, 'b_fc2': db_fc2
            }
            
            # Optimizer step
            optimizer.step(params, grads)
            E[0] = 0
            E[1] = 0
            
            # Synchronize model parameters in place
            lstm_f.W = params['W_f']
            lstm_f.U = params['U_f']
            lstm_f.b = params['b_f']
            lstm_b.W = params['W_b']
            lstm_b.U = params['U_b']
            lstm_b.b = params['b_b']
            W_fc1 = params['W_fc1']
            b_fc1 = params['b_fc1']
            W_fc2 = params['W_fc2']
            b_fc2 = params['b_fc2']

        epoch_train_loss = running_loss_train / total_train
        epoch_train_acc = correct_train / total_train
        
        # --- Validation Phase ---
        correct_val = 0
        total_val = 0
        running_loss_val = 0.0
        
        for start in range(0, len(X_val), batch_size):
            bx = X_val[start:start+batch_size]
            bx_rev = X_val_rev[start:start+batch_size]
            by = y_val[start:start+batch_size].reshape(-1, 1)
            
            bx_emb = E[bx]
            bx_emb_rev = E[bx_rev]
            
            h_f, _, _ = lstm_f.forward(bx_emb)
            h_b, _, _ = lstm_b.forward(bx_emb_rev)
            
            h_f_last = h_f[:, -1, :]
            h_b_last = h_b[:, -1, :]
            h_cat = np.hstack((h_f_last, h_b_last))
            
            a_fc1 = h_cat @ W_fc1 + b_fc1
            h_fc1 = np.maximum(0, a_fc1)
            
            a_fc2 = h_fc1 @ W_fc2 + b_fc2
            y_pred = sigmoid(a_fc2)
            
            loss = -np.mean(by * np.log(y_pred + 1e-15) + (1 - by) * np.log(1 - y_pred + 1e-15))
            running_loss_val += loss * len(bx)
            
            preds = (y_pred > 0.5).astype(int)
            correct_val += np.sum(preds == by)
            total_val += len(bx)
            
        epoch_val_loss = running_loss_val / total_val
        epoch_val_acc = correct_val / total_val
        
        train_losses.append(epoch_train_loss)
        train_accuracies.append(epoch_train_acc)
        val_losses.append(epoch_val_loss)
        val_accuracies.append(epoch_val_acc)
        
        print(f"Epoch {epoch}/{epochs}: "
              f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc*100:.2f}% | "
              f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc*100:.2f}%")
        
        # Check early stopping
        early_stopping(epoch_val_loss, params)
        if early_stopping.early_stop:
            print("Early stopping triggered. Restoring best weights...")
            params = early_stopping.best_state
            # Synchronize weights
            E = params['E']
            lstm_f.W = params['W_f']
            lstm_f.U = params['U_f']
            lstm_f.b = params['b_f']
            lstm_b.W = params['W_b']
            lstm_b.U = params['U_b']
            lstm_b.b = params['b_b']
            W_fc1 = params['W_fc1']
            b_fc1 = params['b_fc1']
            W_fc2 = params['W_fc2']
            b_fc2 = params['b_fc2']
            break

    # Save final parameters
    model_save_dict = {
        'vocab_size': vocab_size,
        'embedding_dim': embedding_dim,
        'hidden_size': hidden_size,
        'dense_units': dense_units,
        'max_length': max_length,
        'weights': params
    }
    
    model_path = os.path.join("model", "trained_model.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(model_save_dict, f)
    print(f"\nSaved trained pure-NumPy BiLSTM model parameters to {model_path}")

    print("\n==================================================")
    print("EVALUATION & PLOTTING")
    print("==================================================")

    # Evaluate on test set
    test_preds_list = []
    test_probs_list = []
    
    for start in range(0, len(X_test), batch_size):
        bx = X_test[start:start+batch_size]
        bx_rev = X_test_rev[start:start+batch_size]
        
        bx_emb = E[bx]
        bx_emb_rev = E[bx_rev]
        
        h_f, _, _ = lstm_f.forward(bx_emb)
        h_b, _, _ = lstm_b.forward(bx_emb_rev)
        
        h_f_last = h_f[:, -1, :]
        h_b_last = h_b[:, -1, :]
        h_cat = np.hstack((h_f_last, h_b_last))
        
        a_fc1 = h_cat @ W_fc1 + b_fc1
        h_fc1 = np.maximum(0, a_fc1)
        
        a_fc2 = h_fc1 @ W_fc2 + b_fc2
        y_pred = sigmoid(a_fc2)
        
        test_probs_list.extend(y_pred.flatten())
        test_preds_list.extend((y_pred > 0.5).astype(int).flatten())
        
    y_pred_probs = np.array(test_probs_list)
    y_pred = np.array(test_preds_list)
    y_true = y_test

    # Calculate metrics
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    conf_mat = confusion_matrix(y_true, y_pred)

    print("\n--- Test Set Performance ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\n--- Classification Report ---")
    print(classification_report(y_true, y_pred, target_names=["AI & Tech", "Entertainment"]))

    print("--- Confusion Matrix ---")
    print(conf_mat)

    # Generate and save plots
    os.makedirs(os.path.join("model", "plots"), exist_ok=True)

    # 1. Accuracy vs Epochs
    plt.figure(figsize=(6, 4))
    plt.plot(train_accuracies, label='Training Accuracy', color='#000666', linewidth=2)
    plt.plot(val_accuracies, label='Validation Accuracy', color='#cfe6f2', linestyle='--', linewidth=2)
    plt.title('Model Accuracy vs Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join("model", "plots", "accuracy_curve.png"), dpi=150)
    plt.close()

    # 2. Loss vs Epochs
    plt.figure(figsize=(6, 4))
    plt.plot(train_losses, label='Training Loss', color='#ba1a1a', linewidth=2)
    plt.plot(val_losses, label='Validation Loss', color='#ffdbd0', linestyle='--', linewidth=2)
    plt.title('Model Loss vs Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join("model", "plots", "loss_curve.png"), dpi=150)
    plt.close()

    # 3. Confusion Matrix
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        conf_mat, annot=True, fmt='d', cmap='Blues',
        xticklabels=["AI & Tech", "Entertainment"],
        yticklabels=["AI & Tech", "Entertainment"],
        cbar=False,
        annot_kws={"size": 14, "weight": "bold"}
    )
    plt.title('Confusion Matrix')
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    plt.tight_layout()
    plt.savefig(os.path.join("model", "plots", "confusion_matrix.png"), dpi=150)
    plt.close()

    # Save metrics summary
    meta_path = os.path.join("model", "metrics.pkl")
    metrics_dict = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": conf_mat.tolist(),
        "history": {
            "accuracy": train_accuracies,
            "val_accuracy": val_accuracies,
            "loss": train_losses,
            "val_loss": val_losses
        }
    }
    with open(meta_path, 'wb') as f:
        pickle.dump(metrics_dict, f)
    print(f"\nSaved metrics summary to {meta_path}")
    print("All plots saved in model/plots/")

if __name__ == '__main__':
    main()
