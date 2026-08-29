"""
Standalone prediction CLI for Trending Topic Classifier using pure NumPy.
Usage:
    python predict.py "Google introduces new generative AI tool"
"""

import os
import sys
import re
import pickle
import numpy as np

# Text cleaning helper (must match train.py)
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

# Simple tokenizer class (must match train.py)
class SimpleTokenizer:
    def __init__(self, vocab_size=5000, oov_token="<OOV>"):
        self.vocab_size = vocab_size
        self.oov_token = oov_token
        self.word_index = {}
        self.index_word = {}
        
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
            # Pre-padding
            seq = [0] * (max_length - len(seq)) + seq
        else:
            seq = seq[:max_length]
        padded.append(seq)
    return np.array(padded)

# Sigmoid and Tanh activations
def sigmoid(x):
    x = np.clip(x, -50, 50)
    return 1 / (1 + np.exp(-x))

class NumPyLSTM:
    def __init__(self, input_dim, hidden_size):
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.W = None
        self.U = None
        self.b = None
        
    def load_weights(self, W, U, b):
        self.W = W
        self.U = U
        self.b = b
        
    def forward(self, X):
        batch_size, seq_len, _ = X.shape
        h = np.zeros((batch_size, seq_len, self.hidden_size))
        c = np.zeros((batch_size, seq_len, self.hidden_size))
        
        h_prev = np.zeros((batch_size, self.hidden_size))
        c_prev = np.zeros((batch_size, self.hidden_size))
        
        for t in range(seq_len):
            x_t = X[:, t, :]
            a = x_t @ self.W + h_prev @ self.U + self.b
            
            f = sigmoid(a[:, 0:self.hidden_size])
            i = sigmoid(a[:, self.hidden_size:2*self.hidden_size])
            c_tilde = np.tanh(a[:, 2*self.hidden_size:3*self.hidden_size])
            o = sigmoid(a[:, 3*self.hidden_size:4*self.hidden_size])
            
            c_t = f * c_prev + i * c_tilde
            h_t = o * np.tanh(c_t)
            
            h[:, t, :] = h_t
            c[:, t, :] = c_t
            
            h_prev = h_t
            c_prev = c_t
            
        return h, c

def predict(text_input, model_dir="model"):
    # Load tokenizer
    tokenizer_path = os.path.join(model_dir, "tokenizer.pkl")
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError(f"Tokenizer not found at {tokenizer_path}. Please run train.py first.")
    with open(tokenizer_path, 'rb') as f:
        tokenizer = pickle.load(f)

    # Load model
    model_path = os.path.join(model_dir, "trained_model.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model parameters not found at {model_path}. Please run train.py first.")
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)

    # Extract configuration and weights
    embedding_dim = model_data['embedding_dim']
    hidden_size = model_data['hidden_size']
    dense_units = model_data['dense_units']
    max_length = model_data['max_length']
    weights = model_data['weights']

    # Preprocess text input
    cleaned = clean_text(text_input)
    seq = tokenizer.texts_to_sequences([cleaned])
    
    # Pad sequence (pre-padding)
    padded = pad_sequences(seq, max_length=max_length)
    
    # Reverse sequence for backward LSTM
    seq_rev = [s[::-1] for s in seq]
    padded_rev = pad_sequences(seq_rev, max_length=max_length)

    # Reconstruct network forward pass
    E = weights['E']
    bx_emb = E[padded]
    bx_emb_rev = E[padded_rev]

    # Forward through LSTMs
    lstm_f = NumPyLSTM(embedding_dim, hidden_size)
    lstm_f.load_weights(weights['W_f'], weights['U_f'], weights['b_f'])
    
    lstm_b = NumPyLSTM(embedding_dim, hidden_size)
    lstm_b.load_weights(weights['W_b'], weights['U_b'], weights['b_b'])

    h_f, _ = lstm_f.forward(bx_emb)
    h_b, _ = lstm_b.forward(bx_emb_rev)

    # Concatenate final states
    h_f_last = h_f[:, -1, :]
    h_b_last = h_b[:, -1, :]
    h_cat = np.hstack((h_f_last, h_b_last))

    # Dense 1 (ReLU)
    W_fc1 = weights['W_fc1']
    b_fc1 = weights['b_fc1']
    a_fc1 = h_cat @ W_fc1 + b_fc1
    h_fc1 = np.maximum(0, a_fc1)

    # Dense 2 (Sigmoid)
    W_fc2 = weights['W_fc2']
    b_fc2 = weights['b_fc2']
    a_fc2 = h_fc1 @ W_fc2 + b_fc2
    prob = sigmoid(a_fc2)[0, 0]

    # Convert label to class and confidence score
    # label_map: ai_and_tech -> 0, entertainment -> 1
    if prob >= 0.5:
        category = "Entertainment"
        confidence = prob
    else:
        category = "AI & Tech"
        confidence = 1 - prob

    return category, confidence

if __name__ == '__main__':
    # Retrieve arguments if run as CLI
    if len(sys.argv) < 2:
        print("Usage: python predict.py \"<headline and short text>\"")
        sys.exit(1)
        
    text_to_test = sys.argv[1]
    print(f"\nAnalyzing text: \"{text_to_test}\"")
    
    try:
        cat, conf = predict(text_to_test)
        print("--------------------------------------------------")
        print(f"Prediction: {cat}")
        print(f"Confidence: {conf * 100:.2f}%")
        print("--------------------------------------------------")
    except Exception as e:
        print(f"Error during prediction: {e}")
