# 🖼️ Image Caption Generator

An automatic image captioning system built with Deep Learning using CNN (Xception) for image feature extraction and LSTM for caption generation, trained on the Flickr8k dataset.

---

## 📌 Overview

This project generates descriptive captions for images by combining:
- **Xception CNN** — extracts 2048-dimensional feature vectors from images
- **LSTM Network** — generates captions word by word using the image features and previous words
- **Flickr8k Dataset** — 8,000 images each with 5 human-written captions

---

## 🧠 Model Architecture

```
Image Input (2048,)        Text Input (max_length,)
      |                           |
   Dropout(0.5)             Embedding(256)
      |                           |
   Dense(256, ReLU)          Dropout(0.5)
      |                           |
      └──────── Add() ───────────┘
                  |
             Dense(256, ReLU)
                  |
          Dense(vocab_size, Softmax)
                  |
            Predicted Word
```

---

## 📁 Project Structure

```
image-caption-generator/
│
├── main.py                  # Main training script
├── descriptions.txt         # Cleaned image captions
├── features.p               # Extracted CNN features (pickle)
├── tokenizer.p              # Fitted tokenizer (pickle)
├── model.png                # Model architecture diagram
│
├── models2/                 # Saved model checkpoints
│   ├── model_0.h5
│   ├── model_1.h5
│   └── ...
│
├── Flickr8k_text/           # Dataset text files
│   ├── Flickr8k.token.txt
│   └── Flickr_8k.trainImages.txt
│
└── Flicker8k_Dataset/       # Dataset images
```

---

## ⚙️ Requirements

```bash
pip install tensorflow keras numpy pillow matplotlib tqdm
```

| Library | Purpose |
|---|---|
| TensorFlow / Keras | Model building and training |
| NumPy | Numerical computations |
| Pillow (PIL) | Image loading and resizing |
| Matplotlib | Visualization |
| tqdm | Progress bars |

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/your-username/image-caption-generator.git
cd image-caption-generator
```

### 2. Download the Flickr8k Dataset
Download the dataset from [Kaggle - Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k) and place it as follows:
```
Flickr8k_text/   → text annotation files
Flicker8k_Dataset/ → image files
```

### 3. Update dataset paths in `main.py`
```python
dataset_text = "path/to/Flickr8k_text"
dataset_images = "path/to/Flicker8k_Dataset"
```

### 4. Prepare text data
Uncomment the text preprocessing block in `main.py` to generate `descriptions.txt`.

### 5. Extract image features
Uncomment the feature extraction block in `main.py` to generate `features.p`.  
> ⚠️ This step requires downloading Xception weights and may take a while.

### 6. Train the model
```bash
python main.py
```
Models will be saved in the `models2/` folder after each epoch.

---

## 📊 Training Details

| Parameter | Value |
|---|---|
| Epochs | 10 |
| Batch Size | 32 |
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| CNN Backbone | Xception (pretrained, no top) |
| Feature Size | 2048 |
| Embedding Dim | 256 |
| LSTM Units | 256 |

---

## 📝 Data Preprocessing

- Captions are **lowercased** and **punctuation is removed**
- Words with numbers or length ≤ 1 are filtered out
- Each caption is wrapped with `<start>` and `<end>` tokens
- Sequences are **padded** to uniform length

---

## 💡 How It Works

1. **Feature Extraction**: Each image is resized to 299×299 and passed through Xception to get a 2048-d feature vector
2. **Tokenization**: All captions are tokenized and each word gets a unique integer index
3. **Sequence Generation**: For each caption, input-output pairs are created (partial sequence → next word)
4. **Training**: The model learns to predict the next word given the image features and the partial caption
5. **Inference**: Starting from `<start>`, words are predicted one by one until `<end>` is reached

---

## 📌 Notes

- Make sure `features.p` and `descriptions.txt` exist before running the training loop
- The `tokenizer.p` file is saved automatically during training for use at inference time
- Checkpoint models are saved per epoch in `models2/`

---

## 🙏 Acknowledgements

- [Flickr8k Dataset](https://www.kaggle.com/datasets/adityajn105/flickr8k)
- [Xception - Keras Applications](https://keras.io/api/applications/xception/)
- Inspired by the "Show and Tell" image captioning paper

