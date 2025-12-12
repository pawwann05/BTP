# ⭐ **Transformer-Based SMS & Email Spam Detection System**

## 📌 **Overview**

This project implements a **state-of-the-art spam classification system** using **Transformers (DistilBERT)**.
It is trained primarily on the **UCI SMSSpamCollection dataset** with optional support for Enron Email Spam and other custom datasets.

Unlike traditional TF-IDF + Naive Bayes approaches, this model uses a modern deep-learning text encoder capable of understanding:

- semantic meaning
- paraphrasing
- obfuscation (e.g., “fr33”, “0ffer”, “cl!ck”)
- intent
- long-range word dependencies

The final model achieves **high accuracy, precision, recall, and F1-score**, and includes:

- Full training pipeline (HuggingFace Trainer)
- Confusion matrix + ROC curve
- Hard-negative mining
- Checkpoint resume
- Gradio UI for real-time spam detection

---

## 📂 **Dataset**

### **1. SMSSpamCollection (Primary Dataset)**

This is the most widely used SMS spam dataset.

🔗 **Download link:**
[https://archive.ics.uci.edu/dataset/228/sms+spam+collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

The dataset contains **5,574 SMS messages**, each labeled as:

- **ham** → legitimate
- **spam** → unsolicited marketing / fraud

Format inside the dataset file:

```
spam   Congratulations! You’ve won a free ticket!
ham    Hey, are we still meeting tonight?
```

---

### **2. Optional Additional Datasets**

You can merge these to make the model more robust:

#### 📌 **Enron Email Dataset**

A massive collection of real emails.

Kaggle mirror:
[https://www.kaggle.com/datasets/wcukierski/enron-email-dataset](https://www.kaggle.com/datasets/wcukierski/enron-email-dataset)

#### 📌 **SpamAssassin Public Corpus**

Raw email spam & ham.
[https://spamassassin.apache.org/old/publiccorpus/](https://spamassassin.apache.org/old/publiccorpus/)

#### 📌 **Ling-Spam Corpus**

A linguistics mailing list with spam labels.
[http://csmining.org/index.php/ling-spam-datasets.html](http://csmining.org/index.php/ling-spam-datasets.html)

Merging multiple sources significantly improves robustness.

---

## ⚙️ **Model Architecture**

The core model is:

### **DistilBERT (Uncased, Base Model)**

- 6-layer transformer
- 66M parameters
- 40% smaller than BERT
- 60% faster
- Nearly identical accuracy

On top of that, a classification head is trained to predict:

- **0 → ham**
- **1 → spam**

---

## 🚀 **Features**

### ✔️ Transformer-based text encoder

Understands message semantics far beyond keyword frequency.

### ✔️ Support for multiple datasets

Place any dataset in `/content/extra_datasets/` and the pipeline merges them.

### ✔️ Auto-resume training

If Colab disconnects, training restarts from latest checkpoint.

### ✔️ Model metrics during training

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

### ✔️ Visualizations

- Training loss curve
- Confusion matrix
- ROC curve

### ✔️ Hard-negative mining

The system identifies messages it misclassified, saving them for future training loops.

### ✔️ Gradio Web UI

Allows real-time spam prediction, suitable for deployment.

---

## 🧠 **Project Structure**

```
├── data/
│   ├── SMSSpamCollection
│   ├── (optional datasets)
│
├── notebooks/
│   └── spam_detection.ipynb
│
├── models/
│   └── saved_model/  (auto-saved in Google Drive)
│
├── app/
│   └── gradio_app.py
│
└── README.md
```

---

## 🔧 **Installation**

Inside Google Colab, run:

```bash
!pip install transformers datasets sentencepiece gradio
```

---

## 📥 **How to Load the Dataset in Colab**

Upload the SMS Spam file:

```
/content/SMSSpamCollection
```

Load it:

```python
df = pd.read_csv("/content/SMSSpamCollection", sep="\t", header=None, names=["label", "text"])
df['label'] = df['label'].map({'ham':0, 'spam':1})
```

---

## 🧪 **Training the Model**

We fine-tune DistilBERT using HuggingFace Trainer:

```python
from transformers import Trainer, TrainingArguments

training_args = TrainingArguments(
    output_dir="/content/drive/MyDrive/sms_spam_model_all/",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    num_train_epochs=4,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    load_best_model_at_end=True,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tokenized,
    eval_dataset=test_tokenized,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics
)

trainer.train()
```

---

## 📊 **Evaluation**

The pipeline automatically computes:

- **Accuracy**
- **Precision**
- **Recall**
- **F1 Score**
- **ROC-AUC**
- **Confusion Matrix**

Example:

```python
trainer.evaluate()
```

Confusion matrix:

```
[[965   4]
 [ 12 144]]
```

---

## 🔍 **Hard Negative Mining**

False Negatives (spam predicted as ham):

```python
fn = pred_df[(pred_df.true_label==1) & (pred_df.pred_label==0)]
fn.to_csv("false_negatives.csv", index=False)
```

This allows you to gather difficult samples and re-train.

---

## 🧪 **Inference (Predicting Spam)**

```python
def predict(text):
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    logits = model(**inputs).logits
    label = logits.argmax(dim=1).item()
    return "spam" if label==1 else "ham"

predict("Congratulations! You've won a lottery!")
```

---

## 🌐 **Gradio Web App (Live Spam Detection UI)**

```python
import gradio as gr

def classify_message(message):
    return predict(message)

gr.Interface(fn=classify_message, inputs="text", outputs="text",
             title="Spam Detector").launch()
```

---

## 📈 **Performance Summary**

On SMSSpamCollection, DistilBERT typically achieves:

| Metric    | Score  |
| --------- | ------ |
| Accuracy  | 97–99% |
| Precision | 96–99% |
| Recall    | 94–98% |
| F1 Score  | 95–98% |
| ROC-AUC   | ~0.99  |

This beats most classical ML methods by a huge margin.

---

## 🔮 **Future Improvements**

- Add URL reputation scoring
- Add sender header analysis (for email datasets)
- Train on multilingual spam datasets
- Add adversarial robustness
- Deploy using FastAPI
- Convert model to ONNX for mobile inference

---
