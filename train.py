import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    classification_report,
)

# 1. Reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# 2. Label mapping — the dair-ai/emotion dataset uses these 6 classes
id2label = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}
label2id = {v: k for k, v in id2label.items()}
NUM_LABELS = len(id2label)

# 3. Load dataset (already split into train / validation / test)
print("Loading dair-ai/emotion dataset...")
dataset = load_dataset("dair-ai/emotion")
print(f"  Train:      {len(dataset['train']):,} examples")
print(f"  Validation: {len(dataset['validation']):,} examples")
print(f"  Test:       {len(dataset['test']):,} examples")

# 4. Load tokenizer & model
MODEL_NAME = "roberta-base"
print(f"\nLoading {MODEL_NAME} tokenizer and model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label=id2label,
    label2id=label2id,
)

# 5. Tokenize the dataset
def tokenize(batch):
    """Tokenize a batch of text examples. Padding is handled by the data collator."""
    return tokenizer(batch["text"], truncation=True, max_length=128)

print("Tokenizing dataset...")
tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])

# 6. Evaluation metrics — accuracy + weighted F1
def compute_metrics(eval_pred):
    """Called by Trainer at the end of each epoch."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="weighted")
    return {"accuracy": acc, "f1": f1}

# 7. Training arguments
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,          # keep the checkpoint with the best accuracy
    metric_for_best_model="accuracy",
    fp16=torch.cuda.is_available(),       # use mixed precision on GPU
    seed=SEED,
    logging_steps=100,
    report_to="none",                     # disable W&B / MLflow logging
)

# 8. Create Trainer and train
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
)

print("\nStarting training...")
trainer.train()

# 9. Evaluate on the test split
print("\n" + "=" * 60)
print("TEST SET EVALUATION")
print("=" * 60)

test_results = trainer.evaluate(tokenized["test"])
print(f"\nOverall Accuracy: {test_results['eval_accuracy']:.4f}")
print(f"Weighted F1:      {test_results['eval_f1']:.4f}")

# Get predictions for detailed metrics
predictions = trainer.predict(tokenized["test"])
preds = np.argmax(predictions.predictions, axis=-1)
labels = predictions.label_ids
label_names = [id2label[i] for i in range(NUM_LABELS)]

# Per-class F1 scores
print("\nPer-class F1 scores:")
print(classification_report(labels, preds, target_names=label_names))

# Confusion matrix with labeled axes
cm = confusion_matrix(labels, preds)
print("Confusion Matrix:")
# Header row
print(f"{'':>12}", end="")
for name in label_names:
    print(f"{name:>10}", end="")
print()
# Data rows
for i, row in enumerate(cm):
    print(f"{label_names[i]:>12}", end="")
    for val in row:
        print(f"{val:>10}", end="")
    print()

# 10. Save model and tokenizer locally
SAVE_DIR = "./emotion-model"
print(f"\nSaving model and tokenizer to {SAVE_DIR}...")
trainer.save_model(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)
print("Done! Model saved.")
