import argparse
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# 1. Parse arguments
parser = argparse.ArgumentParser(description="Push emotion model to HuggingFace Hub")
parser.add_argument(
    "--repo_id",
    type=str,
    required=True,
    help="HuggingFace Hub repo ID, e.g. 'your-username/emotion-roberta'",
)
parser.add_argument(
    "--model_dir",
    type=str,
    default="./emotion-model",
    help="Local directory containing the saved model (default: ./emotion-model)",
)
args = parser.parse_args()

# 2. Load the saved model and tokenizer
print(f"Loading model from {args.model_dir}...")
model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
tokenizer = AutoTokenizer.from_pretrained(args.model_dir)

# 3. Create a model card
MODEL_CARD = """---
language: en
license: mit
library_name: transformers
tags:
  - emotion
  - text-classification
  - roberta
datasets:
  - dair-ai/emotion
metrics:
  - accuracy
  - f1
pipeline_tag: text-classification
---

# Emotion Text Classifier (RoBERTa)

A fine-tuned `roberta-base` model for classifying text into 6 emotions:
**sadness, joy, love, anger, fear, surprise**.

## Training Details

- **Base model:** `roberta-base`
- **Dataset:** [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) (20k train / 2k val / 2k test)
- **Epochs:** 5
- **Learning rate:** 2e-5
- **Batch size:** 16
- **Weight decay:** 0.01
- **Best model selection:** accuracy on validation set
- **Mixed precision:** fp16 (trained on T4 GPU)

## Results

Update these with your actual results after training:

| Metric | Score |
|--------|-------|
| Test Accuracy | ~93% |
| Weighted F1 | ~93% |

## Usage

```python
from transformers import pipeline

classifier = pipeline("text-classification", model="{repo_id}", top_k=None)

result = classifier("I'm so happy today!")
print(result)
# [[{{'label': 'joy', 'score': 0.98}}, {{'label': 'love', 'score': 0.01}}, ...]]
```

## Labels

| ID | Label |
|----|-------|
| 0 | sadness |
| 1 | joy |
| 2 | love |
| 3 | anger |
| 4 | fear |
| 5 | surprise |
""".replace("{repo_id}", args.repo_id)

# Write model card to the model directory so it gets pushed with the model
model_card_path = f"{args.model_dir}/README.md"
with open(model_card_path, "w") as f:
    f.write(MODEL_CARD)
print("Model card created.")

# 4. Push to Hub
print(f"Pushing model to {args.repo_id}...")
model.push_to_hub(args.repo_id)
tokenizer.push_to_hub(args.repo_id)

# Push the model card separately (ensures it overwrites any auto-generated one)
from huggingface_hub import HfApi
api = HfApi()
api.upload_file(
    path_or_fileobj=model_card_path,
    path_in_repo="README.md",
    repo_id=args.repo_id,
)

print(f"\nDone! Model is live at: https://huggingface.co/{args.repo_id}")
