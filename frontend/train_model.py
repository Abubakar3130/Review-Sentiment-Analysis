import pandas as pd
from datasets import Dataset
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import Trainer, TrainingArguments
import emoji
import os
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import pipeline
import warnings

# Suppress unnecessary warnings globally
warnings.filterwarnings("ignore")

# Step 1: Load the Excel file
file_path = "./review-details.xlsx"  # Update the path to your local file
if not os.path.exists(file_path):
    raise FileNotFoundError(f"File not found: {file_path}")

df = pd.read_excel(file_path)

# Step 2: Rename columns to match your file structure
df = df.rename(columns={"review_text": "text", "review_rating": "rating", "review_title": "title"})  # Adjust column names if needed

# Step 3: Create a new sentiment label column based on the review rating
def get_sentiment(rating):
    if rating >= 4:
        return 1  # Positive
    elif rating <= 2:
        return 0  # Negative
    else:
        return 2  # Neutral

df['label'] = df['rating'].apply(get_sentiment)

# Step 4: Combine review text and title for better context
df['text'] = df['title'].fillna('') + " " + df['text']

# Convert emojis to words (optional)
def emoji_to_text(text):
    return emoji.demojize(text)

df['text'] = df['text'].apply(emoji_to_text)

# Keep only necessary columns
df = df[["text", "label"]]

# Ensure text column is of string type
df["text"] = df["text"].astype(str)

# Step 5: Convert to Hugging Face Dataset format
dataset = Dataset.from_pandas(df)

# Split into train and test sets (80% training, 20% test)
train_test_split = dataset.train_test_split(test_size=0.2)
train_data = train_test_split['train']
test_data = train_test_split['test']

# Step 6: Load the tokenizer and model
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=3)  # 3 labels: positive, negative, neutral

# Step 7: Tokenize function
def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True)

# Apply tokenization
train_data = train_data.map(tokenize_function, batched=True)
test_data = test_data.map(tokenize_function, batched=True)

# Set format for PyTorch Trainer
train_data.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
test_data.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

# Step 8: Define training arguments
training_args = TrainingArguments(
    output_dir="./bert_sentiment_model",  # Save model and results in local directory
    num_train_epochs=5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    evaluation_strategy="epoch",
    logging_dir="./logs",  # Save logs locally
    fp16=True,  # Enable mixed precision for faster training on compatible GPUs
    save_strategy="epoch",  # Save model checkpoints every epoch
    save_total_limit=2  # Limit the number of saved checkpoints
)

# Step 9: Custom evaluation metrics
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = logits.argmax(axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="weighted")
    acc = accuracy_score(labels, predictions)
    return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}

# Define the Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=test_data,
    compute_metrics=compute_metrics
)

# Step 10: Train the model
trainer.train()

# Step 11: Evaluate the model
results = trainer.evaluate()
print("Evaluation results:", results)

# Step 12: Sentiment analysis pipeline
def analyze_review(user_review):
    """
    Analyzes the sentiment of a user-entered review using the trained BERT model.

    Args:
        user_review (str): The review text to analyze.

    Returns:
        str: The predicted sentiment ("Positive", "Negative", "Neutral").
    """
    # Load the trained model and tokenizer
    model_path = "./bert_sentiment_model"  # Path where the trained model is saved
    sentiment_pipeline = pipeline("text-classification", model=model_path, tokenizer=model_path)

    # Make prediction
    result = sentiment_pipeline(user_review)[0]

    # Map label to sentiment
    label_to_sentiment = {
        "LABEL_0": "Negative",
        "LABEL_1": "Positive",
        "LABEL_2": "Neutral"
    }

    predicted_sentiment = label_to_sentiment.get(result["label"], "Unknown")

    # Confidence feedback
    confidence_level = (
        "High" if result["score"] > 0.8 else
        "Moderate" if result["score"] > 0.5 else
        "Low"
    )

    return f"Sentiment: {predicted_sentiment} (Confidence: {confidence_level} - {result['score']:.2f})"

# Example usage
if __name__ == "__main__":
    user_review = input("Enter your review: ")
    print(analyze_review(user_review))
