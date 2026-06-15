import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch


def initialize_sentiment_analyzer():
    """Loads FinBERT pipeline from Hugging Face."""
    model_name = "ProsusAI/finbert"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)

    # Use GPU acceleration if system hardware supports it
    device = 0 if torch.cuda.is_available() else -1

    # CHANGE THIS LINE FROM "sentiment" TO "text-classification"
    return pipeline(
        "text-classification", model=model, tokenizer=tokenizer, device=device
    )


def calculate_sentiment_scores(news_df: pd.DataFrame, nlp_pipeline) -> pd.DataFrame:
    """Passes news text batches through FinBERT to calculate structural alpha signal."""
    print("Running news sentiment inference via FinBERT...")
    headlines = news_df["headline"].tolist()

    # Run bulk inference for faster compute
    results = nlp_pipeline(headlines, batch_size=32)

    scores = []
    for res in results:
        label = res["label"]
        score = res["score"]
        # Convert classification flags directly into numeric trading scalar metrics
        if label == "positive":
            scores.append(score)
        elif label == "negative":
            scores.append(-score)
        else:
            scores.append(0.0)

    news_df["sentiment_score"] = scores
    return news_df
