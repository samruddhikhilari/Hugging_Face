# !pip install transformers
# !pip install torch

from transformers import pipeline
sentiment_analyzer_model = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

texts = [
    "i am trying the hugging first for really a first time",
    "i love been to say nothing"
]
output = sentiment_analyzer_model(texts)

for each in output:
  print(each)
