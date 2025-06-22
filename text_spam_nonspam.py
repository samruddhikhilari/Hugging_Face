from transformers import pipeline

text_classification = pipeline( "text-classification" , model="philschmid/distilbert-base-multilingual-cased-sentiment")

text = [
    "To authenticate with the Hugging Face Hub,",
    "Device set to use cpu positive cELebration lotterly",
    "winnning"
]

data = {
    "positive" : "NOT SPAM",
    "neutral"  : "SPAM",
    "negative" : "SPAM"
}

array = text_classification(text)
# output[0]["label"]
for each in array:
  res = data[each["label"]]
  print(res)
