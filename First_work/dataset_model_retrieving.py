from datasets import load_dataset

df = load_dataset("imdb")
df
from transformers import AutoModel , AutoTokenizer

model_name = "bert-base-uncased"
model = AutoModel.from_pretrained(model_name)
token = AutoTokenizer.from_pretrained(model_name)

input = token("hello , samruddhi khilari is here", return_tensors = "pt")
output = model(**input)
print(output.last_hidden_state.shape)