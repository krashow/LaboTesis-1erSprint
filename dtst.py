from datasets import load_dataset

dataset = load_dataset("imdb")

train_texts = dataset["train"]["text"][:1000]
train_labels = dataset["train"]["label"][:1000]
test_texts = dataset["test"]["text"][:1000]
test_labels = dataset["test"]["label"][:1000]

print("Dataset cargado y reducido para pruebas")
