import optuna
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from datasets import load_dataset

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

dataset = load_dataset("imdb")
train_ds = dataset["train"].select(range(200))
eval_ds  = dataset["test"].select(range(50))

def preprocess(example):
    return tokenizer(example["text"], truncation=True, padding="max_length", max_length=128)

train_ds = train_ds.map(preprocess, batched=True)
eval_ds  = eval_ds.map(preprocess, batched=True)
train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
eval_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

def objective(trial):
    lr = trial.suggest_float("learning_rate", 1e-5, 5e-4, log=True)
    batch = trial.suggest_categorical("batch_size", [2, 4, 8])
    epochs = trial.suggest_int("num_train_epochs", 1, 3)

    args = TrainingArguments(
        output_dir=f"results/optuna_trial_{trial.number}",
        learning_rate=lr,
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=batch,
        num_train_epochs=epochs,
        evaluation_strategy="epoch",
        save_strategy="no",
        logging_strategy="epoch",
        disable_tqdm=True
    )

    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds)
    trainer.train()
    eval_results = trainer.evaluate()
    return eval_results.get("eval_loss", float("inf"))

if __name__ == "__main__":
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=3)
    print("Mejores hiperparámetros:", study.best_params)
