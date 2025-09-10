import os
import json
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
from peft import PeftModel
import evaluate
from prettytable import PrettyTable
import torch

def get_latest_checkpoint(output_dir):
    if not os.path.isdir(output_dir):
        return None
    checkpoints = [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")]
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda x: int(x.split("-")[-1]))
    return os.path.join(output_dir, checkpoints[-1])

def generate_answer(model, tokenizer, context, question, max_new_tokens=64, **strategy_params):
    prompt = f"Context: {context}\nQuestion: {question}\nAnswer: "
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    strategy_params.pop("name", None)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
        **strategy_params
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True).split("Answer:")[-1].strip()

def evaluate_model(model, tokenizer, vali_ds, decoding_strategies, exp_results, results_dir, experiment_name):
    squad_metric = evaluate.load("squad")
    for strategy in decoding_strategies:
        predictions, references = [], []
        table = PrettyTable(["#", "Question", "Prediction", "Ground Truth"])
        for idx, ex in enumerate(vali_ds):
            context = ex['context']
            question = ex['question']
            true_ans = ex['answers']['text'][0]
            pred_ans = generate_answer(model, tokenizer, context, question, **strategy)
            predictions.append({'id': ex['id'], 'prediction_text': pred_ans})
            references.append({'id': ex['id'], 'answers': ex['answers']})
            if idx < 5:
                table.add_row([idx+1, question[:40]+"...", pred_ans[:40]+"...", true_ans[:40]+"..."])
        
        metrics = squad_metric.compute(predictions=predictions, references=references)
        exp_results[f"{strategy['name']}_em"] = metrics["exact_match"]
        exp_results[f"{strategy['name']}_f1"] = metrics["f1"]
        
        print(f"\nPredictions for {experiment_name}, strategy: {strategy['name']}")
        print(table)
        with open(os.path.join(results_dir, f"predictions_{strategy['name']}.txt"), "w") as f:
            f.write(str(table))

def save_results(results, results_dir, metrics=None, filename="squad_metrics.json"):
    if metrics:
        with open(os.path.join(results_dir, filename), "w") as f:
            json.dump(metrics, f, indent=4)
    else:
        with open(os.path.join(results_dir, filename), "w") as f:
            json.dump(results, f, indent=4)

def plot_loss_curves(trainer, results_dir, experiment_name):
    training_log = trainer.state.log_history
    train_loss = [x['loss'] for x in training_log if 'loss' in x]
    eval_loss = [x['eval_loss'] for x in training_log if 'eval_loss' in x]
    epochs = list(range(1, len(train_loss) + 1))
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss, label='Train Loss', marker='o')
    plt.plot(epochs[:len(eval_loss)], eval_loss, label='Eval Loss', marker='x')
    plt.title(f'Loss Curves for {experiment_name}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "loss_curve.png"))
    plt.close()

def plot_param_vs_f1(results, results_dir):
    param_counts = [res["trainable_params"] for res in results]
    f1_scores = [res["top_k_50_f1"] for res in results]
    plt.figure(figsize=(10, 6))
    plt.scatter(param_counts, f1_scores, marker='o')
    plt.title('Parameter Count vs F1 Score (Top-K 50)')
    plt.xlabel('Number of Trainable Parameters')
    plt.ylabel('F1 Score (Top-K 50)')
    plt.grid(True)
    plt.savefig(os.path.join(results_dir, "param_vs_f1_top_k_50.png"))
    plt.close()