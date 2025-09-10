import argparse
import os
import torch
from transformers import Trainer, TrainingArguments
from dataset import load_and_preprocess_dataset, preprocess_function, QADataCollator
from models import configure_lora_model
from utils import get_latest_checkpoint, generate_answer, evaluate_model, save_results, plot_loss_curves

def main(args):
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Step 1: Load and preprocess dataset
    train_ds, eval_ds, vali_ds, tokenizer = load_and_preprocess_dataset(args.data_dir)

    # Step 2: Experiment configurations
    lora_ranks = [8, 32]
    learning_rates = [1e-4, 5e-4]
    target_modules_list = [["c_attn"], ["c_attn", "c_fc"]]
    num_epochs = args.epochs
    model_name = "gpt2"

    results = []
    for r in lora_ranks:
        for lr in learning_rates:
            for target_modules in target_modules_list:
                experiment_name = f"r{r}_lr{lr}_modules{'_'.join(target_modules)}"
                exp_output_dir = os.path.join(args.output_dir, experiment_name)
                exp_results_dir = os.path.join(args.results_dir, experiment_name)
                os.makedirs(exp_output_dir, exist_ok=True)
                os.makedirs(exp_results_dir, exist_ok=True)

                if not args.infer:
                    # Step 3: Configure model with LoRA
                    model = configure_lora_model(model_name, tokenizer, r, target_modules)
                    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                    exp_results = {"r": r, "lr": lr, "modules": target_modules, "trainable_params": total_params}

                    # Step 4: Train model
                    checkpoint_path = get_latest_checkpoint(exp_output_dir)
                    training_args = TrainingArguments(
                        output_dir=exp_output_dir,
                        per_device_train_batch_size=args.batch_size,
                        per_device_eval_batch_size=args.batch_size,
                        learning_rate=lr,
                        num_train_epochs=num_epochs,
                        logging_dir=os.path.join(exp_results_dir, "logs"),
                        logging_steps=50,
                        eval_strategy="epoch",
                        save_strategy="epoch",
                        save_total_limit=2,
                        load_best_model_at_end=True,
                        fp16=torch.cuda.is_available(),
                        report_to="none",
                        push_to_hub=False,
                        label_names=["labels"]
                    )

                    tok_train_ds = train_ds.map(preprocess_function, batched=True, remove_columns=train_ds.column_names)
                    tok_eval_ds = eval_ds.map(preprocess_function, batched=True, remove_columns=eval_ds.column_names)
                    collator = QADataCollator(tokenizer)
                    trainer = Trainer(
                        model=model,
                        args=training_args,
                        train_dataset=tok_train_ds,
                        eval_dataset=tok_eval_ds,
                        data_collator=collator
                    )
                    train_output = trainer.train(resume_from_checkpoint=checkpoint_path)
                    trainer.save_model(exp_output_dir)
                    tokenizer.save_pretrained(exp_output_dir)
                    plot_loss_curves(trainer, exp_results_dir, experiment_name)
                    save_results(exp_results, exp_results_dir, train_output.metrics)
                    results.append(exp_results)

                # Step 5: Inference and evaluation
                model = configure_lora_model(model_name, tokenizer, r, target_modules, exp_output_dir)
                decoding_strategies = [
                    {"name": "greedy", "do_sample": False},
                    {"name": "top_k_50", "do_sample": True, "top_k": 50},
                    {"name": "nucleus_0.9", "do_sample": True, "top_p": 0.9}
                ]
                evaluate_model(model, tokenizer, vali_ds, decoding_strategies, exp_results, exp_results_dir, experiment_name)
                del model
                torch.cuda.empty_cache()

    # Step 6: Baseline evaluation
    baseline_model = configure_lora_model(model_name, tokenizer, None, None, baseline=True)
    evaluate_model(baseline_model, tokenizer, vali_ds, [{"name": "greedy", "do_sample": False}], {}, args.results_dir, "baseline")
    del baseline_model
    torch.cuda.empty_cache()

    # Step 7: Visualization and analysis
    save_results(results, args.results_dir, None, filename="all_results.json")
    plot_param_vs_f1(results, args.results_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LoRA Fine-Tuning Experiments on GPT-2 with SQuAD")
    parser.add_argument('--data_dir', type=str, default='./data/squad_dataset', help='Path to SQuAD dataset')
    parser.add_argument('--output_dir', type=str, default='./data/lora_experiments', help='Path to save checkpoints')
    parser.add_argument('--results_dir', type=str, default='./results', help='Path to save results')
    parser.add_argument('--context', type=str, default=None, help='Context for inference')
    parser.add_argument('--question', type=str, default=None, help='Question for inference')
    parser.add_argument('--model_path', type=str, default=None, help='Path to fine-tuned model for inference')
    parser.add_argument('--epochs', type=int, default=5, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size for training/evaluation')
    parser.add_argument('--infer', action='store_true', help='Run inference only')
    args = parser.parse_args()
    main(args)