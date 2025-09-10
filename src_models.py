import torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType

def configure_lora_model(model_name, tokenizer, r=None, target_modules=None, checkpoint_dir=None, baseline=False):
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.resize_token_embeddings(len(tokenizer))
    
    if not baseline and r and target_modules:
        for param in model.parameters():
            param.requires_grad = False
        lora_config = LoraConfig(
            r=r,
            lora_alpha=16,
            target_modules=target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        model = get_peft_model(model, lora_config)
        if checkpoint_dir:
            model = PeftModel.from_pretrained(model, checkpoint_dir)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return model