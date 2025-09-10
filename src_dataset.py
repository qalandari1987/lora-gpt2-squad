import os
from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer

def load_and_preprocess_dataset(data_dir):
    dataset_path = os.path.join(data_dir)
    os.makedirs(dataset_path, exist_ok=True)
    dataset_path_normalized = f"file://{os.path.abspath(dataset_path)}"

    if not os.path.exists(dataset_path) or not os.listdir(dataset_path):
        print("Downloading SQuAD dataset...")
        raw_dataset = load_dataset("squad")
        raw_dataset.save_to_disk(dataset_path)
    else:
        print(f"Loading dataset from {dataset_path_normalized}")
        raw_dataset = load_from_disk(dataset_path_normalized)

    vali_ds = raw_dataset["validation"].select(range(50))
    split_ds = raw_dataset["train"].train_test_split(test_size=0.1, seed=42)
    train_ds = split_ds["train"].shuffle(seed=42).select(range(2000))
    eval_ds = split_ds["test"].select(range(200))

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    return train_ds, eval_ds, vali_ds, tokenizer

def preprocess_function(examples):
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    inputs = []
    for context, question, answers in zip(examples['context'], examples['question'], examples['answers']):
        answer_text = answers['text'][0] if answers['text'] else "<no_answer>"
        prompt = f"Context: {context}\nQuestion: {question}\nAnswer: "
        full_text = prompt + answer_text + tokenizer.eos_token
        inputs.append(full_text)

    tokenized = tokenizer(inputs, padding=False, truncation=True, max_length=512)
    labels = []
    for i, input_ids in enumerate(tokenized['input_ids']):
        prompt_len = len(tokenizer(inputs[i].split("Answer:")[0] + "Answer: ", truncation=True)['input_ids'])
        if prompt_len >= len(input_ids):
            label_ids = [-100] * len(input_ids)
        else:
            label_ids = input_ids.copy()
            label_ids[:prompt_len] = [-100] * prompt_len
        labels.append(label_ids)
    tokenized['labels'] = labels
    return tokenized

class QADataCollator:
    def __init__(self, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, features):
        input_ids = [f['input_ids'] for f in features]
        attention_mask = [f['attention_mask'] for f in features]
        labels = [f['labels'] for f in features]

        batch = self.tokenizer.pad(
            {"input_ids": input_ids, "attention_mask": attention_mask},
            padding=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        max_len = batch['input_ids'].shape[1]
        padded_labels = [l + [-100] * (max_len - len(l)) for l in labels]
        batch['labels'] = torch.tensor(padded_labels, dtype=torch.long)
        return batch