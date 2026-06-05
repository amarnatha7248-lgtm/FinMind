"""
Fine-tunes a Mistral/LLaMA base model on FinMind instruction data using QLoRA.
"""

import argparse
import yaml
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
import torch


PROMPT_TEMPLATE = (
    "<s>[INST] You are FinMind, a personal AI financial advisor. "
    "Answer based only on the user's financial data provided.\n\n"
    "{instruction} [/INST] {response}</s>"
)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def format_prompt(example: dict) -> dict:
    text = PROMPT_TEMPLATE.format(
        instruction=example["instruction"],
        response=example["response"],
    )
    return {"text": text}


def main(config_path: str) -> None:
    cfg = load_config(config_path)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["base_model"])
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["base_model"],
        load_in_4bit=True,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(**cfg["lora"])
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    dataset = load_dataset("json", data_files={
        "train": cfg["data"]["train_file"],
        "validation": cfg["data"]["val_file"],
    })
    dataset = dataset.map(format_prompt)

    training_args = TrainingArguments(
        output_dir=cfg["model"]["output_dir"],
        num_train_epochs=cfg["training"]["epochs"],
        per_device_train_batch_size=cfg["training"]["batch_size"],
        gradient_accumulation_steps=cfg["training"]["gradient_accumulation_steps"],
        learning_rate=cfg["training"]["learning_rate"],
        fp16=cfg["training"]["fp16"],
        save_steps=cfg["training"]["save_steps"],
        eval_steps=cfg["training"]["eval_steps"],
        logging_steps=cfg["training"]["logging_steps"],
        evaluation_strategy="steps",
        report_to="wandb",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        dataset_text_field="text",
        max_seq_length=cfg["model"]["max_seq_length"],
    )

    trainer.train()
    trainer.save_model(cfg["model"]["output_dir"])
    tokenizer.save_pretrained(cfg["model"]["output_dir"])
    print(f"Model saved to {cfg['model']['output_dir']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    args = parser.parse_args()
    main(args.config)
