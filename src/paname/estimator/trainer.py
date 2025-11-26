# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from abc import ABC, abstractmethod

from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments


class ModelTrainer(ABC):
    @abstractmethod
    def train(self, model, dataset):
        raise NotImplementedError


class Finetuner(ABC):
    @abstractmethod
    def finetune(self, model, tokenizer, dataset):
        raise NotImplementedError


class DefaultHuggingfaceFinetuner(Finetuner):
    """
    Huggingface default finetuning.
    """

    def __init__(self, training_args: TrainingArguments):
        self.training_args = training_args

    def finetune(self, model, tokenizer, dataset):
        data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

        trainer = Trainer(
            model=model,
            args=self.training_args,
            train_dataset=dataset,
            data_collator=data_collator,
        )

        trainer.train()
