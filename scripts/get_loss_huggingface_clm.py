# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from typing import Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "gpt2"

def train_target_model(texts): #TODO this is not a dataloader !!!
    """ 
    See : 
      - https://huggingface.co/learn/llm-course/chapter3/3
      - https://huggingface.co/learn/llm-course/chapter3/4
    """
    
    # Specific to training
    from transformers import TrainingArguments
    from transformers import Trainer
    from transformers import DataCollatorWithPadding
    from datasets import Dataset
    
    # Model
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    
    # Preprocessing
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
    
    def tokenize_function(x):
        result =  tokenizer(x["text"], truncation=True, padding="max_length", max_length=128)
        result["labels"] = result["input_ids"].copy()
        return result
    
    # Build Dataset
    dataset_text_list_of_dict = [{"text": text} for i, text in enumerate(texts)]
    dataset_text = Dataset.from_list(dataset_text_list_of_dict)
    tokenized_datasets = dataset_text.map(tokenize_function, batched=True)
    
    # Train
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    training_args = TrainingArguments("output/test-trainer-huggingface-CLM")
    trainer = Trainer(
        model,
        training_args,
        train_dataset=tokenized_datasets,
        eval_dataset=tokenized_datasets,
        data_collator=data_collator,
        processing_class=tokenizer,
    )
    trainer.train()

    return model
    


#TODO Add example from NLPAttack too ?    
 
class HuggingfaceCLMCustom:
    def __init__(self, model) -> None:
        self.model = model
        
    def get_loss(self, batch: Tuple[np.ndarray]) -> np.ndarray:
        """ General interface : should be as agnostic as possible to be called by attack indifferently.
        
        TODO : alternative is we handle text here, instead of expecting well crafted x,y. But that would imply : 
            - tokenizer / preprossing is repatriated in the model wrapped
            - we loose get_loss overall consistency over all models as tuple of arrays
        """
        
        x, y, attention_mask = batch
        output = self.model(input_ids=x, attention_mask=attention_mask)
        y_hat = output["logits"]
        
        loss_fn = nn.CrossEntropyLoss() 
        #TODO take into account the attention mask (.g. https://huggingface.co/docs/transformers/perplexity)
        losses = [loss_fn(y_hat_sample[:-1,:], y_sample[1:]).detach().item() for y_hat_sample, y_sample in zip(y_hat, y)]
        
        return np.array(losses)


if __name__ == "__main__":
    
    
    
    

    


    
    ########################### USER USE-CASE #############################    
    
    # Text Dataset
    texts = [x * 40 for x in "abcdefghijklmnopqrstuvwxyz"] 

    # Model
    model = train_target_model(texts)
    
    # Preprocessing #TODO was already defined above
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id


    def transform(x): #TODO not homogenous with training loop !!!
        """ 
        TODO this function is specific to fit the expected input of get_loss
        TODO : attention mask is useful, it indicates which tokens not to account for in the loss computation
        """
        preprocessed_samples = tokenizer(x, return_tensors="pt", truncation=True, padding="max_length", max_length=16)
        x_preprocessed = preprocessed_samples["input_ids"]
        y_preprocessed = preprocessed_samples["input_ids"]
        attention_mask = preprocessed_samples["attention_mask"]
        return x_preprocessed, y_preprocessed, attention_mask
    
    ########################### USER DEFINED : Paname Adapters #############################

    # /!\ It assumes HuggingfaceCLMCustom.get_loss(batch) handles batches from the DATALOADER

    # Instanciate Model Wrapper
    custom_wrapped_model = HuggingfaceCLMCustom(model)
    
    ########################### RUN get_loss #############################
    
    # Sampler #TODO use a dataloader here ?
    x = texts[:4]
    # Preprocessing
    x, y, attention_mask = transform(x)
    array_batch = (x,y,attention_mask)

    # compute loss
    losses = custom_wrapped_model.get_loss(array_batch)
    print(f"Losses : {losses}")