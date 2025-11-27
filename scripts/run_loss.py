# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
# SPDX-FileCopyrightText: 2025 CNIL <>
# SPDX-FileCopyrightText: 2025 ANSSI <>
# SPDX-FileCopyrightText: 2025 INRIA <>
#
# SPDX-License-Identifier: MIT


# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import torch

if __name__ == "__main__":

    ###### 1. User Entry

    # Model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = "gpt2"
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Dataset to perform the audit

    # Text Dataset as list of strings
    real_texts = [
        "Bonjour je m'appelle",
        "Aujourd'hui il fait beau",
    ]

    dummy_texts = [x * 40 for x in "abcdefghijklmnopqrstuvwxyz"]  # type: ignore
    text_dataset_attack_audit = real_texts + dummy_texts
    I_attack_audit = [True] * len(real_texts) + [False] * len("abcdefghijklmnopqrstuvwxyz")

    ###### 2. Paname Adapters


    ## Model Adapters
    from paname.estimator.huggingface_clm import HuggingfaceCLM
    myhuggingfacemodel = HuggingfaceCLM(model)
    
    import torch
    import torch.nn as nn
    
    # Option 1 : Data iterator Torchtext
    # from torchtext.datasets import IMDB
    # train_iter = IMDB(split='train')
    
    # Option 2 : Data iterator HF
    
    # Option 3 : list text
    
    samples = dummy_texts[:4]
    preprocessed_samples = tokenizer(samples)
    
    myhuggingfacemodel.model(preprocessed_samples)
    
    
    class HuggingfaceCLMCustom:
        def __init__(self, model) -> None:
            self.model = model
            
        def get_loss(x: torch.Tensor, y: torch.Tensor):
            nn.CrossEntropyLoss(x, y)
            
    
    ## Run loss on data samples
    myhuggingfacemodel.get_loss(dummy_texts)
    
    
    
    
    # myhuggingfacemodel.get_loss(dummy_texts[0])
    
    """
    ## Data Adapters
    from paname.io.dataset import OnMemoryDataset
    dataset_attack_audit = OnMemoryDataset(text_dataset_attack_audit)
    from torch.utils.data import DataLoader
    dataloader_attack_audit = DataLoader(dataset_attack_audit, batch_size=4, shuffle=False, collate_fn=text_collate_fn)


    ###### 3. Run Attack

    from paname.attacks.mia.loss_attack import LossMIA

    loss_mia = LossMIA(myhuggingfacemodel)
    membership_scores_audit = loss_mia.predict(dataloader_attack_audit)

    from paname.metrics import MIAMetrics

    metrics = MIAMetrics(I_attack_audit, membership_scores_audit)
    print(metrics)

    ###### 4. Bonus : Model Access

    from paname.signals import ModelLoss  # , ModelLogits, ModelProba

    print("Loss : ", ModelLoss()(myhuggingfacemodel, dataloader_attack_audit))
    # print("Logit : ", ModelLogits()(myhuggingfacemodel, dataloader_attack_audit))
    # print("Proba : ", ModelProba()(myhuggingfacemodel, dataloader_attack_audit))

    # Model Instrumentation
    print(myhuggingfacemodel.generate("Les chiens ne font pas des "))

    # Plot the result metrics
    import matplotlib.pyplot as plt

    plt.hist(membership_scores_audit[: len(real_texts)])
    plt.hist(membership_scores_audit[len(real_texts) :])
    plt.savefig("Text_MIA.svg")
    plt.close()
    
    
    # dataset = load_dataset("cifar10")

    # TODO current fix for text dataset so that batches return text, None
    def text_collate_fn(batch):
        # batch is list of (text, label) tuples from UserDataset
        texts = [item[0] for item in batch]

        if all([item[1] is None for item in batch]):
            labels = None
        else:
            labels = torch.tensor([item[1] for item in batch])

        # Tokenize ? Apriori not needed as we use the model to tokenize
        # tokenized = tokenizer(texts, return_tensors="pt", padding=True)
        # Or if labels are None:
        # return tokenized["input_ids"], None

        return texts, labels
    """