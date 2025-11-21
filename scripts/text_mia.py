

if __name__ == "__main__":
    
    ###### 1. User Entry
    
    # Model
    from transformers import AutoTokenizer, AutoModelForCausalLM 
    model_name = 'gpt2'
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
        
    # Dataset to perform the audit
    
    # Text Dataset as list of strings
    text_dataset_attack_audit = ["Bonjour je m'appelle", "Aujourd'hui", 
                                 "9*/+8d6146z1d6qzdsqdzqdéz", "zblurbfdsjjfdsjfdsjfds", "aaaaaaa", "bbbbbb"]
    
    # Text Dataset ad Huggingface Dataset
    
    from datasets import load_dataset
    wikipedia_dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wikipedia_texts = [wikipedia_dataset[i]["text"] for i in range(20) if len(wikipedia_dataset[i]["text"])>0]
    dummy_texts = [x*40 for x in "abcdefghijklmnopqrstuvwxyz"]
    text_dataset_attack_audit = wikipedia_texts + dummy_texts
    I_attack_audit = [1]*len(wikipedia_texts) + [0]*len("abcdefghijklmnopqrstuvwxyz")

    # dataset = load_dataset("cifar10")

    #TODO current fix for text dataset so that batches return text, None
    def text_collate_fn(batch):
        # batch is list of (text, label) tuples from UserDataset
        texts = [item[0] for item in batch]

        if all([item[1] is None for item in batch]):
            labels = None
        else:
            labels = torch.tensor([item[1] for item in batch])
        
        # Tokenize ? Apriori not needed as we use the model to tokenize
        #tokenized = tokenizer(texts, return_tensors="pt", padding=True)
        # Or if labels are None:
        # return tokenized["input_ids"], None
        
        return texts, labels

    

    

    ###### 2. Paname Adapters
    
    from paname.io.dataset import OnMemoryDataset
    dataset_attack_audit = OnMemoryDataset(text_dataset_attack_audit)

    from torch.utils.data import DataLoader
    dataloader_attack_audit = DataLoader(dataset_attack_audit, batch_size=4, shuffle=False, collate_fn=text_collate_fn)

    a, b = next(iter(dataloader_attack_audit))

    # dataset = load_dataset("cifar10")
    # dataset_attack_audit = OnMemoryDataset(dataset_attack_audit)

    from paname.estimator.huggingface_clm import HuggingfaceCLM
    myhuggingfacemodel = HuggingfaceCLM(model)

    ###### 3. Run Attack
    
    from paname.attacks.mia.loss_attack import LossMIA
    loss_mia = LossMIA(myhuggingfacemodel)
    membership_scores_audit = loss_mia.predict(dataloader_attack_audit)
    print(membership_scores_audit)

    

    import matplotlib.pyplot as plt
    plt.hist(membership_scores_audit[:len(wikipedia_texts)])
    plt.hist(membership_scores_audit[len(wikipedia_texts):])
    plt.savefig("Text_MIA.svg")
    plt.close()

    from paname.metrics import MIAMetrics
    metrics = MIAMetrics(I_attack_audit, membership_scores_audit)
    print(metrics)
    
    ###### 4. Bonus : Model Access

    from paname.signals import ModelLoss# , ModelLogits, ModelProba
    print("Loss : ", ModelLoss()(myhuggingfacemodel, dataloader_attack_audit))
    # print("Logit : ", ModelLogits()(myhuggingfacemodel, dataloader_attack_audit))
    # print("Proba : ", ModelProba()(myhuggingfacemodel, dataloader_attack_audit))

    # Model Instrumentation
    print(myhuggingfacemodel.generate("Les chiens ne font pas des "))


