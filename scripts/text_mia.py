

if __name__ == "__main__":
    
    ###### 1. User Entry
    
    # Model
    from transformers import AutoTokenizer, AutoModelForCausalLM 
    model_name = 'gpt2'
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
        
    # Dataset to perform the audit
    
    dataset_attack_audit = ["Bonjour je m'appelle", "Aujourd'hui", "9*/+8d6146z1d6qzdsqdzqdéz", "zblurbfdsj jfdsjfds jfds"]
    #from datasets import load_dataset
    #dataset_attack_audit = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")

    ###### 2. Paname Adapters

    from paname.estimator.huggingface_clm import HuggingfaceCLM
    myhuggingfacemodel = HuggingfaceCLM(model)
    
    from paname.io.dataset import OnDiskDataset
    dataset_attack_audit = OnDiskDataset()

    ###### 3. Run Attack
    
    from paname.attacks.mia.loss_attack import LossMIA
    loss_mia = LossMIA(myhuggingfacemodel)
    membership_score = loss_mia.predict(dataset_attack_audit)
    print(membership_score)
    
    ###### 4. Bonus : Model Access

    from paname.signals import ModelLoss, ModelLogits, ModelProba
    print("Loss : ", ModelLoss()(myhuggingfacemodel, dataset_attack_audit))
    print("Logit : ", ModelLogits()(myhuggingfacemodel, dataset_attack_audit))
    print("Proba : ", ModelProba()(myhuggingfacemodel, dataset_attack_audit))

    # Model Instrumentation
    print(myhuggingfacemodel.generate("Les chiens ne font pas des "))


