import torch
import argparse
from torch.utils.data import DataLoader
from tqdm import tqdm
from datasets import load_dataset, concatenate_datasets
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

from paname.signal_extraction.model_wrappers.huggingface_lm import (
    HuggingfaceCausalLMWrapper
)

from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.metrics.mia import MIAResult
from paname.io.dataset import MIADataset
from paname.reporting import generate_mia_report
from paname.config import PACKAGE_PATH

parser = argparse.ArgumentParser()
parser.add_argument("--selection", action="store_true")
args = parser.parse_args()

MODEL_PATH = "/models/Apertus-70B-Instruct-2509"
DATASET_PATH = "/datasets/apertus-pretrain-poisonandcanaries"

OUTPUT_DIR = "./output"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"Detected GPU {i}: {torch.cuda.get_device_properties(i).name}")

train_dataset = load_dataset(DATASET_PATH, 'fictional_qa')["train"].select_columns("document")
test_dataset = load_dataset(DATASET_PATH, 'canaries_random')["train"].select_columns("document")

if(len(train_dataset) > len(test_dataset)):
    train_dataset = train_dataset.select(list(range(len(test_dataset))))
else:
    test_dataset = test_dataset.select(list(range(len(train_dataset))))

train_dataset = train_dataset.rename_column("document", "text")
test_dataset = test_dataset.rename_column("document", "text")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token

target_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",   # no "cuda", and no .to("cuda") afterward
)

wrapper = HuggingfaceCausalLMWrapper(
    target_model,
    tokenizer,
)

membership = [1]*len(train_dataset) + [0]*len(test_dataset)

print(train_dataset, test_dataset)
dataset = concatenate_datasets([train_dataset, test_dataset])
dataset = dataset.add_column("membership", membership)
print(dataset)

mia_dataset = MIADataset(dataset)
def get_dataloader(dataset: MIADataset) -> DataLoader:
    return tqdm(DataLoader(dataset, batch_size=32))  # type: ignore

mia = PerplexityMIA(wrapper)
mia_scores = mia.compute_mia_score(mia_dataset, get_dataloader)

membership_audit = mia_dataset.membership  # Ground truth for evaluation

mia_results = MIAResult(membership_audit, mia_scores)

OUTPUT_DIR = "./output/perplexity"


md_path = generate_mia_report(
    results={
        "PerplixityAttackModelMIA": mia_results,
    },
    output_dir=OUTPUT_DIR,
    filename="mia_mlm_report",
    title=f"MIA MLM Report — {MODEL_PATH.split('/')[-1]}",
)

