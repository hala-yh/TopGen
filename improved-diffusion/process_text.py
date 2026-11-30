from mydatasets import get_dataloader, ChEBIdataset
import torch
from transformers import AutoModel, AutoTokenizer
from mytokenizers import regexTokenizer
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("-i", "--input", required=True)
parser.add_argument("--data_dir", type=str, default="./data/")
parser.add_argument("--model_dir", type=str, default="./BioLinkBERT-base/")
parser.add_argument("--output_dir", type=str, default="./output/")
args = parser.parse_args()

split = args.input
data_path = args.data_dir
model_path = args.model_dir
output_path = os.path.join(args.output_dir, f"{split}_desc_states.pt")

smtokenizer = regexTokenizer()

train_dataset = ChEBIdataset(
    dir=data_path,
    smi_tokenizer=smtokenizer,
    split=split,
    replace_desc=False,
    load_state=False
)

model = AutoModel.from_pretrained(model_path)
tokz = AutoTokenizer.from_pretrained(model_path)

model = model.cuda()
model.eval()

volume = {}

with torch.no_grad():
    for i in range(len(train_dataset)):
        if i % 190 == 0:
            print(f"Processing: {i}")
        cid = train_dataset[i]['cid']
        desc = train_dataset[i]['desc']

        tok_op = tokz(
            desc, max_length=256, truncation=True, padding='max_length', return_tensors='pt'
        )

        toked_desc = tok_op['input_ids'].cuda()
        toked_mask = tok_op['attention_mask'].cuda()

        lh = model(input_ids=toked_desc, attention_mask=toked_mask).last_hidden_state

        volume[cid] = {
            'states': lh.cpu(),
            'mask': tok_op['attention_mask']
        }

os.makedirs(args.output_dir, exist_ok=True)
torch.save(volume, output_path)
