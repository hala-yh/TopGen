import torch
import pandas as pd
from transformers import LlamaTokenizer, LlamaForCausalLM
from peft import PeftModel
from tqdm import tqdm

csv_path = "/.../designed_molecules.csv"
output_path = "/.../test_chem_text.csv"
original_path = "/.../text.csv"
base_model_path = "/.../DrugAssist-7B"
tokenizer_path = base_model_path
lora_model_path = None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
load_in_8bit = False

tokenizer = LlamaTokenizer.from_pretrained(tokenizer_path, legacy=True)
base_model = LlamaForCausalLM.from_pretrained(
    base_model_path,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    load_in_8bit=load_in_8bit
)

model = PeftModel.from_pretrained(
    base_model,
    lora_model_path,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
) if lora_model_path else base_model

model.eval()

def generate_prompt(original_smiles, target_smiles):
############# Example prompt 1 ########################
    system_prompt = (
        f"It is known that the SMILES form of the drug molecule is {original_smiles}. "
        f"I would like to further optimize the structure of the following molecule to enhance its pharmacological properties "
        f"and increase its Tanimoto similarity with known drug molecules."
    )
    return f"[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\nPlease optimize the structure of the molecule {target_smiles}. [/INST]"

def ask_model(prompt, max_new_tokens=256):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_p=0.9,
            top_k=40,
            temperature=0.8,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id
        )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = response.split("[/INST]")[-1].strip()
    return answer

if __name__ == "__main__":
    df = pd.read_csv(csv_path, header=None)
    original_df = pd.read_csv(original_path, header=None)
    original_smiles_list = original_df.iloc[:, 1].astype(str).tolist()

    results = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing molecules"):
        original = original_smiles_list[idx]
        to_optimize = row[2]
        prompt = generate_prompt(original, to_optimize)
        answer = ask_model(prompt)
        results.append([original, to_optimize, answer])

    output_df = pd.DataFrame(results)
    output_df.to_csv(output_path, index=False, header=False)
    print(f"\nSaved results to: {output_path}")
