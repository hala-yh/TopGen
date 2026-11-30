import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pandas as pd
import torch
from fcd_torch import FCD
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, QED, MACCSkeys
import Levenshtein as lev
import re

input_path = r"/.../result/optimize_test_02.csv"
output_path = r"/.../result/optimize_test_02_exaceted.csv"
origin_path = r"/.../test.csv"
train_path = r"/.../train.csv"

def extract_smiles_relaxed(text):
    if isinstance(text, str):
        match = re.search(r'"([A-Za-z0-9@+\-\[\]\(\)=#$\\.\/]+)', text)
        if match:
            return match.group(1)
    return None

df = pd.read_csv(input_path, header=None)
df[3] = df[2].apply(extract_smiles_relaxed)
df.to_csv(output_path, index=False, header=False)
print("Saved to:", output_path)

def mol_from_smiles(s):
    try:
        return Chem.MolFromSmiles(s)
    except:
        return None

def is_valid_smiles(s):
    return mol_from_smiles(s) is not None

def morgan_similarity(mol1, mol2):
    fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, 2, nBits=2048)
    fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, 2, nBits=2048)
    return DataStructs.TanimotoSimilarity(fp1, fp2)

def rdkit_similarity(mol1, mol2):
    return DataStructs.TanimotoSimilarity(AllChem.RDKFingerprint(mol1), AllChem.RDKFingerprint(mol2))

def maccs_similarity(mol1, mol2):
    fp1 = MACCSkeys.GenMACCSKeys(mol1)
    fp2 = MACCSkeys.GenMACCSKeys(mol2)
    return DataStructs.TanimotoSimilarity(fp1, fp2)

def qed_score(mol):
    try:
        return QED.qed(mol)
    except:
        return None

def compute_pairwise_metrics(smiles_a, smiles_b):
    mols_a = [mol_from_smiles(s) for s in smiles_a]
    mols_b = [mol_from_smiles(s) for s in smiles_b]
    common = [(a, b) for a, b in zip(mols_a, mols_b) if a and b]
    if not common:
        return 0, 0, 0, 0
    morgan = [morgan_similarity(a, b) for a, b in common]
    rdkit = [rdkit_similarity(a, b) for a, b in common]
    maccs = [maccs_similarity(a, b) for a, b in common]
    qed = [(qed_score(a) + qed_score(b)) / 2 for a, b in common if qed_score(a) and qed_score(b)]
    return (
        sum(morgan) / len(morgan),
        sum(rdkit) / len(rdkit),
        sum(maccs) / len(maccs),
        sum(qed) / len(qed) if qed else 0
    )

def calc_validity(smiles_list):
    valid = [s for s in smiles_list if is_valid_smiles(s)]
    return len(valid) / len(smiles_list) if smiles_list else 0.0

def calc_uniqueness(smiles_list):
    valid_mols = [Chem.MolFromSmiles(s) for s in smiles_list if Chem.MolFromSmiles(s)]
    valid_smiles = [Chem.MolToSmiles(m) for m in valid_mols]
    return len(set(valid_smiles)) / len(valid_smiles) if valid_smiles else 0.0

def calc_novelty(gen_list, train_list):
    gen_set = set(gen_list)
    train_set = set(train_list)
    novel = [g for g in gen_set if g not in train_set]
    return len(novel) / len(gen_set) if gen_set else 0.0

def calc_levenshtein(gen_list, label_list):
    scores = [lev.distance(g, t) for g, t in zip(gen_list, label_list)]
    scores = [min(max(s, 0), 50) / 50 for s in scores]  # Normalize to [0,1]
    return sum(scores) / len(scores) if scores else 0.0

def main():
    df = pd.read_csv(output_path)
    train_df = pd.read_csv(train_path, header=None)
    origin_df = pd.read_csv(origin_path, header=None)

    smiles1 = origin_df.iloc[:, 1].astype(str).tolist()
    smiles2 = df.iloc[:, 1].astype(str).tolist()
    smiles4 = df.iloc[:, 3].astype(str).tolist()
    train_smiles = train_df.iloc[:, 1].astype(str).tolist()

    final_smiles = []
    aligned_smiles1 = []
    for s1, s2, s4 in zip(smiles1, smiles2, smiles4):
        if is_valid_smiles(s4):
            final_smiles.append(s4)
            aligned_smiles1.append(s1)
        elif is_valid_smiles(s2):
            final_smiles.append(s2)
            aligned_smiles1.append(s1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fcd = FCD(device=device, n_jobs=8)
    try:
        fcd_score = fcd(aligned_smiles1, final_smiles)
    except Exception as e:
        fcd_score = f"FCD failed: {e}"

    m_metrics = compute_pairwise_metrics(aligned_smiles1, final_smiles)
    validity = len(final_smiles) / len(smiles4) if smiles4 else 0.0
    uniqueness = calc_uniqueness(final_smiles)
    novelty = calc_novelty(final_smiles, train_smiles)
    lev_dist = calc_levenshtein(final_smiles, aligned_smiles1)

    print("=== Col 1 vs Selected (prefer Col4 valid molecules, else Col2) ===")
    print(f"Validity: {validity:.4f}, Uniqueness: {uniqueness:.4f}, Novelty: {novelty:.4f}")
    print(f"Levenshtein (normalized): {lev_dist:.4f}")
    print(f"Morgan: {m_metrics[0]:.4f}, RDKit: {m_metrics[1]:.4f}, MACCS: {m_metrics[2]:.4f}, QED: {m_metrics[3]:.4f}")
    print(f"FCD: {fcd_score}")

if __name__ == '__main__':
    main()
