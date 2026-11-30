
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pandas as pd
import numpy as np
import pickle
from torch.utils.data import Dataset, DataLoader

# ===========================
# Configurations
# ===========================
GENE_NUM = 978
EMB_DIM = [1000, 512, 256]
NUM_EMB = 128
COM_COST = 0.25

LR = 2e-3
BATCH = 64
EPOCH = 1000
PATIENCE = 200
EARLY_STOP_START_EPOCH = 100
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ===========================
# Data Loading
# ===========================
class GeneDataset(Dataset):
    def __init__(self, filepath, skip_cols=4):
        data = pd.read_csv(filepath, header=None)
        self.gene_data = data.iloc[:, skip_cols:].dropna()
    def __len__(self):
        return len(self.gene_data)
    def __getitem__(self, idx):
        return torch.tensor(self.gene_data.iloc[idx].values, dtype=torch.float32)

train_path = '/.../train.csv'
val_path = '/.../test.csv'

train_loader = DataLoader(GeneDataset(train_path), batch_size=BATCH, shuffle=True)
val_loader = DataLoader(GeneDataset(val_path), batch_size=BATCH, shuffle=False)

# ===========================
# VQ-VAE Components
# ===========================
class VectorQuantizer(nn.Module):
    def __init__(self, num_emb, emb_dim, com_cost):
        super().__init__()
        self.num_emb = num_emb
        self.emb_dim = emb_dim
        self.com_cost = com_cost
        self.emb = nn.Embedding(num_emb, emb_dim)
        self.emb.weight.data.uniform_(-1/num_emb, 1/num_emb)
    def forward(self, inputs):
        distances = (torch.sum(inputs**2, dim=1, keepdim=True)
                    + torch.sum(self.emb.weight**2, dim=1)
                    - 2 * torch.matmul(inputs, self.emb.weight.t()))
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self.num_emb, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)
        quantized = torch.matmul(encodings, self.emb.weight).view(inputs.shape)
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        q_latent_loss = F.mse_loss(quantized, inputs.detach())
        loss = q_latent_loss + self.com_cost * e_latent_loss
        quantized = inputs + (quantized - inputs).detach()
        return loss, quantized, encodings

class VQ_VAE(nn.Module):
    def __init__(self, num_emb, emb_dim, com_cost):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(GENE_NUM, emb_dim[0]), nn.Tanh(), nn.Dropout(0.1),
            nn.Linear(emb_dim[0], emb_dim[1]), nn.Tanh(), nn.Dropout(0.1),
            nn.Linear(emb_dim[1], emb_dim[2]), nn.Tanh(), nn.Dropout(0.1)
        )
        self.vq = VectorQuantizer(num_emb, emb_dim[-1], com_cost)
        self.decoder = nn.Sequential(
            nn.Linear(emb_dim[-1], emb_dim[-2]), nn.Tanh(), nn.Dropout(0.1),
            nn.Linear(emb_dim[-2], emb_dim[-3]), nn.Tanh(), nn.Dropout(0.1),
            nn.Linear(emb_dim[-3], GENE_NUM)
        )
    def forward(self, x):
        z = self.encoder(x)
        vq_loss, quantized, _ = self.vq(z)
        recon = self.decoder(quantized)
        return vq_loss, recon, quantized

# ===========================
# Training Loop with Delayed Early Stopping
# ===========================
model = VQ_VAE(NUM_EMB, EMB_DIM, COM_COST).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR)

best_val_loss = float('inf')
patience_counter = 0

for epoch in range(EPOCH):
    model.train()
    total_loss = []
    for batch in train_loader:
        batch = batch.to(DEVICE)
        optimizer.zero_grad()
        vq_loss, recon, _ = model(batch)
        recon_loss = F.mse_loss(recon, batch)
        loss = recon_loss + vq_loss
        loss.backward()
        optimizer.step()
        total_loss.append(loss.item())

    model.eval()
    val_loss = []
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(DEVICE)
            vq_loss, recon, _ = model(batch)
            recon_loss = F.mse_loss(recon, batch)
            loss = recon_loss + vq_loss
            val_loss.append(loss.item())

    avg_val_loss = np.mean(val_loss)
    print(f"Epoch {epoch+1}: Train Loss = {np.mean(total_loss):.4f}, Val Loss = {avg_val_loss:.4f}")

    if epoch >= EARLY_STOP_START_EPOCH:
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'best_vqvae_model_1000.pt')
            print("✔️ Best model updated and saved.")
        else:
            patience_counter += 1
            print(f"⏳ No improvement. Patience {patience_counter}/{PATIENCE}")
            if patience_counter >= PATIENCE:
                print("⏹️ Early stopping triggered.")
                break
    else:
        print(f"⏳ Early stopping not yet active (before epoch {EARLY_STOP_START_EPOCH})")

