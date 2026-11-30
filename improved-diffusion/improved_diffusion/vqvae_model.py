import torch
import torch.nn as nn
import torch.nn.functional as F

GENE_NUM = 978

class VectorQuantizer(nn.Module):
    def __init__(self, num_emb, emb_dim, com_cost):
        super().__init__()
        self.num_emb = num_emb
        self.emb_dim = emb_dim
        self.com_cost = com_cost
        self.emb = nn.Embedding(num_emb, emb_dim)
        self.emb.weight.data.uniform_(-1 / num_emb, 1 / num_emb)

    def forward(self, inputs):
        distances = (
            torch.sum(inputs ** 2, dim=1, keepdim=True)
            + torch.sum(self.emb.weight ** 2, dim=1)
            - 2 * torch.matmul(inputs, self.emb.weight.t())
        )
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