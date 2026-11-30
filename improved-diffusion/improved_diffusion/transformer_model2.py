from transformers.models.bert.configuration_bert import BertConfig
from transformers.models.bert.modeling_bert import BertEncoder
import torch
import numpy as np
import torch.nn as nn
import json
from .vqvae_model import VQ_VAE
import torch.nn.functional as F
import os
from .nn import (
    SiLU,
    linear,
    timestep_embedding,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print('checkpoint 0810 in model.py')

class TransformerNetModel2(nn.Module):
    def __init__(
        self,
        in_channels,
        model_channels,
        dropout=0.1,
        vocab_size=None,
        num_heads=8,
        hidden_size=768,
        num_attention_heads=12,
        num_hidden_layers=12,
        mask=False,
        use_checkpoint=False,
        training_mode='e2e',
        experiment_mode='lm',
        init_pretrained=False,
        logits_mode=1,
        config_name='/.../bert-base-uncased/'
    ):
        super().__init__()

        config = BertConfig.from_json_file(os.path.join(config_name, 'config.json'))
        config.is_decoder = True
        config.add_cross_attention = True
        config.hidden_dropout_prob = 0.1
        config.hidden_size = hidden_size
        config.num_attention_heads = num_attention_heads
        config.num_hidden_layers = num_hidden_layers

        self.vae_model = VQ_VAE(num_emb=128, emb_dim=[1000, 512, 256], com_cost=0.25).to(device)
        vae_state_dict = torch.load('/.../best_vqvae_model_1000.pt', map_location=device)
        self.vae_model.load_state_dict(vae_state_dict)
        self.vae_model.eval()
        for param in self.vae_model.parameters():
            param.requires_grad = False

        self.vae_latent_proj = nn.Linear(256, config.hidden_size)

        self.mask = mask
        self.num_heads = num_heads
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.dropout = dropout
        self.num_classes = None
        self.use_checkpoint = use_checkpoint
        self.num_heads_upsample = 4
        self.logits_mode = logits_mode

        self.word_embedding = nn.Embedding(vocab_size, self.in_channels)
        self.lm_head = nn.Linear(self.in_channels, vocab_size)
        self.lm_head.weight = self.word_embedding.weight
        self.conditional_gen = False

        self.desc_down_proj = nn.Sequential(
            linear(768, config.hidden_size),
            SiLU(),
            linear(config.hidden_size, config.hidden_size),
        )

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            SiLU(),
            linear(time_embed_dim, config.hidden_size),
        )

        self.input_up_proj = nn.Sequential(
            nn.Linear(in_channels, config.hidden_size),
            nn.Tanh(),
            nn.Linear(config.hidden_size, config.hidden_size))

        self.input_transformers = BertEncoder(config)

        self.register_buffer("position_ids", torch.arange(config.max_position_embeddings).expand((1, -1)))
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        self.output_down_proj = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.Tanh(),
            nn.Linear(config.hidden_size, in_channels))

        self.cross_attn_gene = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.cross_attn_desc = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)

        self.fusion_norm = nn.LayerNorm(hidden_size)

    def get_embeds(self, input_ids):
        return self.word_embedding(input_ids)

    def get_logits(self, hidden_repr):
        if self.logits_mode == 1:
            return self.lm_head(hidden_repr)
        elif self.logits_mode == 2:
            text_emb = hidden_repr
            emb_norm = (self.lm_head.weight ** 2).sum(-1).view(-1, 1)
            text_emb_t = torch.transpose(text_emb.view(-1, text_emb.size(-1)), 0, 1)
            arr_norm = (text_emb ** 2).sum(-1).view(-1, 1)
            dist = emb_norm + arr_norm.transpose(0, 1) - 2.0 * torch.mm(self.lm_head.weight, text_emb_t)
            scores = torch.sqrt(torch.clamp(dist, 0.0, np.inf)).view(emb_norm.size(0), hidden_repr.size(0), hidden_repr.size(1))
            scores = -scores.permute(1, 2, 0).contiguous()
            return scores
        else:
            raise NotImplementedError

    def cosine_similarity_loss(self, hidden_repr, latent_rep):
        hidden_repr_normalized = F.normalize(hidden_repr, p=2, dim=-1)
        latent_rep_normalized = F.normalize(latent_rep, p=2, dim=-1)
        cos_sim = F.cosine_similarity(hidden_repr_normalized, latent_rep_normalized, dim=-1)
        loss = 1 - cos_sim
        return loss.mean()


    def forward(self, x, timesteps, desc_state, desc_mask, gene_expression, y=None, return_attn=False):
        assert (y is not None) == (self.num_classes is not None)
        B, T_mol = x.size(0), x.size(1)

        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))
        if self.mask:
            desc_state = torch.where(timesteps.reshape(-1, 1, 1) < 200, 0., desc_state)
            desc_mask = torch.where(timesteps.reshape(-1, 1) < 200, 1., desc_mask)

        desc_state = self.dropout(self.LayerNorm(self.desc_down_proj(desc_state)))  # (B, T_text, H)


        with torch.no_grad():
            _, _, quantized = self.vae_model(gene_expression)
        latent_rep = self.vae_latent_proj(quantized).unsqueeze(1)  # (B, 1, H)
        desc_len = desc_state.shape[1]
        latent_rep_exp = latent_rep.expand(-1, desc_len, -1)  # (B, T_text, H)

        desc2gene, attn_desc2gene = self.cross_attn_desc(desc_state, latent_rep_exp, latent_rep_exp)
        desc_state = desc_state + desc2gene

        gene2desc, attn_gene2desc = self.cross_attn_gene(latent_rep_exp, desc_state, desc_state)
        latent_rep_fused = latent_rep_exp + gene2desc

        fused = torch.cat([desc_state, latent_rep_fused], dim=1)  # (B, 2T, H)
        fused = self.fusion_norm(fused)
        fused_mask = torch.cat([
            desc_mask.squeeze(1).squeeze(1),  # (B, T)
            torch.ones_like(desc_mask.squeeze(1).squeeze(1))  # (B, T)
        ], dim=1)[:, None, None, :]  # (B, 1, 1, 2T)

        emb_x = self.input_up_proj(x)
        position_ids = self.position_ids[:, :T_mol]
        emb_inputs = self.position_embeddings(position_ids) + emb_x + emb.unsqueeze(1).expand(-1, T_mol, -1)
        emb_inputs = self.dropout(self.LayerNorm(emb_inputs))

        output = self.input_transformers(
            emb_inputs,
            encoder_hidden_states=fused,
            encoder_attention_mask=fused_mask
        )
        input_trans_hidden_states = output.last_hidden_state

        cos_sim_loss = self.cosine_similarity_loss(input_trans_hidden_states, latent_rep_fused)

        h = self.output_down_proj(input_trans_hidden_states)
        h = h.type(x.dtype)

        if return_attn:
            return h, cos_sim_loss, {
                'attn_desc2gene': attn_desc2gene,  # (B, T_text, T_text)
                'attn_gene2desc': attn_gene2desc,  # (B, T_text, T_text)
            }
        else:
            return h, cos_sim_loss

