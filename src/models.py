import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models_Transformer import MultiHeadAttention, PositionwiseFeedForward, EncoderLayer
from models_ViT import PatchEmbedding


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, max_len, d_model, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        seq_len = x.size(1)
        x = x + self.pos_embed[:, :seq_len, :]
        return self.dropout(x)


class TextEncoder(nn.Module):
    def __init__(self, vocab_size, d_model=512, n_head=8, num_layers=6,
                 d_ff=2048, max_len=77, dropout=0.1, device='cuda:0'):
        super().__init__()
        self.device = device
        self.d_model = d_model

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embed = LearnablePositionalEncoding(max_len, d_model, dropout)

        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, n_head, d_ff, dropout) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.projection = nn.Linear(d_model, d_model, bias=False)
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.token_embedding.weight, std=0.02)

    def forward(self, text_tokens):
        x = self.token_embedding(text_tokens) * math.sqrt(self.d_model)
        x = self.pos_embed(x)

        for layer in self.encoder_layers:
            x = layer(x, mask=None)

        x = self.norm(x)

        text_features = x[torch.arange(x.size(0)), text_tokens.argmax(dim=-1)]

        text_features = self.projection(text_features)
        text_features = F.normalize(text_features, dim=-1)
        return text_features


class ImageEncoder(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3,
                 embed_dim=768, n_head=12, num_layers=12, d_ff=3072,
                 dropout=0.1, device='cuda:0'):
        super().__init__()
        self.device = device
        self.embed_dim = embed_dim
        self.n_patches = (img_size // patch_size) ** 2

        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches + 1, embed_dim))
        self.pos_dropout = nn.Dropout(p=dropout)

        self.encoder_layers = nn.ModuleList([
            EncoderLayer(embed_dim, n_head, d_ff, dropout) for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.projection = nn.Linear(embed_dim, embed_dim, bias=False)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, images):
        B = images.shape[0]
        x = self.patch_embed(images)

        cls_token = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1)

        x = x + self.pos_embed
        x = self.pos_dropout(x)

        for layer in self.encoder_layers:
            x = layer(x, mask=None)

        x = self.norm(x)
        image_features = self.projection(x[:, 0])
        image_features = F.normalize(image_features, dim=-1)

        return image_features


class CLIP(nn.Module):
    def __init__(self,
                 vocab_size, text_max_len=77,
                 img_size=224, patch_size=16, in_channels=3,
                 embed_dim=512, n_head=8, num_layers=6, d_ff=2048,
                 dropout=0.1, device='cuda:0'):
        super().__init__()
        self.device = device

        self.text_encoder = TextEncoder(
            vocab_size=vocab_size,
            d_model=embed_dim,
            n_head=n_head,
            num_layers=num_layers,
            d_ff=d_ff,
            max_len=text_max_len,
            dropout=dropout,
            device=device
        )
        self.image_encoder = ImageEncoder(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            n_head=n_head,
            num_layers=num_layers,
            d_ff=d_ff,
            dropout=dropout,
            device=device
        )

        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))

    def forward(self, images, texts):
        image_features = self.image_encoder(images)
        text_features = self.text_encoder(texts)

        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ text_features.t()
        logits_per_text = logits_per_image.t()

        batch_size = images.shape[0]
        labels = torch.arange(batch_size, device=self.device)

        loss_img = F.cross_entropy(logits_per_image, labels)
        loss_txt = F.cross_entropy(logits_per_text, labels)
        loss = (loss_img + loss_txt) / 2

        return image_features, text_features, loss

    @torch.no_grad()
    def encode_image(self, images):
        return self.image_encoder(images)

    @torch.no_grad()
    def encode_text(self, texts):
        return self.text_encoder(texts)


if __name__ == "__main__":
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f'using device: {device}')

    vocab_size = 1000
    text_max_len = 77
    img_size = 224
    patch_size = 16
    embed_dim = 256
    n_head = 4
    num_layers = 4
    d_ff = 512
    dropout = 0.1
    batch_size = 8

    model = CLIP(
        vocab_size=vocab_size,
        text_max_len=text_max_len,
        img_size=img_size,
        patch_size=patch_size,
        embed_dim=embed_dim,
        n_head=n_head,
        num_layers=num_layers,
        d_ff=d_ff,
        dropout=dropout,
        device=device
    ).to(device)

    images = torch.randn(batch_size, 3, img_size, img_size).to(device)
    texts = torch.randint(1, vocab_size, (batch_size, text_max_len)).to(device)
    texts[:, -1] = 2

    img_feats, txt_feats, loss = model(images, texts)

    print('=' * 50)
    print(f'Images shape: {images.shape}')
    print(f'Texts shape: {texts.shape}')
    print(f'Image features shape: {img_feats.shape}')
    print(f'Text features shape: {txt_feats.shape}')
    print(f'Contrastive loss: {loss.item():.4f}')
