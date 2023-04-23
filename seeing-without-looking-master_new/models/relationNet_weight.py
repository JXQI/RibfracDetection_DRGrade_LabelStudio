import torch
from torch import nn

from einops import rearrange, repeat
from einops.layers.torch import Rearrange

# helpers

def pair(t):
    return t if isinstance(t, tuple) else (t, t)

# classes

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn((self.norm1(x[0]), self.norm2(x[1])), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net1 = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
        self.net2 = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net1(x[0]), self.net2(x[1])

class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.attend2 = nn.Softmax(dim=-1)
        self.to_qkv2 = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out2 = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        x2 = x[1]
        x = x[0]

        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn1 = self.attend(dots)

        # 计算x2的attn
        qkv2 = self.to_qkv2(x2).chunk(3, dim=-1)
        q2, k2, v2 = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv2)
        dots2 = torch.matmul(q2, k2.transpose(-1, -2)) * self.scale
        attn2 = self.attend2(dots2)

        aw1 = 0.3
        aw2 = 0.7
        # 计算平均attn
        attn1_w = aw1*attn1 + (1-aw1)*attn2
        attn2_w = (1-aw2)*attn1 + aw2*attn2
        # attn1_w = attn1
        # attn2_w = attn2
        # print("\nattn1={}".format(attn1))
        # print("attn2={}".format(attn2))
        # print("attn1_w={}".format(attn1_w))
        # print(attn1.size(), attn2.size())


        out = torch.matmul(attn1_w, v)
        out = rearrange(out, 'b h n d -> b n (h d)')

        out2 = torch.matmul(attn2_w, v2)
        out2 = rearrange(out2, 'b h n d -> b n (h d)')

        return self.to_out(out), self.to_out2(out2)

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))
            ]))
    def forward(self, x):
        x1, x2 = x
        for attn, ff in self.layers:
            # print("\n-----{}---{}-------\n".format(x.size(), x1.size()))
            attn_out1, attn_out2 = attn((x1, x2))
            ff_out1, ff_out2 = ff((attn_out1+x1, attn_out2+x2))
            x_out1 = ff_out1 + attn_out1 + x1
            x_out2 = ff_out2 + attn_out2 + x2

            # 赋值，输入到下一轮
            x1 = x_out1
            x2 = x_out2
        return x1, x2

class ViT(nn.Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, pool='cls',
                 channels=3, channels2=8, dim_head=64, dropout=0., emb_dropout=0.):
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)

        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_height, p2=patch_width),
            nn.Linear(patch_dim, dim),
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.pool = pool
        self.to_latent = nn.Identity()

        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )

        # 增加新的输入，进行嵌入
        patch_dim2 = channels2 * patch_height * patch_width
        self.to_patch_embedding2 = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_height, p2=patch_width),
            nn.Linear(patch_dim2, dim),
        )
        self.pos_embedding2 = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token2 = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout2 = nn.Dropout(emb_dropout)
        self.mlp_head2 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )
        # 设置加权的参数，对二者输出结果加权
        self.Joint_Factor = torch.nn.Parameter(torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]))

    def forward(self, img):
        img1, img2 = img[0], img[1]

        x = self.to_patch_embedding(img1)
        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, '() n d -> b n d', b = b)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, :(n + 1)]
        x = self.dropout(x)


        #########增加输入x2###########
        x2 = self.to_patch_embedding2(img2)
        b2, n2, _ = x2.shape

        cls_tokens2 = repeat(self.cls_token2, '() n d -> b n d', b=b2)
        x2 = torch.cat((cls_tokens2, x2), dim=1)
        x2 += self.pos_embedding2[:, :(n2 + 1)]
        x2 = self.dropout(x2)
        #############################

        x, x2 = self.transformer((x, x2))

        x = x.mean(dim=1) if self.pool == 'mean' else x[:, 0]
        x = self.to_latent(x)

        x2 = x2.mean(dim=1) if self.pool == 'mean' else x2[:, 0]
        x2 = self.to_latent(x2)

        x1 = self.mlp_head(x)
        x2 = self.mlp_head2(x2)
        # print(x1)
        # print(x2)

        return x1 + self.Joint_Factor*x2
