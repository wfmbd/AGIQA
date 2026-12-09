import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

import copy
import random
import numpy as np
import pandas as pd

from PIL import Image
from tqdm import tqdm
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.init as init
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler

import clip

from patch.patch_sample import get_iqa_patches, PatchSampler, GRID_TYPE_PERTURBED


def set_seed(seed=2023):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(2023)


ADJ_LIST = ["badly", "poorly", "fairly", "well", "perfectly"]


class PromptLearner(nn.Module):


    def __init__(
        self,
        n_cls,
        n_ctx=16,
        ctx_init="",
        class_specific=False,
        clip_model=None
    ):
        super().__init__()

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.class_specific = class_specific
        self.clip_model = clip_model

        self.dtype = clip_model.dtype
        self.device = next(clip_model.parameters()).device

        ctx_dim = clip_model.ln_final.weight.shape[0]


        if ctx_init:
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            self.n_ctx = n_ctx

            tokenized_ctx = clip.tokenize(ctx_init).to(self.device)

            with torch.no_grad():
                embedding = clip_model.token_embedding(tokenized_ctx).type(self.dtype)

            ctx_vectors = embedding[0, 1:1 + n_ctx, :].float()

        else:
            if class_specific:
                ctx_vectors = torch.empty(
                    n_cls,
                    n_ctx,
                    ctx_dim,
                    dtype=torch.float32,
                    device=self.device
                )
            else:
                ctx_vectors = torch.empty(
                    n_ctx,
                    ctx_dim,
                    dtype=torch.float32,
                    device=self.device
                )

            init.normal_(ctx_vectors, std=0.02)


        self.ctx = nn.Parameter(ctx_vectors)

    def forward(self, prompt_texts):
        """
        prompt_texts:
            list[str]，batch 中每个样本的 prompt 字段

        return:
            prompts_embedding: [B, n_cls, L, dim]
            tokenized_prompts: [B, n_cls, L]
        """

        if isinstance(prompt_texts, str):
            prompt_texts = [prompt_texts]

        B = len(prompt_texts)

        all_prompts = []

        for p in prompt_texts:
            p = str(p)

            for adj in ADJ_LIST:
                ctx_placeholder = " ".join(["X"] * self.n_ctx)

                text = f"{ctx_placeholder} {p} {adj}."
                all_prompts.append(text)


        tokenized_prompts = clip.tokenize(
            all_prompts,
            truncate=True
        ).to(self.device)


        with torch.no_grad():
            embedding = self.clip_model.token_embedding(tokenized_prompts).type(self.dtype)

        L = tokenized_prompts.shape[1]
        dim = embedding.shape[-1]


        embedding = embedding.reshape(B, self.n_cls, L, dim)

        prefix = embedding[:, :, :1, :]

        suffix = embedding[:, :, 1 + self.n_ctx:, :]

        ctx = self.ctx

        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).unsqueeze(0)
            ctx = ctx.expand(B, self.n_cls, -1, -1)
        else:
            ctx = ctx.unsqueeze(0)
            ctx = ctx.expand(B, -1, -1, -1)

        ctx = ctx.type(self.dtype)

        prompts_embedding = torch.cat([prefix, ctx, suffix], dim=2)

        tokenized_prompts = tokenized_prompts.reshape(B, self.n_cls, L)

        return prompts_embedding, tokenized_prompts


class CoOpTextEncoder(nn.Module):
    def __init__(
        self,
        n_ctx=16,
        ctx_init="",
        class_specific=False,
        clip_model=None
    ):
        super().__init__()

        self.prompt_learner = PromptLearner(
            n_cls=len(ADJ_LIST),
            n_ctx=n_ctx,
            ctx_init=ctx_init,
            class_specific=class_specific,
            clip_model=clip_model
        )

        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompt_texts):
        """
        prompt_texts:
            list[str]

        return:
            text_features: [B, 5, dim]
        """

        prompts, tokenized_prompts = self.prompt_learner(prompt_texts)

        B, n_cls, L, dim = prompts.shape

        prompts = prompts.reshape(B * n_cls, L, dim)
        tokenized_prompts = tokenized_prompts.reshape(B * n_cls, L)

        pos_emb = self.positional_embedding[:L, :].to(prompts.device).type(self.dtype)

        x = prompts + pos_emb
        x = x.permute(1, 0, 2)    
        x = self.transformer(x)
        x = x.permute(1, 0, 2)     

        x = self.ln_final(x).type(self.dtype)

        eot_idx = tokenized_prompts.argmax(dim=-1)
        x = x[torch.arange(x.shape[0], device=x.device), eot_idx]
        x = x @ self.text_projection

        x = x.reshape(B, n_cls, -1)

        return x



class Config:
    dataset_root = "/home1/hql/IQA_Database/iqadatabase/iqadataset/data/AGIQA-3K"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clip_model, preprocess = clip.load(
        "ViT-B/32",
        device=device,
        download_root="./clip_model"
    )


    coop_n_ctx = 16
    coop_ctx_init = ""
    coop_cls_spec = False

    coop_text_encoder = CoOpTextEncoder(
        n_ctx=coop_n_ctx,
        ctx_init=coop_ctx_init,
        class_specific=coop_cls_spec,
        clip_model=clip_model
    ).to(device)

    batch_size = 8
    epochs = 70
    lr = 1e-4
    wd = 0.001

    patch_count = 32
    patch_dim = 128
    patch_num_scales = 3


config = Config()


def freeze_clip_and_enable_ctx_training():


    for p in config.clip_model.parameters():
        p.requires_grad = False


    for p in config.coop_text_encoder.parameters():
        p.requires_grad = False


    config.coop_text_encoder.prompt_learner.ctx.requires_grad = True

    config.clip_model.eval()
    config.coop_text_encoder.train()

    print("ctx dtype:", config.coop_text_encoder.prompt_learner.ctx.dtype)
    print("ctx requires_grad:", config.coop_text_encoder.prompt_learner.ctx.requires_grad)


freeze_clip_and_enable_ctx_training()


class CrossAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=8, dropout=0.1):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.ln = nn.LayerNorm(embed_dim)

    def forward(self, query, key, value):
        with autocast(enabled=False):
            query = query.to(torch.float32)
            key = key.to(torch.float32)
            value = value.to(torch.float32)

            out, _ = self.attn(query, key, value)

        return self.ln(query + out)


class AIGDataset(Dataset):
    def __init__(self, df, root, patch_count=32, patch_dim=128):
        self.df = df.reset_index(drop=True)
        self.root = root
        self.patch_count = patch_count
        self.patch_dim = patch_dim

        self.sampler = PatchSampler(
            diff_pow=1,
            perturbed_amount=0.2,
            grid_type=GRID_TYPE_PERTURBED,
        )

    def __len__(self):
        return len(self.df)

    def _get_patches(self, pil_img):
        img_np = np.array(pil_img).astype(np.float32) / 255.0
        tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).float()

        patches_data, pos, scales = get_iqa_patches(
            imgs=[pil_img],
            tensors=[tensor],
            patch_count=self.patch_count,
            patch_dim=self.patch_dim,
            patch_sampler=self.sampler,
            patch_num_scales=config.patch_num_scales,
        )

        patches_data = patches_data[0]
        pos = pos[0]

        if scales is not None:
            scales = scales[0]
        else:
            scales = torch.zeros(
                patches_data.shape[0],
                dtype=torch.long
            )

        patch_imgs = []

        for p in patches_data:
            p_img = Image.fromarray(
                (p.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            )
            patch_imgs.append(config.preprocess(p_img))

        return torch.stack(patch_imgs), pos, scales

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = os.path.join(self.root, "Image", "all", row["name"])
        pil_img = Image.open(img_path).convert("RGB")


        prompt = str(row["prompt"])

        mos = float(row["mos_align"])

        global_img = config.preprocess(pil_img).unsqueeze(0)


        patch_imgs, patch_pos, patch_scales = self._get_patches(pil_img)


        all_imgs = torch.cat([global_img, patch_imgs], dim=0)

        return {
            "prompt": prompt,
            "all_imgs": all_imgs,
            "mos": torch.tensor(mos, dtype=torch.float32),
            "patch_pos": patch_pos,
            "patch_scales": patch_scales,
        }

def collate_fn(batch):
    prompts = [b["prompt"] for b in batch]

    all_imgs = torch.cat([b["all_imgs"] for b in batch], dim=0)
    mos = torch.stack([b["mos"] for b in batch])

    patch_pos = torch.stack([b["patch_pos"] for b in batch])
    patch_scales = torch.stack([b["patch_scales"] for b in batch])

    return {
        "prompts": prompts,
        "all_imgs": all_imgs,
        "mos": mos,
        "patch_pos": patch_pos,
        "patch_scales": patch_scales,
    }



class IQAHead(nn.Module):
    def __init__(self, d, patch_count):
        super().__init__()

        self.patch_count = patch_count

        self.cross1 = CrossAttention(d, num_heads=8)

        self.cross2 = CrossAttention(d, num_heads=8)

        self.fc = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.ReLU(),
            nn.Linear(d // 2, 1),
        )

    def forward(self, full_feats, patch_feats, text_feats):

        full_feats = full_feats.to(torch.float32)
        patch_feats = patch_feats.to(torch.float32)
        text_feats = text_feats.to(torch.float32)

        global_feat = full_feats.unsqueeze(1)

        fused = self.cross1(global_feat, patch_feats, patch_feats)

        fused = self.cross2(fused, text_feats, text_feats)

        pred = self.fc(fused.squeeze(1)).squeeze(-1)

        return pred


def train_val(model, train_loader, val_loader, device, log_path=None):

    trainable_params = list(model.parameters()) + [
        config.coop_text_encoder.prompt_learner.ctx
    ]

    optimizer = AdamW(
        trainable_params,
        lr=config.lr,
        weight_decay=config.wd
    )

    criterion = nn.L1Loss()
    scaler = GradScaler()

    best_plcc = -1.0
    best_srcc = -1.0
    best_epoch = -1
    best_metric = -np.inf
    best_state = None

    patience_counter = 0
    patience_limit = 10

    epoch_file = None

    if log_path is not None:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        epoch_file = open(log_path, "w")
        epoch_file.write("epoch\tloss\tPLCC\tSRCC\n")
        epoch_file.flush()

    for epoch in range(config.epochs):

        model.train()
        config.coop_text_encoder.train()
        config.clip_model.eval()

        running_loss = 0.0

        for batch in tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{config.epochs} (train)"
        ):
            prompts = batch["prompts"]
            all_imgs = batch["all_imgs"].to(device)
            mos = batch["mos"].to(device)

            B = len(prompts)
            N = config.patch_count


            with torch.no_grad():
                with autocast():
                    vis_feat = config.clip_model.encode_image(all_imgs)
                    vis_feat = vis_feat.reshape(B, 1 + N, -1)


            with autocast():
                txt_feat = config.coop_text_encoder(prompts)  # [B, 5, D]

                pred = model(
                    full_feats=vis_feat[:, 0],
                    patch_feats=vis_feat[:, 1:],
                    text_feats=txt_feat
                )

                loss = criterion(pred, mos)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()


        model.eval()
        config.coop_text_encoder.eval()
        config.clip_model.eval()

        preds = []
        labels = []

        with torch.no_grad():
            for batch in tqdm(
                val_loader,
                desc=f"Epoch {epoch + 1}/{config.epochs} (val)"
            ):
                prompts = batch["prompts"]
                all_imgs = batch["all_imgs"].to(device)
                mos = batch["mos"].to(device)

                B = len(prompts)
                N = config.patch_count

                with autocast():
                    vis_feat = config.clip_model.encode_image(all_imgs)
                    vis_feat = vis_feat.reshape(B, 1 + N, -1)

                    txt_feat = config.coop_text_encoder(prompts)  # [B, 5, D]

                    pred = model(
                        full_feats=vis_feat[:, 0],
                        patch_feats=vis_feat[:, 1:],
                        text_feats=txt_feat
                    )

                preds.extend(pred.detach().cpu().numpy())
                labels.extend(mos.detach().cpu().numpy())

        try:
            plcc = pearsonr(preds, labels)[0]
            if np.isnan(plcc):
                plcc = 0.0
        except Exception:
            plcc = 0.0

        try:
            srcc = spearmanr(preds, labels)[0]
            if srcc is None or np.isnan(srcc):
                srcc = 0.0
        except Exception:
            srcc = 0.0

        avg_loss = running_loss / max(1, len(train_loader))

        print(
            f"Epoch {epoch + 1}: "
            f"loss={avg_loss:.4f}  "
            f"PLCC={plcc:.4f}  "
            f"SRCC={srcc:.4f}"
        )

        if epoch_file is not None:
            epoch_file.write(
                f"{epoch + 1}\t{avg_loss:.4f}\t{plcc:.4f}\t{srcc:.4f}\n"
            )
            epoch_file.flush()

        metric = (plcc + srcc) / 2.0

        if metric > best_metric + 1e-4:
            best_metric = metric
            best_plcc = plcc
            best_srcc = srcc
            best_epoch = epoch + 1
            patience_counter = 0

            best_state = {
                "iqa_head": copy.deepcopy(model.state_dict()),
                "coop_text_encoder": copy.deepcopy(
                    config.coop_text_encoder.state_dict()
                ),
            }

        else:
            patience_counter += 1

            if patience_counter >= patience_limit:
                print(
                    f"Early stopping at epoch {epoch + 1} "
                    f"(best epoch={best_epoch})"
                )
                break

    if epoch_file is not None:
        epoch_file.close()

    print(
        f"Session Best → "
        f"PLCC={best_plcc:.4f}  "
        f"SRCC={best_srcc:.4f} "
        f"(epoch={best_epoch})"
    )

    return best_plcc, best_srcc, best_state



def run_sessions():
    d = config.clip_model.visual.output_dim

    split_dir = "/home1/hql/AIGC/Database/AGIQA-3K/align"
    os.makedirs(split_dir, exist_ok=True)


    train_csv = os.path.join(split_dir, "train.csv")
    test_csv = os.path.join(split_dir, "val.csv")

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    print(
        f"Dataset split done: "
        f"train={len(train_df)}, val={len(test_df)}"
    )

    model = IQAHead(d, config.patch_count).to(config.device)

    train_ds = AIGDataset(
        train_df,
        config.dataset_root,
        config.patch_count,
        config.patch_dim
    )

    test_ds = AIGDataset(
        test_df,
        config.dataset_root,
        config.patch_count,
        config.patch_dim
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )

    best_plcc, best_srcc, best_state = train_val(
        model,
        train_loader,
        test_loader,
        config.device
    )

    save_dir = "./checkpoints_coop_ctx_prompt/AGIQA-3K/align"
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, "best_model.pth")
    torch.save(best_state, save_path)

    print(f"\nBest model saved to: {save_path}")
    print(f"Single Session → PLCC={best_plcc:.4f}  SRCC={best_srcc:.4f}")

    return best_plcc, best_srcc


if __name__ == "__main__":
    run_sessions()
