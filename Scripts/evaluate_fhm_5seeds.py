import os
import glob
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    CLIPModel,
    CLIPProcessor,
    AutoTokenizer,
    AutoModel,
    DetrImageProcessor,
    DetrForObjectDetection,
    BlipProcessor,
    BlipForConditionalGeneration,
)

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
)

# ==============================================================================
# 1. GLOBAL HYPERPARAMETERS & FHM PATHS
# ==============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

BASE_CONFIG = {
    "seeds": [42, 100, 2026, 777, 1234],   # Same 5 seeds as Harm-P & Harm-C
    "batch_size": 64,
    "epochs": 25,
    "baseline_lr": 0.001,                  # Exact MOMENTA learning rate
    "rgcl_lr": 0.0005,                     # Stabilized learning rate for joint BCE + RGCL
    "weight_decay": 1e-5,
    "rgcl_lambda": 0.2,                    # Balances L_BCE and L_RGCL gradients
    "rgcl_temp": 0.1,                      # InfoNCE temperature scaling
    "knn_k": 10,                           # Top-K neighbors for RGCL KNN majority voting
    "decimal_places": 4,                   # Uniform 4-decimal precision
    "fhm_root": str(Path(os.getenv("FHM_DATA_ROOT", PROJECT_ROOT / "data" / "FHM")).resolve()),
    "cache_dir": str(PROJECT_ROOT / "cached_fhm_features"),
    "save_dir": str(PROJECT_ROOT / "saved_models_fhm"),
    "results_dir": str(PROJECT_ROOT / "results" / "fhm"),
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Initializing FHM 5-Seed Evaluation (MOMENTA vs. Exact RGCL) on: {device}")


# ==============================================================================
# 2. LOCAL FEATURE EXTRACTOR (CLIP + DETR/VGG-19 ROIs + BLIP/DistilRoBERTa ENT)
# ==============================================================================
def resolve_fhm_image_path(fhm_root, rel_img_path):
    """Handles both ./data/FHM/img/12345.png and ./data/FHM/img/img/12345.png layouts."""
    p1 = os.path.join(fhm_root, rel_img_path)
    if os.path.exists(p1):
        return p1
    base = os.path.basename(rel_img_path)
    p2 = os.path.join(fhm_root, "img", base)
    if os.path.exists(p2):
        return p2
    p3 = os.path.join(fhm_root, "img", "img", base)
    if os.path.exists(p3):
        return p3
    raise FileNotFoundError(f"Could not locate FHM image: {rel_img_path} inside {fhm_root}")


class LocalVGG19FC7(nn.Module):
    """Pure PyTorch VGG-19 fc7 (4096-d) feature extractor (no torchvision required)."""
    def __init__(self):
        super().__init__()
        try:
            import timm
            self.backbone = timm.create_model("vgg19", pretrained=True, num_classes=0)
            self.use_timm = True
        except ImportError:
            from transformers import AutoImageProcessor, AutoModelForImageClassification
            self.processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
            self.vit = AutoModelForImageClassification.from_pretrained("google/vit-base-patch16-224")
            self.proj = nn.Linear(768, 4096, bias=False)
            nn.init.orthogonal_(self.proj.weight)
            self.use_timm = False

    @torch.no_grad()
    def encode_crops(self, pil_crops, device):
        if self.use_timm:
            # Resize to 224x224 and normalize with ImageNet mean/std
            mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
            tensors = []
            for img in pil_crops:
                arr = np.array(img.resize((224, 224)), dtype=np.float32) / 255.0
                tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
            batch_t = (torch.stack(tensors).to(device) - mean) / std
            feats = self.backbone(batch_t)  # [M, 4096]
            return feats.mean(dim=0).cpu()
        else:
            inputs = self.processor(images=pil_crops, return_tensors="pt").to(device)
            hidden = self.vit.vit(**inputs).last_hidden_state[:, 0, :]
            feats = self.proj(hidden)
            return feats.mean(dim=0).cpu()


@torch.no_grad()
def extract_and_cache_fhm_split(split_name, jsonl_path, fhm_root, batch_size=32):
    """
    Extracts & caches all 4 MOMENTA streams using 100% local open-source models:
    1. ci:  [N, 512]  Frozen CLIP ViT-B/32 Image
    2. roi: [N, 4096] DETR top-4 object/person crops -> VGG-19 fc7
    3. ct:  [N, 512]  Frozen CLIP ViT-B/32 Text
    4. ent: [N, 768]  BLIP visual entity/scene caption -> DistilRoBERTa [CLS]
    """
    cache_dir = Path(BASE_CONFIG["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"fhm_{split_name}_local.pt"

    if cache_file.exists():
        print(f"  [Cache Hit] Loading cached FHM {split_name} tensors from {cache_file}")
        return torch.load(cache_file, map_location="cpu", weights_only=True)

    print(f"\n  [Extracting] Building local 4-stream features for FHM split '{split_name}'...")
    df = pd.read_json(jsonl_path, lines=True).reset_index(drop=True)
    assert "label" in df.columns, f"Split {split_name} has no ground-truth 'label' column!"

    img_paths = [resolve_fhm_image_path(fhm_root, p) for p in df["img"]]
    texts = [str(t) for t in df["text"]]
    labels = torch.tensor(df["label"].astype(int).values, dtype=torch.float32)

    # Load local pretrained extractors once
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    detr_proc = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
    detr_model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50").to(device).eval()
    roi_encoder = LocalVGG19FC7().to(device).eval()

    blip_proc = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
    blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large").to(device).eval()

    drob_tok = AutoTokenizer.from_pretrained("distilroberta-base")
    drob_model = AutoModel.from_pretrained("distilroberta-base").to(device).eval()

    ci_list, ct_list, roi_list, ent_list = [], [], [], []
    total = len(df)

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        imgs = [Image.open(p).convert("RGB") for p in img_paths[start:end]]

        # 1. Global CLIP Image & Text (512-d each)
        clip_in = clip_proc(
            text=texts[start:end],
            images=imgs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to(device)
        img_out = clip_model.get_image_features(pixel_values=clip_in["pixel_values"])
        txt_out = clip_model.get_text_features(
            input_ids=clip_in["input_ids"],
            attention_mask=clip_in["attention_mask"],
        )
        ci_vec = img_out if isinstance(img_out, torch.Tensor) else img_out.pooler_output
        ct_vec = txt_out if isinstance(txt_out, torch.Tensor) else txt_out.pooler_output
        ci_list.append(ci_vec.float().cpu())
        ct_list.append(ct_vec.float().cpu())

        # 2. Local Object/Person ROIs via DETR + VGG-19 fc7 (4096-d)
        detr_in = detr_proc(images=imgs, return_tensors="pt").to(device)
        detr_out = detr_model(**detr_in)
        target_sizes = torch.tensor([img.size[::-1] for img in imgs], device=device)
        detr_results = detr_proc.post_process_object_detection(
            detr_out, target_sizes=target_sizes, threshold=0.5
        )
        for img, res in zip(imgs, detr_results):
            w, h = img.size
            boxes = res["boxes"][:4].cpu().tolist()
            crops = []
            for box in boxes:
                x1, y1, x2, y2 = max(0, int(box[0])), max(0, int(box[1])), min(w, int(box[2])), min(h, int(box[3]))
                if x2 > x1 + 4 and y2 > y1 + 4:
                    crops.append(img.crop((x1, y1, x2, y2)))
            if not crops:
                crops = [img]  # Fallback to whole image if no confident object detected
            roi_list.append(roi_encoder.encode_crops(crops, device))

        # 3. Local Visual Entity/Scene Context via BLIP + DistilRoBERTa (768-d)
        blip_in = blip_proc(images=imgs, return_tensors="pt").to(device)
        gen_ids = blip_model.generate(**blip_in, max_new_tokens=30)
        visual_descs = blip_proc.batch_decode(gen_ids, skip_special_tokens=True)

        ent_in = drob_tok(
            visual_descs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        ).to(device)
        ent_vec = drob_model(**ent_in).last_hidden_state[:, 0, :]
        ent_list.append(ent_vec.float().cpu())

        if (end % (batch_size * 10) == 0) or (end == total):
            print(f"    Processed {end}/{total} memes for '{split_name}'...")

    data_dict = {
        "ci": torch.cat(ci_list, dim=0),
        "roi": torch.stack(roi_list, dim=0),
        "ct": torch.cat(ct_list, dim=0),
        "ent": torch.cat(ent_list, dim=0),
        "labels": labels,
    }
    torch.save(data_dict, cache_file)
    print(f"  [Cached] Saved {cache_file}")
    return data_dict


class FHMDataset(Dataset):
    def __init__(self, data_dict):
        self.ci = data_dict["ci"].float()
        self.roi = data_dict["roi"].float()
        self.ct = data_dict["ct"].float()
        self.ent = data_dict["ent"].float()
        self.labels = data_dict["labels"].float()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "idx": idx,
            "ci": self.ci[idx],
            "roi": self.roi[idx],
            "ct": self.ct[idx],
            "ent": self.ent[idx],
            "label": self.labels[idx],
        }


# ==============================================================================
# 3. EXACT SAME MOMENTA + RGCL ARCHITECTURE AS HARM-P & HARM-C
# ==============================================================================
class MOMENTAWithRGCL(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense_vgg_1024 = nn.Linear(4096, 1024)
        self.dense_vgg_512 = nn.Linear(1024, 512)
        self.drop20 = nn.Dropout(p=0.2)
        self.drop5 = nn.Dropout(p=0.05)
        self.dense_drob_512 = nn.Linear(768, 512)

        self.gen_key_L1 = nn.Linear(512, 256)
        self.gen_query_L1 = nn.Linear(512, 256)
        self.gen_key_L2 = nn.Linear(512, 256)
        self.gen_query_L2 = nn.Linear(512, 256)
        self.gen_key_L3 = nn.Linear(512, 256)
        self.gen_query_L3 = nn.Linear(512, 256)

        self.soft = nn.Softmax(dim=1)
        self.project_dense_512a = nn.Linear(1024, 512)
        self.project_dense_512b = nn.Linear(1024, 512)
        self.project_dense_512c = nn.Linear(1024, 512)

        # MOMENTA Classification Head
        self.fc_out = nn.Linear(512, 256)
        self.out = nn.Linear(256, 1)

        # RGCL Contrastive Projection Head
        self.rgcl_proj = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
        )

    def _attention_fuse(self, vec1, vec2, query_layer, key_layer, proj_layer):
        q1, k1 = F.relu(query_layer(vec1)), F.relu(key_layer(vec1))
        q2, k2 = F.relu(query_layer(vec2)), F.relu(key_layer(vec2))

        score1 = torch.bmm(q1.unsqueeze(1), k2.unsqueeze(2)).view(-1, 1)
        score2 = torch.bmm(q2.unsqueeze(1), k1.unsqueeze(2)).view(-1, 1)

        weights = self.soft(torch.cat((score1, score2), dim=1))
        wtd_1 = vec1 * weights[:, 0:1]
        wtd_2 = vec2 * weights[:, 1:2]
        return F.relu(proj_layer(torch.cat((wtd_1, wtd_2), dim=1)))

    def forward(self, in_CI, in_VGG, in_CT, in_Drob):
        vgg_feat = self.drop20(F.relu(self.dense_vgg_512(self.drop20(F.relu(self.dense_vgg_1024(in_VGG))))))
        drob_feat = self.drop5(F.relu(self.dense_drob_512(in_Drob)))

        out_img = self._attention_fuse(vgg_feat, in_CI, self.gen_query_L1, self.gen_key_L1, self.project_dense_512a)
        out_txt = self._attention_fuse(drob_feat, in_CT, self.gen_query_L2, self.gen_key_L2, self.project_dense_512b)
        out_cmaf = self._attention_fuse(out_img, out_txt, self.gen_query_L3, self.gen_key_L3, self.project_dense_512c)

        clf_hidden = F.relu(self.fc_out(out_cmaf))
        prob = torch.sigmoid(self.out(clf_hidden)).view(-1)
        g_emb = self.rgcl_proj(out_cmaf)
        return prob, g_emb


# ==============================================================================
# 4. EXACT RGCL MEMORY BANK, MINING & SYNCHRONIZED LOSS
# ==============================================================================
@torch.no_grad()
def build_rgcl_memory_bank(model, loader_eval):
    model.eval()
    embs, labels, indices = [], [], []
    for batch in loader_eval:
        _, g_emb = model(
            batch["ci"].to(device),
            batch["roi"].to(device),
            batch["ct"].to(device),
            batch["ent"].to(device),
        )
        embs.append(F.normalize(g_emb, p=2, dim=1))
        labels.append(batch["label"].to(device))
        indices.append(batch["idx"].to(device))
    return torch.cat(embs, dim=0), torch.cat(labels, dim=0), torch.cat(indices, dim=0)


def compute_exact_rgcl_loss(
    model,
    train_ds,
    anchor_g,
    anchor_labels,
    anchor_indices,
    bank_g,
    bank_labels,
    bank_indices,
    temp=0.1,
):
    z_anchor = F.normalize(anchor_g, p=2, dim=1)
    sim_bank = torch.matmul(z_anchor.detach(), bank_g.T)

    same_label = anchor_labels.unsqueeze(1) == bank_labels.unsqueeze(0)
    diff_label = ~same_label
    not_self = anchor_indices.unsqueeze(1) != bank_indices.unsqueeze(0)

    pos_idx = sim_bank.masked_fill(~(same_label & not_self), -1e9).argmax(dim=1).cpu()
    neg_idx = sim_bank.masked_fill(~diff_label, -1e9).argmax(dim=1).cpu()

    _, pos_g = model(
        train_ds.ci[pos_idx].to(device),
        train_ds.roi[pos_idx].to(device),
        train_ds.ct[pos_idx].to(device),
        train_ds.ent[pos_idx].to(device),
    )
    _, neg_g = model(
        train_ds.ci[neg_idx].to(device),
        train_ds.roi[neg_idx].to(device),
        train_ds.ct[neg_idx].to(device),
        train_ds.ent[neg_idx].to(device),
    )

    z_pos = F.normalize(pos_g, p=2, dim=1)
    z_neg = F.normalize(neg_g, p=2, dim=1)

    pos_sim = torch.sum(z_anchor * z_pos, dim=1, keepdim=True)
    hard_neg_sim = torch.sum(z_anchor * z_neg, dim=1, keepdim=True)

    in_batch_sim = torch.matmul(z_anchor, z_anchor.T)
    in_batch_diff = anchor_labels.unsqueeze(1) != anchor_labels.unsqueeze(0)
    in_batch_neg_sim = in_batch_sim.masked_fill(~in_batch_diff, -1e9)

    logits = torch.cat([pos_sim, hard_neg_sim, in_batch_neg_sim], dim=1) / temp
    targets = torch.zeros(z_anchor.size(0), dtype=torch.long, device=device)
    return F.cross_entropy(logits, targets)


# ==============================================================================
# 5. METRICS & DUAL INFERENCE (CLASSIFIER & KNN K=10)
# ==============================================================================
def compute_metrics(y_true, y_prob):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(y_true, y_pred) * 100.0
    auroc = roc_auc_score(y_true, y_prob) * 100.0
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0
    mmae = np.mean([
        np.mean(np.abs(y_true[y_true == c] - y_pred[y_true == c]))
        for c in [0, 1] if np.any(y_true == c)
    ])

    return {
        "Accuracy (%)": float(acc),
        "AUROC (%)": float(auroc),
        "Macro-F1 (%)": float(macro_f1),
        "MMAE": float(mmae),
    }


@torch.no_grad()
def evaluate_model(model, loader, bank_g=None, bank_labels=None, knn_k=10):
    model.eval()
    all_labels, all_clf_probs, all_knn_probs = [], [], []

    if bank_g is not None and bank_labels is not None:
        signed_bank_labels = torch.where(bank_labels == 1, 1.0, -1.0)

    for batch in loader:
        probs, g_emb = model(
            batch["ci"].to(device),
            batch["roi"].to(device),
            batch["ct"].to(device),
            batch["ent"].to(device),
        )
        all_labels.extend(batch["label"].cpu().numpy())
        all_clf_probs.extend(probs.cpu().numpy())

        if bank_g is not None and bank_labels is not None:
            z_norm = F.normalize(g_emb, p=2, dim=1)
            sim = torch.matmul(z_norm, bank_g.T)
            topk_sim, topk_idx = torch.topk(sim, k=knn_k, dim=1)
            topk_signed_y = signed_bank_labels[topk_idx]
            weighted_votes = (topk_signed_y * topk_sim).sum(dim=1)
            knn_probs = torch.sigmoid(weighted_votes)
            all_knn_probs.extend(knn_probs.cpu().numpy())

    clf_metrics = compute_metrics(all_labels, all_clf_probs)
    knn_metrics = compute_metrics(all_labels, all_knn_probs) if all_knn_probs else None
    return clf_metrics, knn_metrics


# ==============================================================================
# 6. SINGLE-SEED RUNNER (SELECTS BEST CHECKPOINT VIA DEV_SEEN AUROC)
# ==============================================================================
def run_single_seed(seed, train_ds, val_ds, test_seen_ds, test_unseen_ds=None, use_rgcl=False):
    set_seed(seed)
    mode_tag = "with_RGCL" if use_rgcl else "without_CL"
    save_dir = Path(BASE_CONFIG["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    chk_path = save_dir / f"best_MOMENTA_FHM_seed{seed}_{mode_tag}.pt"

    g_loader = torch.Generator()
    g_loader.manual_seed(seed)

    train_loader = DataLoader(train_ds, batch_size=BASE_CONFIG["batch_size"], shuffle=True, generator=g_loader)
    train_eval_loader = DataLoader(train_ds, batch_size=BASE_CONFIG["batch_size"], shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=BASE_CONFIG["batch_size"], shuffle=False)
    test_seen_loader = DataLoader(test_seen_ds, batch_size=BASE_CONFIG["batch_size"], shuffle=False)
    test_unseen_loader = (
        DataLoader(test_unseen_ds, batch_size=BASE_CONFIG["batch_size"], shuffle=False)
        if test_unseen_ds is not None else None
    )

    model = MOMENTAWithRGCL().to(device)
    lr = BASE_CONFIG["rgcl_lr"] if use_rgcl else BASE_CONFIG["baseline_lr"]
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=BASE_CONFIG["weight_decay"],
    )
    bce_criterion = nn.BCELoss()

    # FHM standard model selection monitors validation AUROC on dev_seen
    best_val_auroc = -1.0

    for epoch in range(BASE_CONFIG["epochs"]):
        if use_rgcl:
            bank_g, bank_labels, bank_indices = build_rgcl_memory_bank(model, train_eval_loader)

        model.train()
        for batch in train_loader:
            ci = batch["ci"].to(device)
            roi = batch["roi"].to(device)
            ct = batch["ct"].to(device)
            ent = batch["ent"].to(device)
            labels = batch["label"].to(device)
            indices = batch["idx"].to(device)

            optimizer.zero_grad()
            probs, g_emb = model(ci, roi, ct, ent)

            loss_bce = bce_criterion(probs, labels)
            if use_rgcl:
                loss_rgcl = compute_exact_rgcl_loss(
                    model, train_ds, g_emb, labels, indices,
                    bank_g, bank_labels, bank_indices,
                    temp=BASE_CONFIG["rgcl_temp"],
                )
                loss = loss_bce + BASE_CONFIG["rgcl_lambda"] * loss_rgcl
            else:
                loss = loss_bce

            loss.backward()
            optimizer.step()

        val_metrics, _ = evaluate_model(model, val_loader)
        if val_metrics["AUROC (%)"] >= best_val_auroc:
            best_val_auroc = val_metrics["AUROC (%)"]
            torch.save(model.state_dict(), chk_path)

    model.load_state_dict(torch.load(chk_path, map_location=device, weights_only=True))

    if use_rgcl:
        final_bank_g, final_bank_labels, _ = build_rgcl_memory_bank(model, train_eval_loader)
        seen_clf, seen_knn = evaluate_model(
            model, test_seen_loader, bank_g=final_bank_g, bank_labels=final_bank_labels, knn_k=BASE_CONFIG["knn_k"]
        )
        unseen_clf, unseen_knn = (
            evaluate_model(model, test_unseen_loader, bank_g=final_bank_g, bank_labels=final_bank_labels, knn_k=BASE_CONFIG["knn_k"])
            if test_unseen_loader is not None else (None, None)
        )
        return (seen_clf, seen_knn), (unseen_clf, unseen_knn)
    else:
        seen_clf, _ = evaluate_model(model, test_seen_loader)
        unseen_clf, _ = evaluate_model(model, test_unseen_loader) if test_unseen_loader is not None else (None, None)
        return (seen_clf, None), (unseen_clf, None)


# ==============================================================================
# 7. MAIN 5-SEED EXECUTION & CSV EXPORT (TEST_SEEN & TEST_UNSEEN)
# ==============================================================================
def build_summary_table(split_label, rec_no_cl, rec_rgcl_clf, rec_rgcl_knn):
    metric_names = ["Accuracy (%)", "AUROC (%)", "Macro-F1 (%)", "MMAE"]
    dec = BASE_CONFIG["decimal_places"]

    def fmt(records, m):
        vals = np.array([r[m] for r in records], dtype=float)
        return f"{np.mean(vals):.{dec}f} ± {np.std(vals, ddof=1):.{dec}f}"

    return pd.DataFrame({
        "Split": [split_label] * len(metric_names),
        "Metric": metric_names,
        "Without CL (MOMENTA)": [fmt(rec_no_cl, m) for m in metric_names],
        "With RGCL (Classifier Head)": [fmt(rec_rgcl_clf, m) for m in metric_names],
        f"With RGCL (KNN K={BASE_CONFIG['knn_k']} Head)": [fmt(rec_rgcl_knn, m) for m in metric_names],
    })


if __name__ == "__main__":
    fhm_root = BASE_CONFIG["fhm_root"]
    train_dict = extract_and_cache_fhm_split("train", os.path.join(fhm_root, "train.jsonl"), fhm_root)
    dev_dict   = extract_and_cache_fhm_split("dev_seen", os.path.join(fhm_root, "dev_seen.jsonl"), fhm_root)
    seen_dict  = extract_and_cache_fhm_split("test_seen", os.path.join(fhm_root, "test_seen.jsonl"), fhm_root)

    unseen_path = os.path.join(fhm_root, "test_unseen.jsonl")
    has_unseen = os.path.exists(unseen_path)
    unseen_dict = extract_and_cache_fhm_split("test_unseen", unseen_path, fhm_root) if has_unseen else None

    train_ds = FHMDataset(train_dict)
    val_ds = FHMDataset(dev_dict)
    test_seen_ds = FHMDataset(seen_dict)
    test_unseen_ds = FHMDataset(unseen_dict) if has_unseen else None

    print(f"\nFHM Dataset Loaded: Train={len(train_ds)}, Dev_Seen={len(val_ds)}, Test_Seen={len(test_seen_ds)}"
          + (f", Test_Unseen={len(test_unseen_ds)}" if has_unseen else ""))

    seen_no_cl, seen_rgcl_clf, seen_rgcl_knn = [], [], []
    unseen_no_cl, unseen_rgcl_clf, unseen_rgcl_knn = [], [], []
    raw_rows = []
    metric_names = ["Accuracy (%)", "AUROC (%)", "Macro-F1 (%)", "MMAE"]
    dec = BASE_CONFIG["decimal_places"]

    for seed in BASE_CONFIG["seeds"]:
        (s_nocl, _), (u_nocl, _) = run_single_seed(seed, train_ds, val_ds, test_seen_ds, test_unseen_ds, use_rgcl=False)
        (s_clf, s_knn), (u_clf, u_knn) = run_single_seed(seed, train_ds, val_ds, test_seen_ds, test_unseen_ds, use_rgcl=True)

        seen_no_cl.append(s_nocl)
        seen_rgcl_clf.append(s_clf)
        seen_rgcl_knn.append(s_knn)

        print(
            f"[Seed {seed:4d} | FHM Test_Seen] "
            f"No-CL Acc: {s_nocl['Accuracy (%)']:.{dec}f}% (AUC: {s_nocl['AUROC (%)']:.{dec}f}%) | "
            f"RGCL-Clf Acc: {s_clf['Accuracy (%)']:.{dec}f}% (AUC: {s_clf['AUROC (%)']:.{dec}f}%) | "
            f"RGCL-KNN Acc: {s_knn['Accuracy (%)']:.{dec}f}% (AUC: {s_knn['AUROC (%)']:.{dec}f}%)"
        )

        for method_label, res_dict in [
            ("Without CL (MOMENTA)", s_nocl),
            ("With RGCL (Classifier Head)", s_clf),
            (f"With RGCL (KNN K={BASE_CONFIG['knn_k']} Head)", s_knn),
        ]:
            raw_rows.append({"Split": "FHM Test_Seen", "Seed": seed, "Method": method_label, **{m: round(res_dict[m], dec) for m in metric_names}})

        if has_unseen:
            unseen_no_cl.append(u_nocl)
            unseen_rgcl_clf.append(u_clf)
            unseen_rgcl_knn.append(u_knn)
            for method_label, res_dict in [
                ("Without CL (MOMENTA)", u_nocl),
                ("With RGCL (Classifier Head)", u_clf),
                (f"With RGCL (KNN K={BASE_CONFIG['knn_k']} Head)", u_knn),
            ]:
                raw_rows.append({"Split": "FHM Test_Unseen", "Seed": seed, "Method": method_label, **{m: round(res_dict[m], dec) for m in metric_names}})

    results_dir = Path(BASE_CONFIG["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(raw_rows).to_csv(results_dir / "fhm_5seeds_raw.csv", index=False)

    df_seen_summary = build_summary_table("FHM Test_Seen (1,000)", seen_no_cl, seen_rgcl_clf, seen_rgcl_knn)
    df_seen_summary.drop(columns=["Split"]).to_csv(results_dir / "fhm_test_seen_5seeds_summary.csv", index=False)

    print("\n\n" + "=" * 115)
    print("TABLE 1: FACEBOOK HATEFUL MEMES (FHM Test_Seen | 5-Seed Mean ± Std) — SIDE-BY-SIDE COMPARISON")
    print("=" * 115)
    print(df_seen_summary.drop(columns=["Split"]).to_string(index=False))

    if has_unseen:
        df_unseen_summary = build_summary_table("FHM Test_Unseen (2,000)", unseen_no_cl, unseen_rgcl_clf, unseen_rgcl_knn)
        df_unseen_summary.drop(columns=["Split"]).to_csv(results_dir / "fhm_test_unseen_5seeds_summary.csv", index=False)
        pd.concat([df_seen_summary, df_unseen_summary], ignore_index=True).to_csv(results_dir / "fhm_all_splits_5seeds_summary.csv", index=False)

        print("\n\n" + "=" * 115)
        print("TABLE 2: FACEBOOK HATEFUL MEMES (FHM Test_Unseen | 5-Seed Mean ± Std) — SIDE-BY-SIDE COMPARISON")
        print("=" * 115)
        print(df_unseen_summary.drop(columns=["Split"]).to_string(index=False))
    print("=" * 115)