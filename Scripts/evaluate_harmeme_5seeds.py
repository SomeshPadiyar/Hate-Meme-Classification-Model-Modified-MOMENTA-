# Using 5 seeds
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
from transformers import CLIPModel, CLIPProcessor

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
)

# ==============================================================================
# 1. GLOBAL HYPERPARAMETERS & 5 RANDOM SEEDS CONFIGURATION
# ==============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
REF_DATA_ROOT = Path(os.getenv("HARMEME_DATA_ROOT", PROJECT_ROOT / "data" / "HarMeme")).resolve()

BASE_CONFIG = {
    "seeds": [42, 100, 2026, 777, 1234],   # 5 independent seeds for statistical stability
    "batch_size": 64,
    "epochs": 25,
    "baseline_lr": 0.001,                  # Exact MOMENTA paper learning rate (1e-3)
    "rgcl_lr": 0.0005,                     # Stabilized learning rate for joint BCE + RGCL
    "weight_decay": 1e-5,
    "rgcl_lambda": 0.2,                    # Balances L_BCE and L_RGCL gradients
    "rgcl_temp": 0.1,                      # InfoNCE temperature scaling
    "knn_k": 10,                           # Top-K neighbors for RGCL KNN majority voting (K=10)
    "decimal_places": 4,                   # Uniform 4-decimal precision across all tables & CSVs
    "save_dir": str(PROJECT_ROOT / "saved_models_5seeds"),
    "results_dir": str(PROJECT_ROOT / "results" / "harmeme"),
    "cache_dir": str(PROJECT_ROOT / "cached_v0_clip"),
}

DATASET_PATHS = {
    "harm_p": {
        "name": "US Politics (Harm-P | HarMeme_V0)",
        "images_dir": str(REF_DATA_ROOT / "HarMeme_Images" / "harmeme_images_us_pol"),
        "jsonl_base_dir": str(REF_DATA_ROOT / "HarMeme_V0" / "HarMeme_V0_DataFiles_USPolitics" / "datasets"),
        "roi_dir": str(REF_DATA_ROOT / "harmeme_ROI_MOMENTA" / "pol"),
        "ent_dir": str(REF_DATA_ROOT / "harmeme_ENT_MOMENTA" / "pol"),
    },
    "harm_c": {
        "name": "COVID-19 (Harm-C | HarMeme_V0)",
        "images_dir": str(REF_DATA_ROOT / "HarMeme_Images" / "harmeme_images_covid_19"),
        "jsonl_base_dir": str(REF_DATA_ROOT / "HarMeme_V0" / "HarMeme_V0_DataFiles_Covid19" / "datasets"),
        "roi_dir": str(REF_DATA_ROOT / "harmeme_ROI_MOMENTA" / "cov"),
        "ent_dir": str(REF_DATA_ROOT / "harmeme_ENT_MOMENTA" / "cov"),
    },
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Initializing 5-Seed Statistical Evaluation on: {device}")
print(f"Seeds: {BASE_CONFIG['seeds']}")


# ==============================================================================
# 2. FILE RESOLVER & DETERMINISTIC CLIP FEATURE CACHING
# ==============================================================================
def find_file(base_dir, keyword, ext, exclude_keywords=("target", "tgt")):
    matches = glob.glob(os.path.join(base_dir, "**", f"*{keyword}*{ext}"), recursive=True)
    filtered = [m for m in matches if not any(ex in m.lower() for ex in exclude_keywords)]
    candidates = filtered if filtered else matches
    if not candidates:
        raise FileNotFoundError(f"Could not find '{keyword}*{ext}' inside {base_dir}")
    return candidates[0]


@torch.no_grad()
def get_or_cache_clip_features(dataset_key, split_name, jsonl_path, img_dir, batch_size=64):
    cache_dir = Path(BASE_CONFIG["cache_dir"]) / dataset_key
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{split_name}_clip.pt"

    if cache_file.exists():
        return torch.load(cache_file, map_location="cpu", weights_only=True)

    print(f"  [Caching CLIP] Extracting frozen CLIP ViT-B/32 features for {dataset_key} ({split_name})...")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    df = pd.read_json(jsonl_path, lines=True).reset_index(drop=True)
    image_paths = [os.path.join(img_dir, os.path.basename(p)) for p in df["image"]]
    texts = [str(t) for t in df["text"]]
    labels = [0 if lbl[0] == "not harmful" else 1 for lbl in df["labels"]]

    ci_list, ct_list = [], []
    for start in range(0, len(df), batch_size):
        end = min(start + batch_size, len(df))
        imgs = [Image.open(p).convert("RGB") for p in image_paths[start:end]]
        inputs = clip_proc(
            text=texts[start:end],
            images=imgs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to(device)

        img_out = clip_model.get_image_features(pixel_values=inputs["pixel_values"])
        txt_out = clip_model.get_text_features(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )
        ci_vec = img_out if isinstance(img_out, torch.Tensor) else img_out.pooler_output
        txt_vec = txt_out if isinstance(txt_out, torch.Tensor) else txt_out.pooler_output

        ci_list.append(ci_vec.float().cpu())
        ct_list.append(txt_vec.float().cpu())

    cached = {
        "ci": torch.cat(ci_list, dim=0),
        "ct": torch.cat(ct_list, dim=0),
        "labels": torch.tensor(labels, dtype=torch.float32),
    }
    torch.save(cached, cache_file)
    return cached


class HarmemeV0Dataset(Dataset):
    def __init__(self, ci_feats, roi_feats, ct_feats, ent_feats, labels):
        assert len(ci_feats) == len(roi_feats) == len(ct_feats) == len(ent_feats) == len(labels)
        self.ci = ci_feats.float()
        self.roi = roi_feats.float().cpu()
        self.ct = ct_feats.float()
        self.ent = ent_feats.float().cpu()
        self.labels = labels.float()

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
# 3. MOMENTA + UNCONSTRAINED RGCL PROJECTION HEAD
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

        # MOMENTA Classification Branch
        self.fc_out = nn.Linear(512, 256)
        self.out = nn.Linear(256, 1)

        # RGCL Contrastive Projection Branch (Linear + LayerNorm, no ReLU)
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
# 4. EXACT RGCL MEMORY BANK, DYNAMIC MINING & SYNCHRONIZED LOSS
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
# 5. METRICS & DUAL INFERENCE (CLASSIFIER HEAD & KNN K=10 HEAD)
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
# 6. SINGLE-SEED RUNNER
# ==============================================================================
def run_single_seed(dataset_key, seed, train_ds, val_ds, test_ds, use_rgcl=False):
    set_seed(seed)
    mode_tag = "with_RGCL" if use_rgcl else "without_CL"
    save_dir = Path(BASE_CONFIG["save_dir"]) / dataset_key
    save_dir.mkdir(parents=True, exist_ok=True)
    chk_path = save_dir / f"best_MOMENTA_{dataset_key}_seed{seed}_{mode_tag}.pt"

    g_loader = torch.Generator()
    g_loader.manual_seed(seed)

    train_loader = DataLoader(train_ds, batch_size=BASE_CONFIG["batch_size"], shuffle=True, generator=g_loader)
    train_eval_loader = DataLoader(train_ds, batch_size=BASE_CONFIG["batch_size"], shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=BASE_CONFIG["batch_size"], shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BASE_CONFIG["batch_size"], shuffle=False)

    model = MOMENTAWithRGCL().to(device)
    lr = BASE_CONFIG["rgcl_lr"] if use_rgcl else BASE_CONFIG["baseline_lr"]
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=BASE_CONFIG["weight_decay"],
    )
    bce_criterion = nn.BCELoss()

    best_val_acc = -1.0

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

        val_clf_metrics, _ = evaluate_model(model, val_loader)
        val_acc = val_clf_metrics["Accuracy (%)"]

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), chk_path)

    model.load_state_dict(torch.load(chk_path, map_location=device, weights_only=True))

    if use_rgcl:
        final_bank_g, final_bank_labels, _ = build_rgcl_memory_bank(model, train_eval_loader)
        clf_res, knn_res = evaluate_model(
            model, test_loader, bank_g=final_bank_g, bank_labels=final_bank_labels, knn_k=BASE_CONFIG["knn_k"]
        )
        return clf_res, knn_res
    else:
        clf_res, _ = evaluate_model(model, test_loader)
        return clf_res, None


# ==============================================================================
# 7. MULTI-SEED AGGREGATION & CSV EXPORT
# ==============================================================================
def run_5seed_experiment(dataset_key):
    ds_info = DATASET_PATHS[dataset_key]
    print(f"\n{'='*90}")
    print(f"RUNNING 5-SEED EXPERIMENT: {ds_info['name']}")
    print(f"{'='*90}")

    train_jsonl = find_file(ds_info["jsonl_base_dir"], "train", ".jsonl")
    val_jsonl   = find_file(ds_info["jsonl_base_dir"], "val", ".jsonl")
    test_jsonl  = find_file(ds_info["jsonl_base_dir"], "test", ".jsonl")

    train_ROI = torch.load(find_file(ds_info["roi_dir"], "train", ".pt"), map_location="cpu", weights_only=False)
    val_ROI   = torch.load(find_file(ds_info["roi_dir"], "val", ".pt"), map_location="cpu", weights_only=False)
    test_ROI  = torch.load(find_file(ds_info["roi_dir"], "test", ".pt"), map_location="cpu", weights_only=False)

    train_ENT = torch.load(find_file(ds_info["ent_dir"], "train", ".pt"), map_location="cpu", weights_only=False)
    val_ENT   = torch.load(find_file(ds_info["ent_dir"], "val", ".pt"), map_location="cpu", weights_only=False)
    test_ENT  = torch.load(find_file(ds_info["ent_dir"], "test", ".pt"), map_location="cpu", weights_only=False)

    tr_clip = get_or_cache_clip_features(dataset_key, "train", train_jsonl, ds_info["images_dir"], BASE_CONFIG["batch_size"])
    va_clip = get_or_cache_clip_features(dataset_key, "val",   val_jsonl,   ds_info["images_dir"], BASE_CONFIG["batch_size"])
    te_clip = get_or_cache_clip_features(dataset_key, "test",  test_jsonl,  ds_info["images_dir"], BASE_CONFIG["batch_size"])

    train_ds = HarmemeV0Dataset(tr_clip["ci"], train_ROI, tr_clip["ct"], train_ENT, tr_clip["labels"])
    val_ds   = HarmemeV0Dataset(va_clip["ci"], val_ROI,   va_clip["ct"], val_ENT,   va_clip["labels"])
    test_ds  = HarmemeV0Dataset(te_clip["ci"], test_ROI,  te_clip["ct"], test_ENT,  te_clip["labels"])

    metric_names = ["Accuracy (%)", "AUROC (%)", "Macro-F1 (%)", "MMAE"]
    dec = BASE_CONFIG["decimal_places"]

    records_no_cl, records_rgcl_clf, records_rgcl_knn = [], [], []
    raw_rows = []

    for seed in BASE_CONFIG["seeds"]:
        no_cl_res, _ = run_single_seed(dataset_key, seed, train_ds, val_ds, test_ds, use_rgcl=False)
        rgcl_clf_res, rgcl_knn_res = run_single_seed(dataset_key, seed, train_ds, val_ds, test_ds, use_rgcl=True)

        records_no_cl.append(no_cl_res)
        records_rgcl_clf.append(rgcl_clf_res)
        records_rgcl_knn.append(rgcl_knn_res)

        print(
            f"[Seed {seed:4d}] "
            f"No-CL Acc: {no_cl_res['Accuracy (%)']:.{dec}f}% (AUC: {no_cl_res['AUROC (%)']:.{dec}f}%) | "
            f"RGCL-Clf Acc: {rgcl_clf_res['Accuracy (%)']:.{dec}f}% (AUC: {rgcl_clf_res['AUROC (%)']:.{dec}f}%) | "
            f"RGCL-KNN Acc: {rgcl_knn_res['Accuracy (%)']:.{dec}f}% (AUC: {rgcl_knn_res['AUROC (%)']:.{dec}f}%)"
        )

        for method_label, res_dict in [
            ("Without CL (MOMENTA)", no_cl_res),
            ("With RGCL (Classifier Head)", rgcl_clf_res),
            (f"With RGCL (KNN K={BASE_CONFIG['knn_k']} Head)", rgcl_knn_res),
        ]:
            raw_rows.append({
                "Dataset": ds_info["name"],
                "Seed": seed,
                "Method": method_label,
                **{m: round(res_dict[m], dec) for m in metric_names},
            })

    def fmt_mean_std(records, metric):
        vals = np.array([r[metric] for r in records], dtype=float)
        mean_v = np.mean(vals)
        std_v = np.std(vals, ddof=1)
        return f"{mean_v:.{dec}f} ± {std_v:.{dec}f}"

    col_no_cl = "Without CL (MOMENTA)"
    col_rgcl_clf = "With RGCL (Classifier Head)"
    col_rgcl_knn = f"With RGCL (KNN K={BASE_CONFIG['knn_k']} Head)"

    summary_df = pd.DataFrame({
        "Dataset": [ds_info["name"]] * len(metric_names),
        "Metric": metric_names,
        col_no_cl: [fmt_mean_std(records_no_cl, m) for m in metric_names],
        col_rgcl_clf: [fmt_mean_std(records_rgcl_clf, m) for m in metric_names],
        col_rgcl_knn: [fmt_mean_std(records_rgcl_knn, m) for m in metric_names],
    })

    results_dir = Path(BASE_CONFIG["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save both raw per-seed results and aggregated Mean ± Std tables
    pd.DataFrame(raw_rows).to_csv(results_dir / f"{dataset_key}_5seeds_raw.csv", index=False)
    summary_path = results_dir / f"{dataset_key}_5seeds_summary.csv"
    summary_df.drop(columns=["Dataset"]).to_csv(summary_path, index=False)
    print(f"\n[Saved Summary CSV] {summary_path.resolve()}")

    return summary_df


if __name__ == "__main__":
    summary_harm_p = run_5seed_experiment("harm_p")
    summary_harm_c = run_5seed_experiment("harm_c")

    master_summary = Path(BASE_CONFIG["results_dir"]) / "all_datasets_5seeds_summary.csv"
    pd.concat([summary_harm_p, summary_harm_c], ignore_index=True).to_csv(master_summary, index=False)

    print("\n\n" + "=" * 115)
    print("TABLE 1: US POLITICS (Harm-P | HarMeme_V0 | 5-Seed Mean ± Std) — SIDE-BY-SIDE COMPARISON")
    print("=" * 115)
    print(summary_harm_p.drop(columns=["Dataset"]).to_string(index=False))

    print("\n\n" + "=" * 115)
    print("TABLE 2: COVID-19 (Harm-C | HarMeme_V0 | 5-Seed Mean ± Std) — SIDE-BY-SIDE COMPARISON")
    print("=" * 115)
    print(summary_harm_c.drop(columns=["Dataset"]).to_string(index=False))
    print("=" * 115)
    print(f"\nAll 5-seed raw & summary CSV files saved inside: {Path(BASE_CONFIG['results_dir']).resolve()}")