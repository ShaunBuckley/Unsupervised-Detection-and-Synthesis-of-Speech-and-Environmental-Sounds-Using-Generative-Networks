import torch
from torch.utils.data import DataLoader
from collections import defaultdict
import json
from tqdm import tqdm
import os
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from esc50 import ESC50
from sc09 import SC09
from utils import normalize_batch, compute_dataset_mean_std
from melSpecVae import MelSpecVAE
import numpy as np
import argparse
from yaml import safe_load

def kl_divergence(mu_q, logvar_q, mu_p, logvar_p):
    var_q = torch.exp(logvar_q)
    var_p = torch.exp(logvar_p)

    kl = 0.5 * torch.sum(
        (logvar_p - logvar_q) + (var_q + (mu_q - mu_p)**2) / var_p - 1, dim=-1
    )
    return kl


def partition_dataloader(dataloader, num_samples_per_class):
    class_counter = defaultdict(int)
    ref_data = []
    query_data = []

    for x, y, _ in dataloader:
        for i in range(len(y)):
            label = y[i].item()
            if class_counter[label] < num_samples_per_class:
                ref_data.append((x[i], y[i]))
                class_counter[label] += 1
            else:
                query_data.append((x[i], y[i]))

    ref_x, ref_y = zip(*ref_data)
    query_x, query_y = zip(*query_data)

    ref_loader = DataLoader(list(zip(ref_x, ref_y)), batch_size=64, shuffle=False)
    query_loader = DataLoader(list(zip(query_x, query_y)), batch_size=64, shuffle=False)
    return ref_loader, query_loader


def estimate_class_distributions(model, dataloader,  batch_mu, batch_std):
    class_latents = defaultdict(list)

    for x, y in dataloader:
        x, y = x.cuda(), y.cuda()
        x = normalize_batch(x, batch_mu, batch_std)
        _, mu, logvar, _ = model(x)

        for i in range(len(y)):
            class_latents[y[i].item()].append((mu[i].detach().cpu(), logvar[i].detach().cpu()))

    class_distributions = {}
    for cls, samples in class_latents.items():
        mu_stack = torch.stack([s[0] for s in samples])
        logvar_stack = torch.stack([s[1] for s in samples])
        mu_avg = mu_stack.mean(dim=0)
        logvar_avg = logvar_stack.mean(dim=0)
        class_distributions[cls] = (mu_avg.cuda(), logvar_avg.cuda())

    return class_distributions


def evaluate_classifier_and_kl(model, dataloader, class_distributions,  batch_mu, batch_std, save_path="classifier_kl_results.json"):
    model.eval()
    correct_classifier = 0
    correct_kl = 0
    correct_kl_top3 = 0
    total = 0

    for x, y in tqdm(dataloader, desc="Evaluating"):
        x, y = x.cuda(), y.cuda()
        x = normalize_batch(x, batch_mu, batch_std)
        _, mu, logvar, logits = model(x)
        preds = torch.argmax(logits, dim=1)

        for i in range(len(y)):
            true = y[i].item()
            total += 1

            # Classifier head prediction
            if preds[i].item() == true:
                correct_classifier += 1

            # KL prediction
            kls = []
            for cls, (mu_ref, logvar_ref) in class_distributions.items():
                kl = kl_divergence(
                    mu[i].unsqueeze(0), logvar[i].unsqueeze(0),
                    mu_ref.unsqueeze(0), logvar_ref.unsqueeze(0)
                ).item()
                kls.append((cls, kl))

            kls.sort(key=lambda x: x[1])
            top_classes = [cls for cls, _ in kls[:3]]

            if top_classes[0] == true:
                correct_kl += 1
            if true in top_classes:
                correct_kl_top3 += 1

    results = {
        "total": total,
        "classifier_accuracy": round(correct_classifier / total, 4),
        "kl_top1_accuracy": round(correct_kl / total, 4),
        "kl_top3_accuracy": round(correct_kl_top3 / total, 4)
    }

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(results, f, indent=4)

    print("Evaluation Complete:")
    print(f"Classifier Head Accuracy: {results['classifier_accuracy'] * 100:.2f}%")
    print(f"KL-Divergence Top-1 Accuracy: {results['kl_top1_accuracy'] * 100:.2f}%")
    print(f"KL-Divergence Top-3 Accuracy: {results['kl_top3_accuracy'] * 100:.2f}%")
    print(f"Results saved to {save_path}")


def evaluate_classifier_and_kl_tsne(
    model, dataloader, class_distributions, batch_mu, batch_std,
    save_path="classifier_kl_results.json", log_dir="pred_results_classifier/classifier_kl_eval"
):
    model.eval()
    log_dir = log_dir + f"_nperclass{num_samples_per_class}"
    save_path = os.path.join(log_dir, save_path)
    writer = SummaryWriter(log_dir)

    # Initialise counters and lists
    correct_classifier = 0
    correct_kl = 0
    correct_kl_top3 = 0
    total = 0

    tsne_mu = []
    tsne_true = []
    tsne_cls_pred = []
    tsne_kl_pred = []

    for x, y in tqdm(dataloader, desc="Evaluating"):
        x, y = x.cuda(), y.cuda()
        x = normalize_batch(x, batch_mu, batch_std)
        _, mu, logvar, logits = model(x)
        preds = torch.argmax(logits, dim=1)

        for i in range(len(y)):
            true = y[i].item()
            pred_cls = preds[i].item()
            total += 1

            # Increment classifier head accuracy
            if pred_cls == true:
                correct_classifier += 1

            # Get predictions with KL divergence
            kls = []
            for cls, (mu_ref, logvar_ref) in class_distributions.items():
                kl = kl_divergence(
                    mu[i].unsqueeze(0), logvar[i].unsqueeze(0),
                    mu_ref.unsqueeze(0), logvar_ref.unsqueeze(0)
                ).item()
                kls.append((cls, kl))

            kls.sort(key=lambda x: x[1])
            top_kl_classes = [cls for cls, _ in kls[:3]]
            pred_kl = top_kl_classes[0]

            # Increment kl-divergence prediction accuracy
            if pred_kl == true:
                correct_kl += 1
            if true in top_kl_classes:
                correct_kl_top3 += 1

            # Save stats for t-SNE
            tsne_mu.append(mu[i].detach().cpu().numpy())
            tsne_true.append(true)
            tsne_cls_pred.append(pred_cls)
            tsne_kl_pred.append(pred_kl)

    acc_classifier = correct_classifier / total
    acc_kl = correct_kl / total
    acc_kl_top3 = correct_kl_top3 / total

    results = {
        "total": total,
        "classifier_accuracy": round(acc_classifier, 4),
        "kl_top1_accuracy": round(acc_kl, 4),
        "kl_top3_accuracy": round(acc_kl_top3, 4)
    }

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(results, f, indent=4)

    writer.add_scalar("Accuracy/Classifier", acc_classifier)
    writer.add_scalar("Accuracy/KL_Top1", acc_kl)
    writer.add_scalar("Accuracy/KL_Top3", acc_kl_top3)

    # t-SNE visualization
    print("Running t-SNE on latent space")

    tsne_input = np.stack(tsne_mu)
    tsne_embeds = TSNE(n_components=2, perplexity=30, init='pca', random_state=42).fit_transform(tsne_input)
    labels = {
        "true": tsne_true,
        "classifier": tsne_cls_pred,
        "kl": tsne_kl_pred
    }

    tsne_plot_dir = os.path.join(log_dir, "tsne_plots")
    os.makedirs(tsne_plot_dir, exist_ok=True)

    for label_type, label_values in labels.items():
        plt.figure(figsize=(6, 5))
        scatter = plt.scatter(
            tsne_embeds[:, 0], tsne_embeds[:, 1],
            c=label_values, cmap='tab10', alpha=0.7, s=10
        )
        plt.title(f"t-SNE - Colored by {label_type.title()} Labels")
        plt.colorbar(scatter, ticks=range(len(set(label_values))))
        plt.tight_layout()
        img_path = os.path.join(tsne_plot_dir, f"tsne_{label_type}.png")
        plt.savefig(img_path)
        plt.close()

        # Add t-SNE image to tensorboard
        img = plt.imread(img_path)
        writer.add_image(f"t-SNE/{label_type}", img.transpose(2, 0, 1))  # CxHxW

    writer.flush()
    writer.close()
    print(f"Results saved to {save_path}")
    print(f"TensorBoard logs & t-SNE saved to {log_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default="config.yaml", help="Relative path to config file")
    args = parser.parse_args()
    parser.parse_args()

    with open(args.config, 'r') as f:
        config = safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if config.get('dataset_name') == "esc50":
        num_classes = 50
    else:
        num_classes = 10

    batch_size = config.get('batch_size')
    minmax_normalise = config.get('bce')
    num_samples_per_class = config.get('num_samples_per_class')

    valid_dir = os.path.join(config.get('data_root'), "valid/wavs")
    if config.get('dataset_name') == "esc50":
        valid = ESC50(dir=valid_dir, normalise=minmax_normalise, target_length=320)
        enc_h = 8
        enc_w = 20
    else:
        valid = SC09(dir=valid_dir, normalise=minmax_normalise)
        enc_h = 8
        enc_w = 4


    batch_mu, batch_std = compute_dataset_mean_std(valid)
    input_shape = (enc_h, enc_w)
    val_loader = DataLoader(valid, batch_size=batch_size, shuffle=True)


    encoder_model = MelSpecVAE(in_channels=1, input_shape=input_shape, base_channels=config.get('base_channels'), latent_dim=config.get('latent_dim'), num_classes=num_classes).to(device)
    ckpt_path = config.get('ckpt_path')
    encoder_model.load_state_dict(torch.load(ckpt_path))

    ref_loader, query_loader = partition_dataloader(val_loader, num_samples_per_class=num_samples_per_class)
    class_dists = estimate_class_distributions(encoder_model, ref_loader, batch_mu, batch_std)

    evaluate_classifier_and_kl_tsne(encoder_model, query_loader, class_dists, batch_mu, batch_std)