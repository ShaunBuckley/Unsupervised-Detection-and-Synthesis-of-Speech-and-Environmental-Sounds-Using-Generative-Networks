import torch.nn.functional as F
from PIL import Image
import torch
from torch.utils.tensorboard import SummaryWriter
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import numpy as np
import io
from tqdm import tqdm
import librosa.display
from collections import defaultdict
import seaborn as sns
from umap import UMAP
from yaml import safe_load
import argparse
import os
from melSpecVae import MelSpecVAE
from torch.utils.data import DataLoader
from sc09 import SC09
from esc50 import ESC50
from utils import compute_dataset_mean_std, normalize_batch


def loss_function(recon_x, x, mu, log_var, labels=None, logits=None, beta=1.0, classify=False, gamma=1000):
    recon_loss = F.mse_loss(recon_x, x, reduction='mean')
    kl_div = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
    if classify:
        class_loss = classification_loss(logits, labels)
    else:
        class_loss = 0.0
    elbo = recon_loss + (beta * kl_div) + (class_loss * gamma)
    return elbo, recon_loss, kl_div, class_loss


def kl_divergence(mu_q, std_q, mu_p, std_p):
    var_q = std_q ** 2
    var_p = std_p ** 2
    kl = 0.5 * torch.sum(
        (var_q + (mu_q - mu_p) ** 2) / var_p - 1 + torch.log(var_p / var_q),
        dim=-1
    )
    return kl


def multi_label_loss(preds, targets):
    return F.binary_cross_entropy(preds, targets.float())

def classification_loss(logits, targets):
    return F.cross_entropy(logits, targets)


def get_classwise_samples(dataset, n_per_class=5):
    class_samples = defaultdict(list)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

    for x, label, _ in dataloader:
        label_id = label.item()
        if len(class_samples[label_id]) < n_per_class:
            class_samples[label_id].append(x.squeeze(0))
        if all(len(v) >= n_per_class for v in class_samples.values()):
            break

    class_batches = {k: torch.stack(v) for k, v in class_samples.items()}
    return class_batches


def classify_by_kl_batched(model, samples, true_labels, class_batches, device='cuda'):
    model.eval()
    samples = samples.to(device)
    true_labels = true_labels.to(device)

    with torch.no_grad():
        _, mu_q, logvar_q, logits = model(samples)
        std_q = torch.exp(0.5 * logvar_q)

        # Build priors per class
        priors = {}
        for class_id, batch in class_batches.items():
            x_c = batch.to(device)
            _, mu_c, logvar_c, logits = model(x_c)
            mu_avg = mu_c.mean(dim=0)
            std_avg = torch.exp(0.5 * logvar_c).mean(dim=0)
            priors[class_id] = (mu_avg, std_avg)

        # Compute KL from each sample to each class
        kl_scores = []
        predictions = []
        for i in range(samples.shape[0]):
            sample_scores = {}
            for class_id, (mu_p, std_p) in priors.items():
                kl = kl_divergence(mu_q[i], std_q[i], mu_p, std_p)
                sample_scores[class_id] = kl.item()
            predicted = min(sample_scores, key=sample_scores.get)
            kl_scores.append(sample_scores)
            predictions.append(predicted)

    correct = sum([pred == label.item() for pred, label in zip(predictions, true_labels)])
    accuracy = correct / len(true_labels)

    return accuracy, kl_scores, predictions


def plot_spectrogram_pair(input_tensor, recon_tensor, idx=0, title="Input vs. Reconstructed"):
    input_np = input_tensor[idx].squeeze().cpu().numpy()
    recon_np = recon_tensor[idx].squeeze().cpu().numpy()

    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    librosa.display.specshow(input_np, ax=axs[0], cmap='magma', sr=22050, hop_length=256)
    axs[0].set_title("Input")
    axs[0].label_outer()

    librosa.display.specshow(recon_np, ax=axs[1], cmap='magma', sr=22050, hop_length=256)
    axs[1].set_title("Reconstructed")
    axs[1].label_outer()

    fig.suptitle(title)
    fig.tight_layout()


    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)

    return img

def kl_beta_schedule(epoch, zero_epochs=20, anneal_epochs=20, max_beta=0.3):
    if epoch < zero_epochs:
        return 0.0
    elif epoch < zero_epochs + anneal_epochs:
        x = (epoch - zero_epochs) / anneal_epochs
        return max_beta * (1 / (1 + np.exp(-10 * (x - 0.5))))  # sigmoid ramp
    else:
        return max_beta

def plot_tsne(latents, labels=None, title="Latent Space"):
    tsne = TSNE(n_components=2, perplexity=30, init='random', random_state=42)
    latents_2d = tsne.fit_transform(latents)

    plt.figure(figsize=(6, 6))
    if labels is not None:
        scatter = plt.scatter(latents_2d[:, 0], latents_2d[:, 1], c=labels, cmap='tab10', alpha=0.7)
        plt.legend(*scatter.legend_elements(), title="Classes")
    else:
        plt.scatter(latents_2d[:, 0], latents_2d[:, 1], alpha=0.7)

    plt.title(title)
    plt.xlabel("t-SNE dim 1")
    plt.ylabel("t-SNE dim 2")
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    return buf


def plot_latent_umap(model, dataloader, device, method="umap"):
    all_latents, all_labels = [], []

    with torch.no_grad():
        for x, y, _ in dataloader:
            x = x.to(device)
            mu, _ = model(x)[1:3]
            all_latents.append(mu.cpu())
            all_labels.extend(y.cpu().numpy())

    latents = torch.cat(all_latents).numpy()
    reducer = UMAP(n_components=2) if method == "umap" else TSNE(n_components=2)
    z_proj = reducer.fit_transform(latents)

    plt.figure(figsize=(6, 6))
    sns.scatterplot(x=z_proj[:, 0], y=z_proj[:, 1], hue=all_labels, palette='tab10', s=15)
    plt.title(f"Latent Space ({method.upper()})")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    plt.close()

    return torch.tensor(np.array(Image.open(buf))).permute(2, 0, 1).float() / 255.0


def evaluate(model, dataloader, device, batch_norm=False, val_mu=None, val_std=None, beta=1.0, classify=False, gamma=1.0):
    model.eval()
    total_loss, total_recon, total_kl, total_class = 0.0, 0.0, 0.0, 0.0
    correct = 0
    total = 0
    all_latents = []
    all_labels = []

    with torch.no_grad():
        for x_batch in tqdm(dataloader, desc="Validating", leave=True):
            if isinstance(x_batch, (tuple, list)):
                x, labels, file = x_batch
                all_labels.extend(labels.cpu().numpy())
            else:
                x = x_batch
                labels = None

            if batch_norm:
                x = normalize_batch(x, val_mu, val_std)

            x = x.to(device)
            labels = labels.to(device) if labels is not None else None
            recon, mu, log_var, logits = model(x)
            loss, recon_loss, kl_loss, class_loss = loss_function(recon, x, mu, log_var, labels, logits, beta=beta, classify=classify, gamma=gamma)

            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if classify:
                # class_loss = multi_label_loss(logits, labels)
                total_class += class_loss.item()
            else:
                total_class = 0.0

            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()

            all_latents.append(mu.cpu())

    val_acc = correct / total
    all_latents = torch.cat(all_latents, dim=0).numpy()
    return total_loss / len(dataloader), total_recon / len(dataloader), total_kl / len(dataloader), all_latents, all_labels, total_class / len(dataloader), val_acc


def train_model(
    model, train_loader, val_loader, optimizer, device, epochs, log_dir="runs/vae_experiment", log_tsne_every=5, early_stop_patience=10,
        batch_norm=False, tr_mu=None, tr_std=None, val_mu=None, val_std=None, ckpt_path="vae_model", max_beta=1.0, zero_epochs=20, warmup_epochs=20, classify=False,
        gamma=1.0
):
    writer = SummaryWriter(log_dir)
    checkpoint_path = f"{log_dir}/{ckpt_path}.pt"

    tsne_frames = []
    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_recon, total_kl, total_class = 0.0, 0.0, 0.0, 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}", leave=True)
        for x_batch in pbar:
            x = x_batch[0].to(device) if isinstance(x_batch, (tuple, list)) else x_batch.to(device)
            if batch_norm:
                x = normalize_batch(x, tr_mu, tr_std)

            labels = x_batch[1].to(device) if isinstance(x_batch, (tuple, list)) else None


            optimizer.zero_grad()
            recon, mu, log_var, logits = model(x)

            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            beta = kl_beta_schedule(epoch=epoch, zero_epochs=zero_epochs, anneal_epochs=warmup_epochs, max_beta=max_beta)
            loss, recon_loss, kl_loss, class_loss = loss_function(recon, x, mu, log_var, labels, logits, beta=beta, classify=classify, gamma=gamma)

            if classify:
                total_class += class_loss.item()
            else:
                total_class = 0.0

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()

            pbar.set_postfix(
                ELBO=f"{loss.item():.4f}",
                Recon=f"{recon_loss.item():.4f}",
                KL=f"{kl_loss.item():.4f}",
                Classification=f"{class_loss:.4f}" if classify else "N/A",
            )

        avg_loss = total_loss / len(train_loader)
        avg_recon = total_recon / len(train_loader)
        avg_kl = total_kl / len(train_loader)
        avg_class = total_class / len(train_loader)
        if classify:
            epoch_acc = correct / total
            print(f"Epoch {epoch} | ELBO: {avg_loss:.4f} | Recon: {avg_recon:.4f} | KL: {avg_kl:.4f} | Accuracy: {epoch_acc:.4f}")
        else:
            epoch_acc = 0
            print(
                f"Epoch {epoch} | ELBO: {avg_loss:.4f} | Recon: {avg_recon:.4f} | KL: {avg_kl:.4f}")

        writer.add_scalar("Train/Total Loss", avg_loss, epoch)
        writer.add_scalar("Train/Reconstruction Loss", avg_recon, epoch)
        writer.add_scalar("Train/KL Loss", avg_kl, epoch)
        if classify:
            writer.add_scalar("Train/Class Loss", avg_class, epoch)
            writer.add_scalar("Train/Accuracy", epoch_acc, epoch)
        writer.add_scalar("Train/Beta", max_beta, epoch)

        # Validation
        val_loss, val_recon, val_kl, latents, labels, val_class, val_acc = evaluate(model, val_loader, device, batch_norm=batch_norm, val_mu=val_mu, val_std=val_std, beta=beta, classify=classify, gamma=gamma)
        writer.add_scalar("Validation/Total Loss", val_loss, epoch)
        writer.add_scalar("Validation/Reconstruction Loss", val_recon, epoch)
        writer.add_scalar("Validation/KL Loss", val_kl, epoch)
        if classify:
            writer.add_scalar("Validation/Class Loss", val_class, epoch)
            writer.add_scalar("Validation/Classification Accuracy", val_acc, epoch)

        # Classification from latent space via KL
        val_batch = next(iter(val_loader))
        x_val, y_val = val_batch[0].to(device), val_batch[1].to(device)

        class_batches = get_classwise_samples(val_loader.dataset, n_per_class=10)
        # Measure KL classification accuracy
        acc, kl_scores, preds = classify_by_kl_batched(model, x_val, y_val, class_batches, device=device)
        writer.add_scalar("Latent KL Classification/Accuracy", acc, epoch)


        with torch.no_grad():
            x_val = next(iter(val_loader))[0].to(device)
            recon_val, _, _, logits = model(x_val)

            spec_img = plot_spectrogram_pair(x_val.cpu(), recon_val.cpu(), title=f"Epoch {epoch} Spectrograms")
            spec_img = Image.open(spec_img).convert("RGB")
            spec_img = torch.tensor(np.array(spec_img)).permute(2, 0, 1)[None, ...] / 255.0
            spec_img = spec_img.squeeze(0)
            writer.add_image("Reconstructions/Mel Spectrogram", spec_img, epoch)

        # If model improves, save checkpoint, else increment patience counter for early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved best model at epoch {epoch} with val loss: {val_loss:.4f}")
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{early_stop_patience}")

        # Early stopping
        if patience_counter >= early_stop_patience:
            print("Early stopping triggered.")
            break

        # t-SNE visualization
        if epoch % log_tsne_every == 0:
            img = plot_latent_umap(model, val_loader, device, method="umap")
            writer.add_image("Latent Space/UMAP", img, epoch)

            buf = plot_tsne(latents, labels, title=f"Epoch {epoch} - t-SNE")
            image = Image.open(buf).convert("RGB")
            tsne_frames.append(image)

            # Also log to TensorBoard
            tb_img = torch.tensor(np.array(image)).permute(2, 0, 1)[None, ...] / 255.0
            writer.add_image("Latent Space t-SNE", tb_img[0], epoch)
            plt.close()

        if classify:
            print(f"[Epoch {epoch:03d}] Train Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f} | Val Accuracy: {val_acc:.4f}")
        else:
            print(
                f"[Epoch {epoch:03d}] Train Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f}")
    writer.close()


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

    minmax_normalise = config.get('bce')


    train_dir = os.path.join(config.get('data_root'), "train/wavs")
    valid_dir = os.path.join(config.get('data_root'), "valid/wavs")
    if config.get('dataset_name') == "esc50":
        train = ESC50(dir=train_dir, normalise=minmax_normalise, target_length=320)
        valid = ESC50(dir=valid_dir, normalise=minmax_normalise, target_length=320)
        enc_h = 8
        enc_w = 20
    else:
        train = SC09(dir=train_dir, normalise=minmax_normalise)
        valid = SC09(dir=valid_dir, normalise=minmax_normalise)
        enc_h = 8
        enc_w = 4

    input_shape = (enc_h, enc_w)

    # Compute stats for dataset normalisation schemes
    tr_mu, tr_std = compute_dataset_mean_std(train)
    tr_min, tr_max = train.mel_min, train.mel_max
    val_mu, val_std = compute_dataset_mean_std(valid)
    val_min, val_max = train.mel_min, train.mel_max

    train_loader = DataLoader(train, batch_size=config.get('batch_size'), shuffle=True)
    val_loader = DataLoader(valid, batch_size=config.get('batch_size'), shuffle=False)

    model = MelSpecVAE(in_channels=1, input_shape=input_shape, base_channels=config.get('base_channels'), latent_dim=config.get('latent_dim'), num_classes=num_classes).to('cuda')
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    ckpt_path = f"vae_model_{config.get('dataset_name')}_BS{config.get('batch_size')}_CH{config.get('base_channels')}_LD{config.get('latent_dim')}_classify{config.get('classify')}_{config.get('epochs')}_MSE"
    train_model(model, train_loader, val_loader, optimizer, log_dir=f"runs/{config.get('dataset_name')}/test_BS{config.get('batch_size')}_CH{config.get('base_channels')}_LD{config.get('latent_dim')}_classify{config.get('classify')}_epochs{config.get('epochs')}_beta{config.get('max_beta')}_gamma{config.get('gamma')}MSE", device=device, epochs=config.get('epochs'), batch_norm=False if minmax_normalise is True else True,
                tr_mu=tr_mu, tr_std=tr_std, val_mu=val_mu, val_std=val_std, max_beta=config.get('max_beta'), zero_epochs=config.get('zero_epochs'), warmup_epochs=config.get('warmup_epochs'), log_tsne_every=1, ckpt_path=ckpt_path, classify=config.get('classify'),
                early_stop_patience=config.get('early_stop_patience'), gamma=config.get('gamma'))