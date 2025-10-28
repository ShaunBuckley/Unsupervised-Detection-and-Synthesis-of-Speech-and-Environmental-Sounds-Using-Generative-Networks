import matplotlib.pyplot as plt
import torch
from sklearn.manifold import TSNE
import seaborn as sns

def plot_reconstructions(model, dataloader, mean, std, device='cuda', num_samples=5):
    model.eval()
    model.to(device)

    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)
            recon, _, _ = model(batch)

            for i in range(min(num_samples, batch.size(0))):
                original = batch[i].cpu().squeeze()
                reconstructed = recon[i].cpu().squeeze()

                fig, axs = plt.subplots(1, 2, figsize=(10, 4))

                axs[0].imshow(original, aspect='auto', origin='lower', cmap='magma')
                axs[0].set_title('Original')

                axs[1].imshow(reconstructed, aspect='auto', origin='lower', cmap='magma')
                axs[1].set_title('Reconstructed')

                for ax in axs:
                    ax.set_xlabel('Time')
                    ax.set_ylabel('Mel-Frequency Bins')

                plt.tight_layout()
                plt.savefig(f"output/recon_imgs/recon_{i}.png")
                plt.show()

            # Plotting single batch
            break

def plot_overlay_comparison(original, reconstructed, title="Overlay Comparison"):
    fig, ax = plt.subplots(figsize=(6, 5))
    diff = original - reconstructed

    im = ax.imshow(diff, aspect='auto', origin='lower', cmap='bwr', vmin=-1, vmax=1)
    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel("Mel-Frequency Bins")
    plt.colorbar(im, ax=ax, label='Difference (Original - Reconstructed)')
    plt.tight_layout()
    plt.savefig(f"output/recon_imgs/overlay_comparison.png")
    plt.show()

def save_reconstruction_image(model, batch, epoch, mean, std, dataset, batch_norm=False, output_dir='output/recon_imgs', device='cuda'):
    import os
    os.makedirs(output_dir, exist_ok=True)

    model.eval()
    batch = batch.to(device)
    if batch_norm:
        batch = normalize_batch(batch, mean, std)
    with torch.no_grad():
        recon, _, _, _ = model(batch)

    original = batch[0].cpu().squeeze()
    if batch_norm:
        original = denormalize_batch(original, mean, std)
    else:
        original = dataset.denormalize_mel(original)

    reconstructed = recon[0].cpu().squeeze()
    if batch_norm:
        reconstructed = denormalize_batch(reconstructed, mean, std)
    else:
        reconstructed = dataset.denormalize_mel(reconstructed)

    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].imshow(original, aspect='auto', origin='lower', cmap='magma')
    axs[0].set_title('Original')

    axs[1].imshow(reconstructed, aspect='auto', origin='lower', cmap='magma')
    axs[1].set_title(f'Reconstructed (Epoch {epoch})')

    for ax in axs:
        ax.set_xlabel('Time')
        ax.set_ylabel('Mel-Frequency Bins')

    plt.tight_layout()
    plt.savefig(f"{output_dir}/epoch_{epoch:03d}.png")
    plt.close()

def visualize_latents(mu_all, labels=None):
    tsne = TSNE(n_components=2, perplexity=30)
    latent_2d = tsne.fit_transform(mu_all)

    plt.figure(figsize=(6, 6))
    if labels is not None:
        sns.scatterplot(x=latent_2d[:, 0], y=latent_2d[:, 1], hue=labels, palette='tab10')
    else:
        plt.scatter(latent_2d[:, 0], latent_2d[:, 1], s=3)
    plt.title("Latent Space (t-SNE)")
    plt.show()

def interpolate_latents(model, mu1, mu2, steps=8):
    interpolated = []
    for alpha in torch.linspace(0, 1, steps):
        z = (1 - alpha) * mu1 + alpha * mu2
        recon = model.decode(z.unsqueeze(0)).squeeze(0).detach()
        interpolated.append(recon)
    return interpolated

def compute_dataset_mean_std(dataset):
    all_specs = torch.cat([x[0] for x in dataset], dim=0)
    mean = all_specs.mean()
    std = all_specs.std()
    return mean.item(), std.item()

def normalize_batch(batch, mean, std):
    return (batch - mean) / std

def denormalize_batch(batch, mean, std):
    return batch * std + mean