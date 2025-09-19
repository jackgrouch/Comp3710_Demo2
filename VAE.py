



import torch
from torch import nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import  Dataset, DataLoader

# Path to your COMP3710 folder
base_path = "/content/drive/MyDrive/COMP3710"

# Load datasets
X_tr = torch.load(f"{base_path}/X_tr.pt")
X_val = torch.load(f"{base_path}/X_val.pt")
X_ts  = torch.load(f"{base_path}/X_ts.pt")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#rescale values from 0-255 to 0 to 1
rescale_factor = 255.0
X_tr = X_tr/rescale_factor
X_val = X_val/rescale_factor
X_ts =  X_ts/rescale_factor


class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, drop_out=0.05):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Dropout2d(drop_out),

            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Dropout2d(drop_out)
        )
        self.pool = nn.MaxPool2d(2)  # downsample by 2

    def forward(self, x):
        out = self.block(x)
        return self.pool(out)

class DecoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, drop_out=0.00):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Dropout2d(drop_out),

            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Dropout2d(drop_out)
        )
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

    def forward(self, x):
        out = self.block(x)
        return self.up(out)

class Encoder(nn.Module):
    def __init__(self, in_ch=1, latent_dim=512, drop_out=0.00):
        super().__init__()
        self.block1 = EncoderBlock(32, 64, drop_out)
        self.block2 = EncoderBlock(64, 128, drop_out)
        self.block3 = EncoderBlock(64, 128, drop_out)
        self.block4 = EncoderBlock(128, 256, drop_out)
        self.block5 = EncoderBlock(256, 512, drop_out)

        self.flatten = nn.Flatten()
        self.fc_mu = nn.Linear(512*16*16, latent_dim)
        self.fc_logvar = nn.Linear(512*16*16, latent_dim)
        self.compressor = nn.Sigmoid()

    def forward(self, x):
        e1 = self.block1(x)
        e2 = self.block2(e1)
        e3 = self.block3(e2)
        e4 = self.block4(e3)
        e5 = self.block5(e4)
        x_flat = self.flatten(e5)
        mu = self.fc_mu(x_flat)
        logvar = 5*(self.compressor(self.fc_logvar(x_flat))-0.5)
        return mu, logvar, [e1, e2, e3, e4]  # aux for loss


class Decoder(nn.Module):
    def __init__(self, latent_dim=512, drop_out=0.00):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 512*16*16)

        self.block5 = DecoderBlock(512, 256, drop_out)
        self.block4 = DecoderBlock(256, 128, drop_out)
        self.block3 = DecoderBlock(128, 64, drop_out)
        self.block2 = DecoderBlock(64, 32, drop_out)
        self.block1 = DecoderBlock(32, 16, drop_out)

        self.final_conv = nn.Conv2d(16, 1, kernel_size=3, padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, z):
        x = self.fc(z).view(-1, 512, 16, 16)
        d1 = self.block5(x)
        d2 = self.block4(d1)
        d3 = self.block3(d2)
        d4 = self.block2(d3)
        d5 = self.block1(d4)
        return self.sigmoid(self.final_conv(d4)),[d4,d3,d2,d1]

class VAE(nn.Module):
    def __init__(self, latent_dim=256, drop_out=0.00):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder()
        self.decoder = Decoder()

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def forward(self, x):
        mu, logvar, encoders = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon,decoders = self.decoder(z)
        return recon, mu, logvar ,encoders, decoders

from torch.functional import F
def vae_loss_function(recon_x, x, mu, logvar,
                    enc_feats=None, dec_feats=None,
                    alpha=1.0, beta=0.05, aux_weight=0.5):
    """
    recon_x: reconstructed output
    x: original input
    mu, logvar: VAE latent params
    enc_feats: list of encoder features [e1,e2,e3]
    dec_feats: list of decoder features [d4,d3,d2]
    alpha: weight for reconstruction loss
    beta: weight for KL divergence
    aux_weight: weight for auxiliary feature alignment
    """
    # --- Reconstruction Loss ---
    recon_loss = F.mse_loss(recon_x, x, reduction="mean")

    # --- KL Divergence ---
    # KL = -0.5 * Σ(1 + logvar - μ² - exp(logvar))
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    # --- Auxiliary Loss ---
    aux_loss = 0.0
    if enc_feats is not None and dec_feats is not None:
        for e, d in zip(enc_feats, dec_feats):
            # resize decoder feat to match encoder feat spatially
            if e.shape[-2:] != d.shape[-2:]:
                d = F.interpolate(d, size=e.shape[-2:], mode="bilinear", align_corners=False)
            aux_loss += F.mse_loss(d, e.detach())  # detach encoder to prevent cheating

        aux_loss = aux_loss / len(enc_feats)

    total_loss = alpha * recon_loss + beta * kl_loss + aux_weight * aux_loss
    return total_loss, recon_loss,  torch.mean(mu) , torch.mean(logvar.exp())



def show_grads(vae_net):
    for name, param in vae_net.named_parameters():
        if param.grad is not None:
            print(f"{name}: avg |grad| = {param.grad.abs().mean().item():.6f}")




validation_loader = torch.utils.data.DataLoader(X_val, batch_size=5, shuffle=True)


def train_loop(lr: float, weight_decay: float, epochs: int, b_size: int, vae_net: VAE, stop_val=None):
    train_loader = torch.utils.data.DataLoader(X_tr, batch_size=b_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(X_val, batch_size=b_size, shuffle=True)

    optimizer = torch.optim.Adam(vae_net.parameters(), lr=lr, weight_decay=weight_decay)

    history = {"loss": [], "recon": [], "mean": [],"var": []}

    for epoch in range(epochs):
        vae_net.train()
        running_loss, running_bce, running_mean,running_var = 0.0, 0.0, 0.0,0.0

        for x_batch in train_loader:
            x_batch = x_batch.to(device)
            optimizer.zero_grad()

            recon, mu, log_var,encoders,decoders = vae_net(x_batch)
            loss, bce, mean , var = vae_loss_function(recon, x_batch, mu, log_var,encoders,decoders)

            loss.backward()

            #show_grads(vae_net)
            optimizer.step()

            running_loss += loss.item()
            running_bce += bce.item()
            running_mean += mean.item()
            running_var += var.item()

        # Average per epoch
        n_batches = len(train_loader)
        avg_loss = running_loss / n_batches
        avg_bce = running_bce / n_batches
        avg_mean = running_mean / n_batches
        avg_var = running_var / n_batches
    


        history["loss"].append(avg_loss)
        history["recon"].append(avg_bce)
        history["mean"].append(avg_mean)
        history["var"].append(avg_var)

        print(f"Epoch [{epoch+1}/{epochs}] "
              f"Total: {avg_loss:.4f} | Recon: {avg_bce:.4f} | mean: {avg_mean:.4f},var: {avg_var:.4f}")

        # Optional early stopping if validation recon gets good
        if stop_val is not None and avg_bce < stop_val:
            print("Stopping early (reconstruction loss reached target).")
            break

        # Visualization every few epochs
        if (epoch + 1) % 5 == 0:
            vae_net.eval()
            with torch.no_grad():
                val_batch = next(iter(val_loader)).to(device)
                recon_batch, _, _, _, _ = vae_net(val_batch)

                # Generate new images from random latent vectors
                n_gen = 5
                z_rand = torch.randn(n_gen, vae_net.latent_dim).to(device)
                gen_batch, _ = vae_net.decoder(z_rand)

                # plot 5 originals vs reconstructions
                fig, axes = plt.subplots(3, 5, figsize=(12, 4))
                for i in range(5):
                    axes[0, i].imshow(val_batch[i].cpu().squeeze(), cmap="gray")
                    axes[0, i].axis("off")
                    if i == 0: axes[0, i].set_ylabel("Original")

                    axes[1, i].imshow(recon_batch[i].cpu().squeeze(), cmap="gray")
                    axes[1, i].axis("off")
                    if i == 0: axes[1, i].set_ylabel("Recon")

                    axes[2, i].imshow(gen_batch[i].cpu().squeeze(), cmap="gray")
                    axes[2, i].axis("off")
                    if i == 0: axes[2, i].set_ylabel("generated")

                plt.show()
                vae_net.train()

    return history

lr = 0.005
weight_decay = 0.0
batch_size = 75
dropout = 0.00
epochs = 10

vae_net = VAE()
vae_net = vae_net.to(device)

train_loop(lr,weight_decay,epochs,batch_size,vae_net)

# Path to your folder
drive_path = "/content/drive/MyDrive/COMP3710"

# Save model parameters
torch.save(vae_net.state_dict(), f"{drive_path}/VAE.pth")