from torch import nn
from torch.nn import functional as F
import blocks


class Generator(nn.Module):
    def __init__(self,
                 num_k,
                 conditioning="embedding_add",
                 z_dim=256,
                 nc=3,
                 ngf=64,
                 embed_dim=256,
                 res=128):
        super(Generator, self).__init__()

        self.res = res

        if conditioning == 'embedding_add':
            self.get_latent = blocks.LatentEmbeddingAdd(num_k, embed_dim)
            if self.res == 128:
                self.fc = nn.Linear(embed_dim, 4 * 4 * ngf * 16)
            else:
                self.fc = nn.Linear(embed_dim, 4 * 4 * ngf * 8)
        elif conditioning == 'unconditional':
            self.get_latent = blocks.Identity()
            if self.res == 128:
                self.fc = nn.Linear(z_dim, 4 * 4 * ngf * 16)
            else:
                self.fc = nn.Linear(z_dim, 4 * 4 * ngf * 8)
        else:
            raise NotImplementedError(
                f"{conditioning} not implemented for generator")

        self.num_k = num_k

        self.conv0 = nn.ConvTranspose2d(ngf * 16, ngf * 8, 4, 2, 1, bias=False)
        self.bn0 = nn.BatchNorm2d(ngf * 8)

        self.conv1 = nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(ngf * 4)

        self.conv2 = nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(ngf * 2)

        self.conv3 = nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(ngf)

        if res == 128:
            self.conv_out = nn.Sequential(nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False), nn.Tanh())
        else:
            self.conv_out = nn.Sequential(nn.Conv2d(ngf, nc, 3, 1, 1, bias=False), nn.Tanh())

    def forward(self, x, y):
        y = y.clamp(None, self.num_k - 1)

        out = self.get_latent(x, y)
        out = self.fc(out)
        out = out.view(out.size(0), -1, 4, 4)

        if self.res == 128:
            out = F.relu(self.bn0(self.conv0(out)))

        out = F.relu(self.bn1(self.conv1(out)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = F.relu(self.bn3(self.conv3(out)))
        result = self.conv_out(out)

        return result


class Discriminator(nn.Module):
    def __init__(self,
                 num_k,
                 nc=3,
                 ndf=64,
                 res=128):
        super(Discriminator, self).__init__()

        self.num_k = num_k
        self.res = res

        self.conv1 = nn.Sequential(nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
                                   nn.LeakyReLU(0.2, inplace=True))
        self.conv2 = nn.Sequential(nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
                                   nn.BatchNorm2d(ndf * 2),
                                   nn.LeakyReLU(0.2, inplace=True))
        self.conv3 = nn.Sequential(nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
                                   nn.BatchNorm2d(ndf * 4),
                                   nn.LeakyReLU(0.2, inplace=True))
        self.conv4 = nn.Sequential(nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
                                   nn.BatchNorm2d(ndf * 8),
                                   nn.LeakyReLU(0.2, inplace=True))
        self.conv5 = nn.Sequential(nn.Conv2d(ndf * 8, ndf * 16, 4, 2, 1, bias=False),
                                   nn.BatchNorm2d(ndf * 16),
                                   nn.LeakyReLU(0.2, inplace=True))

        if self.res == 128:
            self.fc_out_cond = blocks.LinearConditionalMaskLogits(ndf * 16 * 4 * 4, num_k)
            self.fc_out_uncond = blocks.LinearUnconditionalLogits(ndf * 16 * 4 * 4)
        else:
            self.fc_out_cond = blocks.LinearConditionalMaskLogits(ndf * 8 * 4, num_k)
            self.fc_out_uncond = blocks.LinearUnconditionalLogits(ndf * 8 * 4)

    def forward(self, x, y=None, condition=False):
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        out = self.conv4(out)

        if self.res == 128:
            out = self.conv5(out)

        out = out.view(out.size(0), -1)
        if y is not None:
            y = y.clamp(None, self.num_k - 1)
        if condition:
            result = self.fc_out_cond(out, y)
        else:
            result = self.fc_out_uncond(out, y)
        assert (len(result.shape) == 1)

        return result


class Encoder(nn.Module):
    def __init__(self,
                 nc=3,
                 ndf=64,
                 embed_dim=-1,
                 res=128):
        super(Encoder, self).__init__()

        self.res = res

        self.conv1 = nn.Sequential(nn.Conv2d(nc, ndf, 4, 2, 1),
                                   nn.LeakyReLU(0.2, inplace=True))
        self.conv2 = nn.Sequential(nn.Conv2d(ndf, ndf * 2, 4, 2, 1),
                                   nn.LeakyReLU(0.2, inplace=True))
        self.conv3 = nn.Sequential(nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1),
                                   nn.LeakyReLU(0.2, inplace=True))
        self.conv4 = nn.Sequential(nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1),
                                   nn.LeakyReLU(0.2, inplace=True))
        self.conv5 = nn.Sequential(nn.Conv2d(ndf * 8, ndf * 16, 4, 2, 1),
                                   nn.LeakyReLU(0.2, inplace=True))

        if self.res == 128:
            self.fc_out = nn.Linear(ndf * 16 * 4 * 4, embed_dim)
        else:
            self.fc_out = nn.Linear(ndf * 8 * 4, embed_dim)

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        out = self.conv4(out)

        if self.res == 128:
            out = self.conv5(out)

        out = out.view(out.size(0), -1)
        result = self.fc_out(out)

        return result





