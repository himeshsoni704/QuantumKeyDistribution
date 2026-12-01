"""Small sequence adversaries for a two-seed QKD detection feasibility study."""
import torch
from torch import nn
from torch.nn import functional as F


class Sequence(nn.Module):
    def __init__(self, width, architecture):
        super().__init__()
        self.kind = architecture
        self.input = nn.Linear(width, 16)
        if architecture in ('dcgan', 'sagan', 'cnn_lstm'):
            self.conv = nn.Sequential(nn.Conv1d(16, 16, 3, padding=1), nn.LeakyReLU(.2),
                                      nn.Conv1d(16, 16, 3, padding=1), nn.LeakyReLU(.2))
        if architecture == 'sagan':
            self.attention = nn.MultiheadAttention(16, 2, batch_first=True)
        if architecture == 'transformer':
            self.transformer = nn.TransformerEncoderLayer(16, 2, 32, dropout=0, batch_first=True)
        if architecture in ('gru', 'cnn_lstm'):
            cell = nn.LSTM if architecture == 'cnn_lstm' else nn.GRU
            self.temporal = cell(16, 16, batch_first=True)

    def forward(self, x):
        h = F.leaky_relu(self.input(x), .2)
        if self.kind in ('dcgan', 'sagan', 'cnn_lstm'):
            h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        if self.kind == 'sagan':
            h = h + self.attention(h, h, h, need_weights=False)[0]
        if self.kind == 'transformer':
            pos = torch.arange(h.shape[1], device=h.device)[:, None]
            freq = 10000 ** (-torch.arange(0, 16, 2, device=h.device) / 16)
            encoding = torch.stack(((pos*freq).sin(), (pos*freq).cos()), -1).flatten(1)
            h = self.transformer(h + encoding)
        if self.kind in ('gru', 'cnn_lstm'):
            h = self.temporal(h)[0]
        return h


class Adversary(nn.Module):
    def __init__(self, width, architecture, conditional, auxiliary=False):
        super().__init__()
        self.condition_critic = conditional and not auxiliary
        self.generator = nn.Sequential(Sequence(8 + int(conditional), architecture), nn.Linear(16, width))
        self.encoder = Sequence(width, architecture)
        self.real = nn.Linear(16 + int(self.condition_critic), 1)
        self.attack = nn.Linear(16, 1)

    def judge(self, x, y):
        h = self.encoder(x).mean(1)
        z = torch.cat([h, y[:, None]], -1) if self.condition_critic else h
        return self.real(z).flatten(), self.attack(h).flatten()


def fit_adversary(x, y, architecture, epochs, *, conditional=False, supervised=True, wasserstein=False, auxiliary=False):
    model = Adversary(x.shape[-1], architecture, conditional, auxiliary)
    opt_g = torch.optim.Adam(model.generator.parameters(), lr=.001)
    opt_d = torch.optim.Adam([*model.encoder.parameters(), *model.real.parameters(),
                              *model.attack.parameters()], lr=.001)
    for _ in range(epochs):
        noise = torch.randn(*x.shape[:2], 8)
        if conditional:
            noise = torch.cat([noise, y[:, None, None].expand(-1, x.shape[1], -1)], -1)
        fake = model.generator(noise)
        # Match observed support so fake/real discrimination cannot rely on mask syntax.
        values, mask = x.chunk(2, -1)
        fake = torch.cat([fake[..., :values.shape[-1]] * mask, mask], -1)
        real_logits, attack_logits = model.judge(x, y)
        fake_logits, fake_attack = model.judge(fake.detach(), y)
        loss = (fake_logits.mean() - real_logits.mean() if wasserstein else
                F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean())
        if supervised:
            loss = loss + F.binary_cross_entropy_with_logits(attack_logits, y)
            if auxiliary:
                loss = loss + F.binary_cross_entropy_with_logits(fake_attack, y)
        opt_d.zero_grad()
        loss.backward()
        opt_d.step()
        if wasserstein:
            with torch.no_grad():
                for layer in (model.encoder, model.real):
                    for p in layer.parameters():
                        p.clamp_(-.05, .05)
        fake_logits, fake_attack = model.judge(fake, y)
        loss_g = -fake_logits.mean() if wasserstein else F.softplus(-fake_logits).mean()
        if auxiliary and supervised:
            loss_g = loss_g + F.binary_cross_entropy_with_logits(fake_attack, y)
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()
    return model.eval()


def timegan_features(x, epochs):
    """Compact TimeGAN with recovery, latent dynamics and adversarial objectives."""
    width = x.shape[-1]
    def recurrent(inp, out):
        return nn.Sequential(Sequence(inp, 'gru'), nn.Linear(16, out))
    embed, recover = recurrent(width, 8), recurrent(8, width)
    generate, supervise, critic = recurrent(8, 8), recurrent(8, 8), recurrent(8, 1)
    ae = torch.optim.Adam([*embed.parameters(), *recover.parameters()], lr=.001)
    gen = torch.optim.Adam([*generate.parameters(), *supervise.parameters()], lr=.001)
    disc = torch.optim.Adam(critic.parameters(), lr=.001)
    for _ in range(epochs):
        ae.zero_grad()
        F.mse_loss(recover(embed(x)), x).backward()
        ae.step()
    for _ in range(epochs):
        h = embed(x).detach()
        gen.zero_grad()
        F.mse_loss(supervise(h)[:, :-1], h[:, 1:]).backward()
        gen.step()
    for _ in range(epochs):
        h = embed(x)
        fake = supervise(generate(torch.randn_like(h)))
        disc.zero_grad()
        (F.softplus(-critic(h.detach())).mean()+F.softplus(critic(fake.detach())).mean()).backward()
        disc.step()
        gen.zero_grad()
        rec = recover(fake)
        loss = F.softplus(-critic(fake)).mean() + F.mse_loss(supervise(h.detach())[:, :-1], h.detach()[:, 1:])
        loss = loss + (rec.mean(0)-x.mean(0)).abs().mean() + (rec.std(0, unbiased=False)-x.std(0, unbiased=False)).abs().mean()
        loss.backward()
        gen.step()
        ae.zero_grad()
        h = embed(x)
        (F.mse_loss(recover(h), x) + .1*F.mse_loss(supervise(h)[:, :-1], h[:, 1:])).backward()
        ae.step()
    return embed.eval()


def classifier(train, y, arch, epochs):
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Sequence(train.shape[-1], arch)
            self.output = nn.Linear(16, 1)

        def forward(self, a):
            return self.output(self.encoder(a).mean(1)).flatten()
    head = Head()
    opt = torch.optim.Adam(head.parameters(), lr=.003)
    for _ in range(epochs):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(head(train), y).backward()
        opt.step()
    return head.eval()
