"""Conditional adversarial inpainting of honest QKD window sequences."""

from copy import deepcopy
from math import ceil

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .models import batches, seed_all


HIDDEN = 32


class MaskedDiscriminator(nn.Module):
    def __init__(self, condition_size, output_size):
        super().__init__()
        self.context = nn.GRU(condition_size, HIDDEN, batch_first=True)
        self.classifier = nn.Sequential(nn.Linear(HIDDEN + output_size, HIDDEN),
                                        nn.LeakyReLU(.2), nn.Linear(HIDDEN, 1))

    def forward(self, condition, candidate):
        context, _ = self.context(condition)
        return self.classifier(torch.cat((context, candidate), -1)).squeeze(-1)


class MaskedGenerator(nn.Module):
    def __init__(self, condition_size, output_size):
        super().__init__()
        self.context = nn.GRU(condition_size, HIDDEN, batch_first=True)
        self.output = nn.Linear(HIDDEN, output_size)

    def forward(self, condition):
        context, _ = self.context(condition)
        return self.output(context)


def inpainting_inputs(values, observed, hidden):
    """Real feature availability stays visible; artificial masks hide values."""
    visible = values.masked_fill(hidden[..., None], 0)
    return torch.cat((visible, observed.float(), hidden[..., None].float()), -1)


def window_errors(generated, values, valid_features):
    return ((generated - values).abs() * valid_features).sum(-1) / valid_features.sum(-1).clamp_min(1)


@torch.inference_mode()
def masked_errors(generator, values, valid_features, observed, args):
    """Score all windows with preceding context using a fixed block partition."""
    generator.eval()
    for ids in batches(len(values), args.batch_size):
        a, valid, real = (torch.as_tensor(v[ids], device=args.device)
                          for v in (values, valid_features, observed))
        present = valid.any(-1)
        eligible = present & (present.cumsum(-1) > 1)
        errors = torch.zeros_like(present, dtype=a.dtype)
        windows = a.shape[1]
        block = max(1, ceil(args.mask_fraction * (windows - 1)))
        positions = torch.arange(windows, device=a.device)
        for start in range(1, windows, block):
            hidden = eligible & (positions >= start) & (positions < start + block)
            candidate = generator(inpainting_inputs(a, real, hidden))
            errors = torch.where(hidden, window_errors(candidate, a, valid), errors)
        yield errors.cpu().numpy(), eligible.cpu().numpy()


def gan_scores(generator, values, valid_features, observed, args):
    return np.asarray([np.quantile(row[mask], .95)
                       for errors, eligible in masked_errors(generator, values, valid_features, observed, args)
                       for row, mask in zip(errors, eligible)])


def fit_masked_gan(values, valid_features, observed, train, val, args, seed, training_mask):
    """Alternate real/fake discrimination and conditional reconstruction."""
    seed_all(seed)
    output_size = values.shape[-1]
    condition_size = output_size + observed.shape[-1] + 1
    generator = MaskedGenerator(condition_size, output_size).to(args.device)
    discriminator = MaskedDiscriminator(condition_size, output_size).to(args.device)
    g_optimizer = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(.5, .999))
    d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(.5, .999))
    rng = np.random.default_rng(seed)
    mask_rng = torch.Generator(device=args.device).manual_seed(seed)
    history, stale, best = [], 0, float('inf')
    for epoch in range(args.gan_epochs):
        generator.train()
        discriminator.train()
        losses = []
        for batch in batches(len(train), args.batch_size, rng):
            ids = train[batch]
            a, valid, real = (torch.as_tensor(v[ids], device=args.device)
                              for v in (values, valid_features, observed))
            hidden = training_mask(valid.any(-1), mask_rng, args.mask_fraction)
            condition = inpainting_inputs(a, real, hidden)
            generated = generator(condition)
            candidate = generated.masked_fill(~valid, 0)
            real_logits = discriminator(condition, a)[hidden]
            fake_logits = discriminator(condition, candidate.detach())[hidden]
            d_loss = (F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()) / 2
            d_optimizer.zero_grad()
            d_loss.backward()
            d_optimizer.step()

            discriminator.requires_grad_(False)
            fake_logits = discriminator(condition, candidate)[hidden]
            reconstruction = window_errors(generated, a, valid)[hidden].mean()
            g_loss = F.softplus(-fake_logits).mean() + 10. * reconstruction
            g_optimizer.zero_grad()
            g_loss.backward()
            g_optimizer.step()
            discriminator.requires_grad_(True)
            losses.append((float(d_loss.detach()), float(g_loss.detach())))

        validation = [row[mask].mean()
                      for error, eligible in masked_errors(
                          generator, values[val], valid_features[val], observed[val], args)
                      for row, mask in zip(error, eligible)]
        val_loss = float(np.mean(validation))
        d_loss, g_loss = np.mean(losses, axis=0)
        if not np.isfinite([val_loss, d_loss, g_loss]).all():
            raise ValueError('Non-finite GAN training loss')
        history.append(dict(epoch=epoch + 1, discriminator_loss=float(d_loss),
                            generator_loss=float(g_loss), honest_validation_error=val_loss))
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f'  GAN epoch {epoch + 1}, honest validation error {val_loss:.5f}', flush=True)
        if val_loss < best - 1e-4:
            best, stale = val_loss, 0
            best_generator = deepcopy(generator.state_dict())
            best_discriminator = deepcopy(discriminator.state_dict())
        else:
            stale += 1
            if stale >= args.patience:
                break
    generator.load_state_dict(best_generator)
    discriminator.load_state_dict(best_discriminator)
    return generator, discriminator.cpu(), history
