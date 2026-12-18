from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config.diffusion_config import DiffusionGeneratorConfig


def diffusion_mask_probability(t: torch.Tensor, cfg: DiffusionGeneratorConfig) -> torch.Tensor:
    denom = max(1, int(cfg.num_diffusion_steps) - 1)
    frac = t.float() / float(denom)
    return float(cfg.min_mask_prob) + frac * (float(cfg.max_mask_prob) - float(cfg.min_mask_prob))


def corrupt_diffusion_tokens(
    clean_tokens: torch.Tensor,
    token_mask: torch.Tensor,
    t: torch.Tensor,
    cfg: DiffusionGeneratorConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    probs = diffusion_mask_probability(t.to(clean_tokens.device), cfg).unsqueeze(1)
    corrupt_mask = (torch.rand_like(clean_tokens.float()) < probs) & token_mask.bool()
    corrupted = clean_tokens.clone()
    if corrupt_mask.any():
        random_repl = torch.rand_like(clean_tokens.float()) < float(cfg.random_replace_prob)
        random_tokens = torch.randint(
            low=int(cfg.a_token_id),
            high=int(cfg.n_token_id) + 1,
            size=clean_tokens.shape,
            dtype=clean_tokens.dtype,
            device=clean_tokens.device,
        )
        corrupted = torch.where(corrupt_mask & random_repl, random_tokens, corrupted)
        corrupted = torch.where(
            corrupt_mask & ~random_repl,
            torch.full_like(corrupted, int(cfg.mask_token_id)),
            corrupted,
        )
    corrupted = torch.where(token_mask.bool(), corrupted, torch.full_like(corrupted, int(cfg.pad_token_id)))
    return corrupted, corrupt_mask


class RawSiteConditioner(nn.Module):
    def __init__(self, cfg: DiffusionGeneratorConfig) -> None:
        super().__init__()
        in_dim = int(cfg.raw_lock_dim) + int(cfg.raw_esm_dim) + 3
        self.proj = nn.Sequential(
            nn.Linear(in_dim, cfg.site_emb_dim),
            nn.LayerNorm(cfg.site_emb_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.site_emb_dim, cfg.site_emb_dim),
            nn.LayerNorm(cfg.site_emb_dim),
        )

    def forward(self, raw_site: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        x_lock = raw_site["x_lock"]
        x_esm = raw_site.get("x_esm")
        if x_esm is None:
            x_esm = torch.zeros((*x_lock.shape[:2], 0), dtype=x_lock.dtype, device=x_lock.device)
        pos = raw_site["pos"]
        node_mask = raw_site["node_mask"].bool()
        feats = torch.cat([x_lock, x_esm, pos], dim=-1)
        return self.proj(feats), node_mask


class DiffusionDenoiserLayer(nn.Module):
    def __init__(self, cfg: DiffusionGeneratorConfig) -> None:
        super().__init__()
        self.self_ln = nn.LayerNorm(cfg.hidden_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=cfg.hidden_dim,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.cross_ln = nn.LayerNorm(cfg.hidden_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=cfg.hidden_dim,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
            batch_first=True,
            kdim=cfg.site_emb_dim,
            vdim=cfg.site_emb_dim,
        )
        self.ffn_ln = nn.LayerNorm(cfg.hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.dim_feedforward),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.dim_feedforward, cfg.hidden_dim),
            nn.Dropout(cfg.dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        seq_padding_mask: torch.Tensor,
        site_emb: torch.Tensor,
        site_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        z = self.self_ln(x)
        self_out, _ = self.self_attn(z, z, z, key_padding_mask=seq_padding_mask, need_weights=False)
        x = x + self_out
        z = self.cross_ln(x)
        cross_out, _ = self.cross_attn(
            z,
            site_emb,
            site_emb,
            key_padding_mask=site_padding_mask,
            need_weights=False,
        )
        x = x + cross_out
        return x + self.ffn(self.ffn_ln(x))


class SiteConditionedDiffusionGeneratorModel(nn.Module):
    def __init__(self, cfg: DiffusionGeneratorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.hidden_dim, padding_idx=cfg.pad_token_id)
        self.pos_embed = nn.Embedding(cfg.max_seq_len + 1, cfg.hidden_dim)
        self.time_embed = nn.Embedding(cfg.num_diffusion_steps, cfg.hidden_dim)
        self.length_embed = (
            nn.Embedding(cfg.length_token_bins + 1, cfg.hidden_dim)
            if bool(cfg.use_length_conditioning)
            else None
        )
        self.raw_site_conditioner = RawSiteConditioner(cfg) if bool(cfg.use_raw_site_conditioner) else None
        self.layers = nn.ModuleList([DiffusionDenoiserLayer(cfg) for _ in range(cfg.num_layers)])
        self.final_ln = nn.LayerNorm(cfg.hidden_dim)
        self.output = nn.Linear(cfg.hidden_dim, cfg.vocab_size)

    def _empty_site(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        emb = torch.zeros((batch_size, 1, int(self.cfg.site_emb_dim)), dtype=dtype, device=device)
        mask = torch.ones((batch_size, 1), dtype=torch.bool, device=device)
        return emb, mask

    def _prepare_site(
        self,
        batch_size: int,
        site_emb: torch.Tensor | None,
        site_mask: torch.Tensor | None,
        raw_site: dict[str, torch.Tensor] | None,
        unconditional: bool = False,
        conditioning_dropout_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = next(self.parameters()).device
        dtype = self.token_embed.weight.dtype
        if unconditional:
            return self._empty_site(batch_size, device=device, dtype=dtype)
        if site_emb is None:
            if raw_site is None or self.raw_site_conditioner is None:
                return self._empty_site(batch_size, device=device, dtype=dtype)
            raw_site = {k: v.to(device) for k, v in raw_site.items()}
            site_emb, site_mask = self.raw_site_conditioner(raw_site)
        else:
            site_emb = site_emb.to(device)
            if site_emb.ndim == 2:
                site_emb = site_emb.unsqueeze(1)
            if site_mask is None:
                site_mask = torch.ones(site_emb.shape[:2], dtype=torch.bool, device=device)
            else:
                site_mask = site_mask.to(device).bool()
        if conditioning_dropout_mask is not None and bool(conditioning_dropout_mask.any()):
            drop = conditioning_dropout_mask.to(device).bool()
            site_emb = site_emb.clone()
            site_mask = site_mask.clone()
            site_emb[drop] = 0.0
            site_mask[drop] = False
            site_mask[drop, 0] = True
        return site_emb, site_mask

    def forward(
        self,
        noisy_tokens: torch.Tensor,
        t: torch.Tensor,
        token_mask: torch.Tensor,
        site_emb: torch.Tensor | None = None,
        site_mask: torch.Tensor | None = None,
        raw_site: dict[str, torch.Tensor] | None = None,
        length_bin: torch.Tensor | None = None,
        unconditional: bool = False,
        conditioning_dropout_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if noisy_tokens.ndim != 2:
            raise ValueError("noisy_tokens must have shape [B, L]")
        batch_size, seq_len = noisy_tokens.shape
        if seq_len > int(self.cfg.max_seq_len):
            raise ValueError(f"sequence length {seq_len} exceeds diffusion max_seq_len={self.cfg.max_seq_len}")
        device = noisy_tokens.device
        pos = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, seq_len)
        x = self.token_embed(noisy_tokens) + self.pos_embed(pos)
        x = x + self.time_embed(t.to(device)).unsqueeze(1)
        if self.length_embed is not None and length_bin is not None:
            x = x + self.length_embed(length_bin.to(device)).unsqueeze(1)

        cond, cond_mask = self._prepare_site(
            batch_size=batch_size,
            site_emb=site_emb,
            site_mask=site_mask,
            raw_site=raw_site,
            unconditional=unconditional,
            conditioning_dropout_mask=conditioning_dropout_mask,
        )
        seq_padding_mask = ~token_mask.bool()
        site_padding_mask = ~cond_mask.bool()
        for layer in self.layers:
            x = layer(x, seq_padding_mask, cond, site_padding_mask)
        logits = self.output(self.final_ln(x))
        logits[..., int(self.cfg.pad_token_id)] = -1e4
        logits[..., int(self.cfg.mask_token_id)] = -1e4
        return logits

    def denoising_loss(
        self,
        clean_tokens: torch.Tensor,
        token_mask: torch.Tensor,
        site_emb: torch.Tensor | None = None,
        site_mask: torch.Tensor | None = None,
        raw_site: dict[str, torch.Tensor] | None = None,
        length_bin: torch.Tensor | None = None,
        sample_weight: torch.Tensor | None = None,
        conditioning_dropout_prob: float | None = None,
        t: torch.Tensor | None = None,
        t_max: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        batch_size = clean_tokens.size(0)
        if t is None:
            high = int(self.cfg.num_diffusion_steps)
            if t_max is not None:
                high = min(high, max(1, int(t_max) + 1))
            t = torch.randint(
                low=0,
                high=high,
                size=(batch_size,),
                dtype=torch.long,
                device=clean_tokens.device,
            )
        else:
            t = t.to(clean_tokens.device).long().clamp(min=0, max=int(self.cfg.num_diffusion_steps) - 1)
        noisy, corrupt_mask = corrupt_diffusion_tokens(clean_tokens, token_mask, t, self.cfg)
        drop_prob = float(self.cfg.conditioning_dropout_prob if conditioning_dropout_prob is None else conditioning_dropout_prob)
        drop_mask = None
        if drop_prob > 0:
            drop_mask = torch.rand((batch_size,), device=clean_tokens.device) < drop_prob
        logits = self(
            noisy,
            t=t,
            token_mask=token_mask,
            site_emb=site_emb,
            site_mask=site_mask,
            raw_site=raw_site,
            length_bin=length_bin,
            conditioning_dropout_mask=drop_mask,
        )
        per_token = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            clean_tokens.reshape(-1),
            reduction="none",
            ignore_index=int(self.cfg.pad_token_id),
            label_smoothing=float(self.cfg.label_smoothing),
        ).view_as(clean_tokens)
        if str(self.cfg.loss_on) == "corrupted":
            loss_mask = corrupt_mask.float()
            empty_rows = loss_mask.sum(dim=1) < 1.0
            if bool(empty_rows.any()):
                loss_mask[empty_rows] = token_mask.float()[empty_rows]
        else:
            loss_mask = token_mask.float()
        per_seq = (per_token * loss_mask).sum(dim=1) / loss_mask.sum(dim=1).clamp(min=1.0)
        if sample_weight is not None:
            weights = sample_weight.to(per_seq.device, dtype=per_seq.dtype).clamp(min=0.0)
            loss = (per_seq * weights).sum() / weights.sum().clamp(min=1e-6)
        else:
            loss = per_seq.mean()
        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            valid = token_mask.float()
            token_acc = ((pred == clean_tokens) & token_mask.bool()).float().sum() / valid.sum().clamp(min=1.0)
            corrupt_frac = corrupt_mask.float().sum() / valid.sum().clamp(min=1.0)
        return loss, {
            "token_acc": float(token_acc.detach().cpu()),
            "corrupt_frac": float(corrupt_frac.detach().cpu()),
            "t_mean": float(t.float().mean().detach().cpu()),
            "t_max": float(t.max().detach().cpu()),
        }

    @torch.no_grad()
    def sample(
        self,
        lengths: torch.Tensor,
        site_emb: torch.Tensor | None = None,
        site_mask: torch.Tensor | None = None,
        raw_site: dict[str, torch.Tensor] | None = None,
        length_bin: torch.Tensor | None = None,
        temperature: float | None = None,
        guidance_scale: float | None = None,
        allow_n: bool | None = None,
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        lengths = lengths.to(device).long().clamp(min=1, max=int(self.cfg.max_seq_len))
        batch_size = int(lengths.size(0))
        max_len = int(lengths.max().item()) if batch_size else 1
        token_mask = torch.arange(max_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
        current = torch.full((batch_size, max_len), int(self.cfg.mask_token_id), dtype=torch.long, device=device)
        if length_bin is None and self.length_embed is not None:
            bins = []
            for value in lengths.detach().cpu().tolist():
                idx = max(0, (int(value) - 15) // 5) + 1
                bins.append(min(idx, int(self.cfg.length_token_bins)))
            length_bin = torch.tensor(bins, dtype=torch.long, device=device)
        elif length_bin is not None:
            length_bin = length_bin.to(device)

        temp = float(self.cfg.default_temperature if temperature is None else temperature)
        guide = float(self.cfg.default_guidance_scale if guidance_scale is None else guidance_scale)
        use_n = bool(self.cfg.sample_allow_n if allow_n is None else allow_n)
        site_emb_dev = site_emb.to(device) if site_emb is not None else None
        site_mask_dev = site_mask.to(device) if site_mask is not None else None
        raw_dev = {k: v.to(device) for k, v in raw_site.items()} if raw_site is not None else None

        for step in reversed(range(int(self.cfg.num_diffusion_steps))):
            t = torch.full((batch_size,), int(step), dtype=torch.long, device=device)
            cond_logits = self(
                current,
                t=t,
                token_mask=token_mask,
                site_emb=site_emb_dev,
                site_mask=site_mask_dev,
                raw_site=raw_dev,
                length_bin=length_bin,
            )
            if guide != 1.0:
                uncond_logits = self(
                    current,
                    t=t,
                    token_mask=token_mask,
                    length_bin=length_bin,
                    unconditional=True,
                )
                logits = uncond_logits + guide * (cond_logits - uncond_logits)
            else:
                logits = cond_logits
            logits[..., int(self.cfg.pad_token_id)] = -1e4
            logits[..., int(self.cfg.mask_token_id)] = -1e4
            if not use_n:
                logits[..., int(self.cfg.n_token_id)] = -1e4
            probs = F.softmax(logits / max(temp, 1e-6), dim=-1)
            sampled = torch.multinomial(probs.reshape(-1, probs.size(-1)), num_samples=1).view(batch_size, max_len)
            replace_prob = diffusion_mask_probability(t, self.cfg).unsqueeze(1)
            replace = (torch.rand_like(current.float()) < replace_prob) & token_mask
            current = torch.where(replace | (current == int(self.cfg.mask_token_id)), sampled, current)
        return torch.where(token_mask, current, torch.full_like(current, int(self.cfg.pad_token_id)))
