"""Regional BiomedCLIP evidence for shortlists of full reports."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class RegionalEvidence(nn.Module):
    """Add sentence-to-region evidence to a separately computed retrieval score.

    Both inputs are frozen BiomedCLIP features. The learned maps keep each
    region and sentence separate, so a sentence can find support in one region
    rather than averaging over an entire view before matching.
    """

    def __init__(
        self,
        *,
        dimension=512,
        rank=128,
        region_reduction="lse",
        report_reduction="mean",
        initial_weight=0.02,
        max_weight=0.25,
        region_temperature=0.07,
        report_temperature=0.12,
        contrast=0.0,
        adapt_text=True,
    ):
        super().__init__()
        if not 1 <= rank <= dimension:
            raise ValueError("Projection rank must fit the BiomedCLIP feature dimension")
        if region_reduction not in {"max", "top3", "lse", "mean"}:
            raise ValueError(f"Unknown region reduction: {region_reduction}")
        if report_reduction not in {"mean", "weakest", "hybrid"}:
            raise ValueError(f"Unknown report reduction: {report_reduction}")
        if not (region_temperature > 0 and report_temperature > 0 and 0 <= contrast <= 1):
            raise ValueError("Temperatures must be positive and contrast must be in [0, 1]")
        if not abs(initial_weight) < max_weight:
            raise ValueError("The initial weight must lie strictly inside the gate range")

        self.dimension = dimension
        self.rank = rank
        self.region_reduction = region_reduction
        self.report_reduction = report_reduction
        self.max_weight = float(max_weight)
        self.region_temperature = float(region_temperature)
        self.report_temperature = float(report_temperature)
        self.contrast = float(contrast)
        self.image_projection = nn.Linear(dimension, rank, bias=False)
        self.text_projection = nn.Linear(dimension, rank, bias=False)
        self.text_projection.requires_grad_(adapt_text)
        self.gate = nn.Parameter(torch.tensor(math.atanh(initial_weight / max_weight)))

        # Start both sides in the same projected space. The fixed draw makes
        # the zero-shot regional readout and comparisons across runs repeatable.
        generator = torch.Generator(device="cpu").manual_seed(20261201)
        sample = torch.randn(dimension, rank, generator=generator, device="cpu", dtype=torch.float32)
        basis = torch.linalg.qr(sample).Q.T
        with torch.no_grad():
            self.image_projection.weight.copy_(basis)
            self.text_projection.weight.copy_(basis)

    @property
    def weight(self):
        return self.max_weight * self.gate.tanh()

    def project_regions(self, regions):
        """Map [B,views,regions,512] or [B,regions,512] to unit [B,R,rank]."""
        if regions.ndim == 4:
            regions = regions.flatten(1, 2)
        if regions.ndim != 3 or regions.shape[-1] != self.dimension or regions.shape[-2] == 0:
            raise ValueError("Expected a nonempty set of BiomedCLIP regions per image")
        mapped = self.image_projection(regions.to(self.image_projection.weight.dtype))
        return F.normalize(mapped.float(), dim=-1)

    def project_sentences(self, sentences):
        """Map [...,sentences,512] to unit vectors, leaving padded zeros at zero."""
        if sentences.ndim < 3 or sentences.shape[-1] != self.dimension:
            raise ValueError("Expected a bank of BiomedCLIP sentence vectors")
        mapped = self.text_projection(sentences.to(self.text_projection.weight.dtype))
        return F.normalize(mapped.float(), dim=-1)

    def _sentence_support(self, similarities):
        # The region dimension includes tokens from both views. Resolution-
        # normalized log-sum-exp avoids a larger score just for having more cells.
        mean = similarities.mean(1)
        if self.region_reduction == "max":
            support = similarities.amax(1)
        elif self.region_reduction == "top3":
            count = min(3, similarities.shape[1])
            support = similarities.topk(count, dim=1).values.mean(1)
        elif self.region_reduction == "lse":
            temperature = self.region_temperature
            support = temperature * (
                torch.logsumexp(similarities / temperature, dim=1)
                - math.log(similarities.shape[1])
            )
        else:
            support = mean
        return support - self.contrast * mean

    def score_projected(self, regions, sentences, sentence_mask):
        """Score projected [B,R,rank] regions and [B,K,S,rank] sentences."""
        if (sentences.ndim != 4 or regions.ndim != 3 or len(regions) != len(sentences)
                or regions.shape[-1] != self.rank or sentences.shape[-1] != self.rank
                or sentence_mask.shape != sentences.shape[:-1]
                or min(regions.shape[1], sentences.shape[1], sentences.shape[2]) == 0):
            raise ValueError("Projected regions, candidate sentences and their mask disagree")
        batch, candidates, count, _ = sentences.shape
        dot = torch.bmm(regions, sentences.flatten(1, 2).transpose(1, 2)).float()
        support = self._sentence_support(dot).reshape(batch, candidates, count)
        mask = sentence_mask.bool()
        totals = mask.sum(-1)
        safe_totals = totals.clamp_min(1)
        average = support.masked_fill(~mask, 0).sum(-1) / safe_totals
        if self.report_reduction == "mean":
            report = average
        else:
            # A soft minimum emphasizes weakly supported statements without
            # making one poorly represented sentence solely determine the rank.
            temperature = self.report_temperature
            scaled = (-support / temperature).masked_fill(~mask, -1e5)
            minimum = -temperature * (torch.logsumexp(scaled, dim=-1) - safe_totals.log())
            report = minimum if self.report_reduction == "weakest" else 0.5 * (average + minimum)
        return self.weight * report.masked_fill(totals == 0, 0)

    def forward(self, regions, sentences, sentence_mask):
        """Return a [B,K] correction for per-query candidate features."""
        return self.score_projected(
            self.project_regions(regions), self.project_sentences(sentences), sentence_mask
        )

    def score_bank(self, regions, sentence_bank, mask_bank, candidates):
        """Project each shortlisted report only once before gathering its features."""
        if (candidates.ndim != 2 or sentence_bank.ndim != 3
                or mask_bank.shape != sentence_bank.shape[:-1]):
            raise ValueError("Expected a sentence bank and per-query candidate indices")
        unique, inverse = torch.unique(candidates, return_inverse=True)
        projected = self.project_sentences(sentence_bank[unique])
        return self.score_projected(
            self.project_regions(regions), projected[inverse], mask_bank[candidates]
        )
