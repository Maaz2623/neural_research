"""Screen jointly learned latent key/value memory on causal byte prediction."""
from __future__ import annotations

import copy
import argparse
import json
import math
import platform
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from architectures.baselines.pytorch_sequence import RecurrentBaseline, parameter_count
from architectures.experimental.learned_associative_byte_lm_v01 import LearnedAssociativeByteLM
from architectures.experimental.compact_open_address_byte_ngram_v01 import CompactOpenAddressByteNgramV01

EXP = "M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01"


def rss_bytes() -> int:
    return psutil.Process().memory_info().rss


def total_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def make_batches(train: torch.Tensor, cfg: dict, seed: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed + 300000)
    result = []
    total_steps = max(cfg["pretrain_steps"] + cfg["memory_steps"], cfg["matched_gru_steps"])
    ctx = cfg["context_length"]
    for _ in range(total_steps):
        starts = torch.randint(0, len(train) - ctx - 1, (cfg["batch_size"],), generator=gen)
        seqs = torch.stack([train[int(i):int(i) + ctx + 1] for i in starts])
        result.append((seqs[:, :-1].contiguous(), seqs[:, 1:].contiguous()))
    return result


def train_lm(model: RecurrentBaseline, batches: list[tuple[torch.Tensor, torch.Tensor]],
             cfg: dict, optimizer=None) -> tuple[torch.optim.Optimizer, float, int]:
    if optimizer is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                      weight_decay=cfg["weight_decay"])
    model.train()
    peak = rss_bytes()
    start = time.perf_counter()
    for step, (x, y) in enumerate(batches):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
        optimizer.step()
        if step % 25 == 0:
            peak = max(peak, rss_bytes())
    return optimizer, time.perf_counter() - start, peak


def train_associative(model: LearnedAssociativeByteLM,
                      batches: list[tuple[torch.Tensor, torch.Tensor]], cfg: dict,
                      freeze_backbone: bool) -> tuple[float, int]:
    if freeze_backbone:
        for parameter in model.backbone.parameters():
            parameter.requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    model.train()
    peak = rss_bytes()
    start = time.perf_counter()
    for step, (x, y) in enumerate(batches):
        optimizer.zero_grad(set_to_none=True)
        base, memory, gate, _ = model.forward_local(x, y)
        mixture = (1.0 - gate) * base + gate * memory
        loss = -mixture.gather(-1, y.unsqueeze(-1)).clamp_min(1e-9).log().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, cfg["gradient_clip"])
        optimizer.step()
        if step % 25 == 0:
            peak = max(peak, rss_bytes())
    return time.perf_counter() - start, peak


def extract_hidden(backbone: RecurrentBaseline, raw: bytes, end_positions: np.ndarray,
                   context_length: int, batch_size: int) -> np.ndarray:
    chunks = []
    backbone.eval()
    with torch.no_grad():
        for start in range(0, len(end_positions), batch_size):
            selected = end_positions[start:start + batch_size]
            windows = np.stack([
                np.frombuffer(raw[int(end) - context_length + 1:int(end) + 1], dtype=np.uint8)
                for end in selected
            ]).copy()
            tokens = torch.from_numpy(windows.astype(np.int64, copy=False))
            embedded = backbone.embedding(tokens)
            hidden, _ = backbone.recurrent(embedded)
            chunks.append(hidden[:, -1].cpu().numpy().astype(np.float32, copy=True))
    return np.concatenate(chunks, axis=0)


def eval_windows(raw: bytes, target_positions: np.ndarray, context_length: int,
                 batch_size: int):
    for start in range(0, len(target_positions), batch_size):
        selected = target_positions[start:start + batch_size]
        seqs = np.stack([
            np.frombuffer(raw[int(pos) - context_length:int(pos) + 1], dtype=np.uint8)
            for pos in selected
        ]).copy()
        seqs_t = torch.from_numpy(seqs.astype(np.int64, copy=False))
        yield seqs_t[:, :-1], seqs_t[:, 1:], seqs_t[:, -1]


def probs_metrics(probs: torch.Tensor, targets: torch.Tensor) -> dict:
    picked = probs.gather(1, targets[:, None]).squeeze(1).clamp_min(1e-9)
    return {
        "nll": float(-picked.log().mean()),
        "accuracy": float((probs.argmax(-1) == targets).float().mean()),
    }


def score_backbone(backbone: RecurrentBaseline, raw: bytes, positions: np.ndarray,
                   cfg: dict) -> tuple[dict, float]:
    logits_parts = []
    targets_parts = []
    start = time.perf_counter()
    backbone.eval()
    with torch.no_grad():
        for x, _y, target in eval_windows(raw, positions, cfg["context_length"], cfg["inference_batch_size"]):
            hidden, _ = backbone.recurrent(backbone.embedding(x))
            logits_parts.append(backbone.output(hidden[:, -1]).softmax(-1))
            targets_parts.append(target)
    probs = torch.cat(logits_parts)
    targets = torch.cat(targets_parts)
    return probs_metrics(probs, targets), time.perf_counter() - start


def build_global_bank(model: LearnedAssociativeByteLM, raw: bytes, train_end: int,
                      cfg: dict) -> tuple[torch.Tensor, torch.Tensor, float, int]:
    ctx = cfg["context_length"]
    end_positions = np.arange(ctx - 1, train_end - 1, cfg["memory_write_stride"], dtype=np.int64)
    start = time.perf_counter()
    hidden = extract_hidden(model.backbone, raw, end_positions, ctx, cfg["inference_batch_size"])
    with torch.no_grad():
        keys = []
        for i in range(0, len(hidden), cfg["inference_batch_size"]):
            h = torch.from_numpy(hidden[i:i + cfg["inference_batch_size"]])
            keys.append(model.address(h, "key"))
        bank_keys = torch.cat(keys, dim=0).contiguous()
    values = torch.tensor([raw[int(p) + 1] for p in end_positions], dtype=torch.long)
    elapsed = time.perf_counter() - start
    state_bytes = bank_keys.numel() * bank_keys.element_size() + values.numel() * values.element_size()
    return bank_keys, values, elapsed, state_bytes


def retrieve_global(model: LearnedAssociativeByteLM, hidden: torch.Tensor,
                    bank_keys: torch.Tensor, bank_values: torch.Tensor,
                    top_k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query = model.address(hidden, "query")
    scores = torch.matmul(query, bank_keys.T) * model.logit_scale
    k = min(top_k, bank_keys.shape[0])
    top_scores, top_indices = scores.topk(k, dim=-1)
    weights = top_scores.softmax(-1)
    labels = bank_values[top_indices]
    distribution = torch.zeros(hidden.shape[0], 256, dtype=weights.dtype)
    distribution.scatter_add_(1, labels, weights)
    entropy = -(weights * weights.clamp_min(1e-12).log()).sum(-1, keepdim=True) / math.log(max(2, k))
    max_similarity = (top_scores[:, :1] / model.logit_scale).clamp(-1, 1)
    gate = model.gate_from_features(hidden, max_similarity, entropy)
    return distribution, gate, weights, labels[:, 0]


def collect_global_components(model: LearnedAssociativeByteLM, bank: tuple[torch.Tensor, torch.Tensor],
                              raw: bytes, positions: np.ndarray, cfg: dict) -> tuple[dict, float]:
    bank_keys, bank_values = bank
    probs_parts = []
    targets_parts = []
    gate_parts = []
    retrieval_correct = []
    start = time.perf_counter()
    model.eval()
    with torch.no_grad():
        for x, _y, target in eval_windows(raw, positions, cfg["context_length"], cfg["inference_batch_size"]):
            hidden_all = model.hidden_states(x)
            hidden = hidden_all[:, -1]
            base = model.backbone.output(hidden).softmax(-1)
            memory, gate, weights, nearest = retrieve_global(model, hidden, bank_keys, bank_values, cfg["top_k"])
            probs_parts.append(base)
            probs_parts[-1] = torch.cat([probs_parts[-1], memory, gate], dim=1)
            targets_parts.append(target)
            gate_parts.append(gate)
            retrieval_correct.append((nearest == target).float())
    components = {
        "base": torch.cat(probs_parts)[:, :256],
        "memory": torch.cat(probs_parts)[:, 256:512],
        "gate": torch.cat(gate_parts),
        "targets": torch.cat(targets_parts),
        "retrieval_top1_accuracy": float(torch.cat(retrieval_correct).mean()),
    }
    return components, time.perf_counter() - start


def apply_global_components(components: dict, scale_multiplier: float) -> dict:
    effective = (scale_multiplier * components["gate"]).clamp(0.0, 1.0)
    probs = (1.0 - effective) * components["base"] + effective * components["memory"]
    metrics = probs_metrics(probs, components["targets"])
    metrics["mean_gate"] = float(effective.mean())
    metrics["retrieval_top1_accuracy"] = components["retrieval_top1_accuracy"]
    return metrics


def score_global(model: LearnedAssociativeByteLM, bank: tuple[torch.Tensor, torch.Tensor],
                 raw: bytes, positions: np.ndarray, cfg: dict,
                 scale_multiplier: float) -> tuple[dict, float, float]:
    components, elapsed = collect_global_components(model, bank, raw, positions, cfg)
    metrics = apply_global_components(components, scale_multiplier)
    return metrics, elapsed, float(((scale_multiplier * components["gate"]).clamp(0.0, 1.0)).std())


def collect_local_components(model: LearnedAssociativeByteLM, raw: bytes, positions: np.ndarray,
                             cfg: dict) -> tuple[dict, float]:
    probs_parts = []
    memory_parts = []
    targets_parts = []
    gate_parts = []
    start = time.perf_counter()
    model.eval()
    with torch.no_grad():
        for x, y, target in eval_windows(raw, positions, cfg["context_length"], cfg["inference_batch_size"]):
            base, memory, gate, _ = model.forward_local(x, y)
            probs_parts.append(base[:, -1, :])
            memory_parts.append(memory[:, -1, :])
            targets_parts.append(target)
            gate_parts.append(gate[:, -1, :])
    components = {"base": torch.cat(probs_parts), "memory": torch.cat(memory_parts),
                  "targets": torch.cat(targets_parts), "gate": torch.cat(gate_parts)}
    return components, time.perf_counter() - start


def apply_local_components(components: dict, scale_multiplier: float) -> dict:
    effective = (scale_multiplier * components["gate"]).clamp(0.0, 1.0)
    probs = (1.0 - effective) * components["base"] + effective * components["memory"]
    targets = components["targets"]
    metrics = probs_metrics(probs, targets)
    metrics["mean_gate"] = float(effective.mean())
    return metrics


def score_local(model: LearnedAssociativeByteLM, raw: bytes, positions: np.ndarray,
                cfg: dict, scale_multiplier: float) -> tuple[dict, float]:
    components, elapsed = collect_local_components(model, raw, positions, cfg)
    return apply_local_components(components, scale_multiplier), elapsed


def choose_scale(score_fn, grid: list[float]) -> tuple[float, dict]:
    scored = [(score_fn(scale)["nll"], scale) for scale in grid]
    best = min(scored)
    return float(best[1]), {"grid_nll": [{"scale": scale, "nll": nll} for nll, scale in scored]}


def score_ngram(index, raw: bytes, positions: np.ndarray, base_probs: torch.Tensor,
                grid: list[float]) -> tuple[dict, float, float]:
    targets = torch.tensor([raw[int(p)] for p in positions], dtype=torch.long)
    start = time.perf_counter()
    distribution, _stats = index.features(positions.tolist(), raw, exclude_current=False, backoff=True)
    retrieval_seconds = time.perf_counter() - start
    distribution = distribution.float()
    alpha_rows = []
    for alpha in grid:
        mix = (1.0 - alpha) * base_probs + alpha * distribution
        alpha_rows.append((probs_metrics(mix, targets)["nll"], float(alpha)))
    alpha = min(alpha_rows)[1]
    mix = (1.0 - alpha) * base_probs + alpha * distribution
    metrics = probs_metrics(mix, targets)
    metrics.update({"alpha": alpha, "retrieval_top1_accuracy": float((distribution.argmax(-1) == targets).float().mean())})
    return metrics, retrieval_seconds, alpha


def calibrate_assoc_components(components: dict, mode: str, cfg: dict) -> tuple[float, dict]:
    apply = apply_global_components if mode == "global" else apply_local_components
    return choose_scale(lambda scale: apply(components, scale), cfg["memory_scale_grid"])


def generate_neural(backbone: RecurrentBaseline, prompt: bytes, cfg: dict, seed: int,
                    assoc: LearnedAssociativeByteLM | None = None, bank=None,
                    scale_multiplier: float = 0.0, ngram_index=None,
                    ngram_alpha: float = 0.0) -> str:
    history = list(prompt)
    generator = torch.Generator().manual_seed(seed + 800000)
    backbone.eval()
    if assoc is not None:
        assoc.eval()
    for _ in range(cfg["generation"]["new_bytes"]):
        ctx = cfg["context_length"]
        tokens = torch.tensor(history[-ctx:], dtype=torch.long)[None, :]
        with torch.no_grad():
            if assoc is None:
                hidden, _ = backbone.recurrent(backbone.embedding(tokens))
                base = backbone.output(hidden[:, -1]).softmax(-1)[0]
                probs = base
            elif bank is not None:
                hidden = assoc.hidden_states(tokens)[:, -1]
                base = backbone.output(hidden).softmax(-1)
                mem, gate, _, _nearest = retrieve_global(assoc, hidden, bank[0], bank[1], cfg["top_k"])
                effective = (scale_multiplier * gate).clamp(0.0, 1.0)
                probs = ((1.0 - effective) * base + effective * mem)[0]
            else:
                if tokens.shape[1] == 1:
                    observed = torch.zeros_like(tokens)
                else:
                    observed = torch.cat([tokens[:, 1:], torch.zeros_like(tokens[:, :1])], dim=1)
                base_seq, memory, gate, _ = assoc.forward_local(tokens, observed)
                effective = (scale_multiplier * gate[:, -1, :]).clamp(0.0, 1.0)
                probs = ((1.0 - effective) * base_seq[:, -1] + effective * memory[:, -1])[0]
            if ngram_index is not None:
                pos = len(history)
                ngram, _ = ngram_index.features([pos], history, exclude_current=False, backoff=True)
                ngram = ngram[0].float()
                probs = (1.0 - ngram_alpha) * probs + ngram_alpha * ngram
            adjusted = probs.clamp_min(1e-9).log() / cfg["generation"]["temperature"]
            next_byte = int(torch.multinomial(adjusted.softmax(-1), 1, generator=generator))
        history.append(next_byte)
    return bytes(history[len(prompt):]).decode("utf-8", errors="replace")


def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def text_diagnostics(text: str) -> dict[str, float]:
    """Descriptive byte-text diagnostics; these are not validated fluency metrics."""
    n = max(1, len(text))
    bigrams = [text[i:i + 2] for i in range(max(0, len(text) - 1))]
    fourgrams = [text[i:i + 4] for i in range(max(0, len(text) - 3))]
    return {
        "replacement_fraction": text.count("\ufffd") / n,
        "alphabetic_fraction": sum(ch.isalpha() for ch in text) / n,
        "whitespace_fraction": sum(ch.isspace() for ch in text) / n,
        "distinct_bigram_ratio": len(set(bigrams)) / max(1, len(bigrams)),
        "repeated_fourgram_fraction": 1.0 - len(set(fourgrams)) / max(1, len(fourgrams)),
    }


def run_seed(raw: bytes, cfg: dict, seed: int, ngram_index) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    n = len(raw)
    train_end = int(n * 0.8)
    calibration_end = int(n * 0.9)
    train = torch.tensor(np.frombuffer(raw[:train_end], dtype=np.uint8).copy().astype(np.int64), dtype=torch.long)
    batches = make_batches(train, cfg, seed)
    pretrain_batches = batches[:cfg["pretrain_steps"]]
    memory_batches = batches[cfg["pretrain_steps"]:cfg["pretrain_steps"] + cfg["memory_steps"]]

    base = RecurrentBaseline(256, cfg["base_hidden_size"], cell="gru")
    optimizer, pretrain_seconds, peak = train_lm(base, pretrain_batches, cfg)
    pretrained = copy.deepcopy(base)

    # Same-width 500-step control continues the common pretrained model and Adam state.
    _optimizer, extra_seconds, peak2 = train_lm(base, memory_batches, cfg, optimizer=optimizer)
    peak = max(peak, peak2)
    gru20_500 = base.eval()

    # Parameter-matched control uses nearly the same number of learned scalars as the memory model.
    torch.manual_seed(seed + 21000)
    gru21 = RecurrentBaseline(256, cfg["matched_gru_hidden_size"], cell="gru")
    _opt21, gru21_seconds, peak3 = train_lm(gru21, batches[:cfg["matched_gru_steps"]], cfg)
    peak = max(peak, peak3)

    memory_models = {}
    memory_times = {}
    for label, frozen in (("frozen", True), ("joint", False)):
        torch.manual_seed(seed + 51000)
        candidate = LearnedAssociativeByteLM(
            copy.deepcopy(pretrained), key_dim=cfg["key_dim"], top_k=cfg["top_k"],
            logit_scale=cfg["logit_scale"], gate_width=cfg["gate_width"]
        )
        elapsed, candidate_peak = train_associative(candidate, memory_batches, cfg, freeze_backbone=frozen)
        memory_models[label] = candidate.eval()
        memory_times[label] = elapsed
        peak = max(peak, candidate_peak)

    context = cfg["context_length"]
    eval_stride = cfg["evaluation_stride"]
    calibration_positions = np.arange(train_end + context, calibration_end, eval_stride, dtype=np.int64)
    test_positions = np.arange(calibration_end + context, n, eval_stride, dtype=np.int64)
    write_ends = np.arange(context - 1, train_end - 1, cfg["memory_write_stride"], dtype=np.int64)

    pretrain_label = f"gru20_{cfg['pretrain_steps']}"
    gru20_label = f"gru20_{cfg['matched_gru_steps']}"
    gru21_label = f"gru21_{cfg['matched_gru_steps']}"
    route_results = {}
    route_timing = {}
    for label, model in ((pretrain_label, pretrained), (gru20_label, gru20_500), (gru21_label, gru21)):
        # These scorers are the same at validation and test; only test is used for comparisons.
        cal_metric, _ = score_backbone(model, raw, calibration_positions, cfg)
        test_metric, seconds = score_backbone(model, raw, test_positions, cfg)
        route_results[label] = {"calibration": cal_metric, "test": test_metric,
                                "parameters": parameter_count(model), "train_seconds":
                                pretrain_seconds if label == pretrain_label else
                                pretrain_seconds + extra_seconds if label == gru20_label else gru21_seconds,
                                "mean_gate": 0.0, "memory_state_bytes": 0}
        route_timing[label] = seconds

    banks = {}
    for label, model in memory_models.items():
        bank_keys, bank_values, build_seconds, state_bytes = build_global_bank(model, raw, train_end, cfg)
        banks[label] = (bank_keys, bank_values)
        model.params = total_parameters(model)
        model.bank_build_seconds = build_seconds
        model.bank_state_bytes = state_bytes

        # Cache model predictions once; calibration never sees the final test block.
        global_cal_components, _ = collect_global_components(
            model, banks[label], raw, calibration_positions, cfg
        )
        global_scale, global_calibration = calibrate_assoc_components(global_cal_components, "global", cfg)
        global_test_components, global_seconds = collect_global_components(
            model, banks[label], raw, test_positions, cfg
        )
        global_test = apply_global_components(global_test_components, global_scale)
        global_gate_sd = float((global_scale * global_test_components["gate"]).clamp(0.0, 1.0).std())
        none_calibration, _ = score_backbone(model.backbone, raw, calibration_positions, cfg)
        none_test, none_seconds = score_backbone(model.backbone, raw, test_positions, cfg)
        route_results[f"{label}_none"] = {
            "calibration": none_calibration,
            "test": none_test,
            "parameters": model.params, "train_seconds": pretrain_seconds + memory_times[label],
            "mean_gate": 0.0, "memory_state_bytes": 0,
        }
        route_timing[f"{label}_none"] = none_seconds
        route_results[f"{label}_global"] = {
            "calibration": {"nll": min(x["nll"] for x in global_calibration["grid_nll"])},
            "test": global_test, "scale_multiplier": global_scale,
            "scale_grid": global_calibration["grid_nll"], "parameters": model.params,
            "train_seconds": pretrain_seconds + memory_times[label],
            "index_build_seconds": model.bank_build_seconds,
            "index_entries": int(bank_values.numel()), "memory_state_bytes": model.bank_state_bytes,
            "mean_gate": global_test["mean_gate"], "gate_sd": global_gate_sd,
        }
        route_timing[f"{label}_global"] = global_seconds

        local_cal_components, _ = collect_local_components(model, raw, calibration_positions, cfg)
        local_scale, local_calibration = calibrate_assoc_components(local_cal_components, "local", cfg)
        local_test_components, local_seconds = collect_local_components(model, raw, test_positions, cfg)
        local_test = apply_local_components(local_test_components, local_scale)
        route_results[f"{label}_local"] = {
            "calibration": {"nll": min(x["nll"] for x in local_calibration["grid_nll"])},
            "test": local_test, "scale_multiplier": local_scale,
            "scale_grid": local_calibration["grid_nll"], "parameters": model.params,
            "train_seconds": pretrain_seconds + memory_times[label],
            "memory_state_bytes": context * cfg["key_dim"] * 4 + context * 8,
            "mean_gate": local_test["mean_gate"],
        }
        route_timing[f"{label}_local"] = local_seconds

    # Strong non-neural memory reference on precisely the same train/calibration/test split.
    # Recover base probabilities for calibration and test, then fit the n-gram mixture on calibration.
    def base_probs(model, positions):
        parts = []
        with torch.no_grad():
            for x, _y, _target in eval_windows(raw, positions, context, cfg["inference_batch_size"]):
                hidden, _ = model.recurrent(model.embedding(x))
                parts.append(model.output(hidden[:, -1]).softmax(-1))
        return torch.cat(parts)
    cal_base_probs = base_probs(gru20_500, calibration_positions)
    test_base_probs = base_probs(gru20_500, test_positions)
    ngram_cal, ngram_cal_time, ngram_alpha = score_ngram(
        ngram_index, raw, calibration_positions, cal_base_probs, cfg["ngram_mix_grid"]
    )
    ngram_test, ngram_test_time, _ = score_ngram(
        ngram_index, raw, test_positions, test_base_probs, [ngram_alpha]
    )
    ngram_test["mean_gate"] = ngram_alpha
    route_results["ngram_backoff_mix"] = {
        "calibration": ngram_cal, "test": ngram_test, "alpha": ngram_alpha,
        "parameters": parameter_count(gru20_500), "train_seconds": pretrain_seconds + extra_seconds,
        "index_build_seconds": ngram_index.build_seconds,
        "index_entries": ngram_index.entries,
        "memory_state_bytes": ngram_index.estimated_payload_bytes,
    }
    route_timing["ngram_backoff_mix"] = route_timing[gru20_label] + ngram_test_time

    prompt = cfg["generation"]["prompt"].encode("utf-8")
    samples = {
        gru20_label: generate_neural(gru20_500, prompt, cfg, seed),
        "joint_local": generate_neural(memory_models["joint"].backbone, prompt, cfg, seed,
                                        assoc=memory_models["joint"], scale_multiplier=route_results["joint_local"]["scale_multiplier"]),
        "joint_global": generate_neural(memory_models["joint"].backbone, prompt, cfg, seed,
                                         assoc=memory_models["joint"], bank=banks["joint"],
                                         scale_multiplier=route_results["joint_global"]["scale_multiplier"]),
        "ngram_backoff_mix": generate_neural(gru20_500, prompt, cfg, seed, ngram_index=ngram_index,
                                               ngram_alpha=ngram_alpha),
    }
    sample_diagnostics = {name: text_diagnostics(text[:240]) for name, text in samples.items()}

    checkpoint_dir = ROOT / "checkpoints" / EXP / cfg["run_stamp"] / f"seed_{seed}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": gru20_500.state_dict(), "seed": seed}, checkpoint_dir / f"{gru20_label}.pt")
    torch.save({"model": gru21.state_dict(), "seed": seed}, checkpoint_dir / f"{gru21_label}.pt")
    for label, model in memory_models.items():
        torch.save({"model": model.state_dict(), "seed": seed, "config": cfg}, checkpoint_dir / f"{label}.pt")

    paired_differences = {}
    for candidate in ("joint_global", "joint_local", "frozen_global", "frozen_local", "ngram_backoff_mix"):
        paired_differences[candidate] = {}
        for baseline in (gru20_label, gru21_label):
            diffs = [route_results[candidate]["test"]["nll"] - route_results[baseline]["test"]["nll"]]
            paired_differences[candidate][f"minus_{baseline}_nll"] = {
                "mean": diffs[0], "sd": 0.0, "per_seed": diffs,
                "wins": int(diffs[0] < 0),
            }

    peak = max(peak, rss_bytes())
    return {
        "seed": seed,
        "train_bytes": train_end,
        "calibration_positions": len(calibration_positions),
        "test_positions": len(test_positions),
        "memory_write_entries": len(write_ends),
        "train_steps": {"pretrain": cfg["pretrain_steps"], "memory": cfg["memory_steps"],
                        "matched_gru": cfg["matched_gru_steps"]},
        "training_seconds": {"pretrain": pretrain_seconds, "gru20_extra": extra_seconds,
                              "gru21_total": gru21_seconds, "frozen_adapter": memory_times["frozen"],
                              "joint_memory": memory_times["joint"]},
        "routes": route_results,
        "inference_seconds": route_timing,
        "memory_banks": {name: {"entries": int(bank[1].numel()),
                                 "estimated_bytes": memory_models[name].bank_state_bytes,
                                 "build_seconds": memory_models[name].bank_build_seconds}
                         for name, bank in banks.items()},
        "ngram_index": {"entries": ngram_index.entries,
                        "estimated_bytes": ngram_index.estimated_payload_bytes,
                        "build_seconds": ngram_index.build_seconds},
        "paired_differences": paired_differences,
        "samples": samples,
        "generation_diagnostics_first_240_chars": sample_diagnostics,
        "peak_rss_bytes": peak,
        "parameters": {"gru20": parameter_count(pretrained), "gru21": parameter_count(gru21),
                       "frozen_memory_model": total_parameters(memory_models["frozen"]),
                       "joint_memory_model": total_parameters(memory_models["joint"])},
    }


def summarize(rows: list[dict], cfg: dict) -> dict:
    routes = list(rows[0]["routes"])
    summary = {}
    for route in routes:
        summary[route] = {}
        for metric in ("nll", "accuracy", "mean_gate", "retrieval_top1_accuracy"):
            values = [r["routes"][route]["test"].get(metric) for r in rows]
            values = [float(x) for x in values if x is not None]
            if values:
                mean, sd = mean_sd(values)
                summary[route][metric] = {"mean": mean, "sd": sd}
        summary[route]["parameters_mean"] = statistics.mean(r["routes"][route]["parameters"] for r in rows)
        summary[route]["memory_state_bytes_mean"] = statistics.mean(r["routes"][route].get("memory_state_bytes", 0) for r in rows)
        summary[route]["train_seconds_mean"] = statistics.mean(r["routes"][route]["train_seconds"] for r in rows)
        summary[route]["inference_seconds_mean"] = statistics.mean(r["inference_seconds"].get(route, 0.0) for r in rows)
        scales = [r["routes"][route].get("scale_multiplier", r["routes"][route].get("alpha")) for r in rows]
        scales = [float(x) for x in scales if x is not None]
        if scales:
            mean, sd = mean_sd(scales)
            summary[route]["calibrated_scale_mean"] = mean
            summary[route]["calibrated_scale_sd"] = sd

    paired = {}
    for candidate in ("joint_global", "joint_local", "frozen_global", "frozen_local", "ngram_backoff_mix"):
        paired[candidate] = {}
        for baseline in (f"gru20_{cfg['matched_gru_steps']}", f"gru21_{cfg['matched_gru_steps']}"):
            diffs = [r["routes"][candidate]["test"]["nll"] - r["routes"][baseline]["test"]["nll"] for r in rows]
            mean, sd = mean_sd(diffs)
            paired[candidate][f"minus_{baseline}_nll"] = {
                "mean": mean, "sd": sd, "per_seed": diffs, "wins": sum(x < 0 for x in diffs)
            }
    joint_memory_diffs = [r["routes"]["joint_global"]["test"]["nll"] -
                          r["routes"]["joint_none"]["test"]["nll"] for r in rows]
    joint_memory_mean, joint_memory_sd = mean_sd(joint_memory_diffs)
    paired["joint_global"]["minus_joint_none_nll"] = {
        "mean": joint_memory_mean, "sd": joint_memory_sd, "per_seed": joint_memory_diffs,
        "wins": sum(value < 0 for value in joint_memory_diffs)
    }
    primary = paired[cfg["primary_candidate"]]
    gate = True
    for baseline in (f"gru20_{cfg['matched_gru_steps']}", f"gru21_{cfg['matched_gru_steps']}"):
        diffs = primary[f"minus_{baseline}_nll"]["per_seed"]
        nll_margin = float(cfg.get("primary_nll_margin", 0.02))
        min_wins = int(cfg.get("primary_min_seed_wins", 4))
        gate = gate and sum(x <= -nll_margin for x in diffs) >= min_wins
    acc_diffs = [r["routes"][cfg["primary_candidate"]]["test"]["accuracy"] -
                 r["routes"][f"gru21_{cfg['matched_gru_steps']}"]["test"]["accuracy"] for r in rows]
    gate = gate and statistics.mean(acc_diffs) >= -float(cfg.get("primary_max_accuracy_loss", 0.01))
    diagnostic_routes = rows[0].get("generation_diagnostics_first_240_chars", {})
    generation_summary = {}
    for route in diagnostic_routes:
        generation_summary[route] = {}
        for metric in diagnostic_routes[route]:
            mean, sd = mean_sd([r["generation_diagnostics_first_240_chars"][route][metric] for r in rows])
            generation_summary[route][metric] = {"mean": mean, "sd": sd}
    return {"routes": summary, "paired": paired, "primary_gate_passed": bool(gate),
            "generation_diagnostics_first_240_chars": generation_summary,
            "joint_global_accuracy_difference_vs_gru21": {"mean": statistics.mean(acc_diffs),
                                                            "sd": statistics.stdev(acc_diffs),
                                                            "per_seed": acc_diffs}}


def render_svg(summary: dict, path: Path, cfg: dict) -> None:
    routes = [f"gru20_{cfg['pretrain_steps']}", f"gru20_{cfg['matched_gru_steps']}",
              f"gru21_{cfg['matched_gru_steps']}", "frozen_global", "joint_local", "joint_global", "ngram_backoff_mix"]
    width, height = 1050, 560
    left, top, plot_h = 90, 55, 380
    vals = [summary["routes"][r]["nll"]["mean"] for r in routes]
    sds = [summary["routes"][r]["nll"]["sd"] for r in routes]
    ymin, ymax = 1.0, 3.6
    y = lambda v: top + plot_h * (ymax - v) / (ymax - ymin)
    bar_w, gap = 74, 54
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           f'<text x="525" y="28" text-anchor="middle" font-family="Arial" font-size="19" font-weight="bold">{cfg.get("corpus_name", "Corpus")}: held-out byte NLL</text>']
    for tick in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        yy = y(tick)
        out.append(f'<line x1="{left}" y1="{yy:.1f}" x2="1010" y2="{yy:.1f}" stroke="#dddddd"/>')
        out.append(f'<text x="{left-12}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{tick:.1f}</text>')
    colors = {"joint_global": "#1f6f5c", "joint_local": "#4c9b82", "frozen_global": "#c38935", "ngram_backoff_mix": "#465b7d"}
    for i, route in enumerate(routes):
        xx = left + 24 + i * (bar_w + gap)
        mean, sd = vals[i], sds[i]
        yy = y(mean)
        out.append(f'<rect x="{xx}" y="{yy:.1f}" width="{bar_w}" height="{top+plot_h-yy:.1f}" fill="{colors.get(route, "#8b929b")}"/>')
        out.append(f'<line x1="{xx+bar_w/2}" y1="{y(mean+sd):.1f}" x2="{xx+bar_w/2}" y2="{y(mean-sd):.1f}" stroke="#222" stroke-width="2"/>')
        out.append(f'<text x="{xx+bar_w/2}" y="{yy-10:.1f}" text-anchor="middle" font-family="Arial" font-size="12">{mean:.3f} ± {sd:.3f}</text>')
        label = route.replace("_", " ")
        out.append(f'<text x="{xx+bar_w/2}" y="{top+plot_h+20}" text-anchor="middle" font-family="Arial" font-size="11">{label}</text>')
    out += ['<text x="550" y="530" text-anchor="middle" font-family="Arial" font-size="13">lower is better; error bars show across-seed SD</text>', '</svg>']
    path.write_text("\n".join(out), encoding="utf-8")


def write_report(out: dict, raw_path: Path, report_path: Path, plot_path: Path) -> None:
    cfg = out["config"]
    summary = out["summary"]
    ordered = [f"gru20_{cfg['pretrain_steps']}", f"gru20_{cfg['matched_gru_steps']}",
               f"gru21_{cfg['matched_gru_steps']}", "frozen_none", "frozen_local", "frozen_global",
               "joint_none", "joint_local", "joint_global", "ngram_backoff_mix"]
    lines = [
        f"# {EXP} — learned associative byte language model",
        "",
        f"{len(out['runs'])} paired seeds on {cfg.get('corpus_name', Path(cfg['dataset']).stem)} with a chronological 80/10/10 split; {summary['routes']['joint_global']['nll']['mean']:.5f} mean test NLL is shown for the primary candidate. The local training windows are causally masked. The persistent bank contains training-split associations only; scalar memory scale and n-gram mixture are selected on the middle 10%.",
        "",
        "## Preregistered question and decision rule",
        "",
        cfg["primary_hypothesis"],
        "",
        cfg["decision_rule"],
        "",
        "## Main measurements",
        "",
        "| Route | Test NLL (nats/byte) | Byte accuracy | Parameters | Train seconds/seed | Test inference seconds | Memory state bytes | Calibrated scale |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for route in ordered:
        z = summary["routes"][route]
        nll = z.get("nll", {"mean": float("nan"), "sd": float("nan")})
        acc = z.get("accuracy", {"mean": float("nan"), "sd": float("nan")})
        scale = z.get("calibrated_scale_mean")
        lines.append(f"| {route} | {nll['mean']:.5f} ± {nll['sd']:.5f} | {acc['mean']:.4f} ± {acc['sd']:.4f} | {z['parameters_mean']:.0f} | {z['train_seconds_mean']:.2f} | {z['inference_seconds_mean']:.2f} | {z['memory_state_bytes_mean']:.0f} | {scale if scale is not None else '—'} |")
    lines += ["", "![Held-out next-byte loss by route](../../results/plots/" + plot_path.name + ")", "",
              "## Paired test effects", ""]
    for candidate in ("joint_global", "joint_local", "frozen_global", "frozen_local", "ngram_backoff_mix"):
        baselines = [f"gru20_{cfg['matched_gru_steps']}", f"gru21_{cfg['matched_gru_steps']}"]
        if candidate == "joint_global":
            baselines.append("joint_none")
        for baseline in baselines:
            d = summary["paired"][candidate][f"minus_{baseline}_nll"]
            lines.append(f"- {candidate} minus {baseline}: {d['mean']:+.5f} ± {d['sd']:.5f} nats/byte; {d['wins']}/{len(d['per_seed'])} seeds lower NLL; paired values {[round(x, 5) for x in d['per_seed']]}.")
    lines += ["", f"**Primary gate: {'PASSED' if summary['primary_gate_passed'] else 'FAILED'}.**", "",
              "## What happened", "",
              f"The jointly trained global-memory route averaged {summary['routes']['joint_global']['nll']['mean']:.5f} nats/byte and selected a mean calibrated multiplier of {summary['routes']['joint_global'].get('calibrated_scale_mean', float('nan')):.3f}. The primary test is whether that route clears both matched GRUs on the untouched tail. The same jointly trained model without external retrieval is the key ablation; the frozen address path separates learning the retrieval projection from changing the recurrent representation. Local-window evaluation tests the causal memory used during training; global-memory evaluation tests persistent training-only associations.",
              f"Corrected global nearest-neighbor top-1 byte retrieval accuracy: joint {summary['routes']['joint_global'].get('retrieval_top1_accuracy', {}).get('mean', float('nan')):.3f} ± {summary['routes']['joint_global'].get('retrieval_top1_accuracy', {}).get('sd', float('nan')):.3f}; frozen {summary['routes']['frozen_global'].get('retrieval_top1_accuracy', {}).get('mean', float('nan')):.3f} ± {summary['routes']['frozen_global'].get('retrieval_top1_accuracy', {}).get('sd', float('nan')):.3f}.",
              "",
              "## Generation samples", ""]
    first = out["runs"][0]
    for route, sample in first["samples"].items():
        lines += [f"### {route}", "", "```text", sample, "```", ""]
    lines += ["## Generated-text diagnostics", "",
              "These simple character-level measures describe the first 240 generated characters; they are not validated measures of fluency or coherence.", "",
              "| Route | Replacement chars | Alphabetic chars | Whitespace | Distinct bigram ratio | Repeated 4-gram fraction |",
              "|---|---:|---:|---:|---:|---:|"]
    for route, metrics in summary.get("generation_diagnostics_first_240_chars", {}).items():
        lines.append(f"| {route} | {metrics['replacement_fraction']['mean']:.3f} ± {metrics['replacement_fraction']['sd']:.3f} | {metrics['alphabetic_fraction']['mean']:.3f} ± {metrics['alphabetic_fraction']['sd']:.3f} | {metrics['whitespace_fraction']['mean']:.3f} ± {metrics['whitespace_fraction']['sd']:.3f} | {metrics['distinct_bigram_ratio']['mean']:.3f} ± {metrics['distinct_bigram_ratio']['sd']:.3f} | {metrics['repeated_fourgram_fraction']['mean']:.3f} ± {metrics['repeated_fourgram_fraction']['sd']:.3f} |")
    if summary.get("paired_generation_diagnostics_vs_source"):
        lines += ["", "## Paired generation diagnostics vs the source training budget", "",
                  "Changes are new-budget minus the paired 500-update source sample on the first 240 decoded characters. These are descriptive signals only, not validated fluency metrics.", "",
                  "| Route | Metric | Mean change | SD |",
                  "|---|---|---:|---:|"]
        for route, metrics in summary["paired_generation_diagnostics_vs_source"].items():
            for metric, value in metrics.items():
                lines.append(f"| {route} | {metric} | {value['mean']:+.4f} | {value['sd']:.4f} |")
    lines += ["## Experimental limits", "",
              "- One small byte corpus and one chronological split; seeds vary model initialization and training windows, not the corpus.",
              "- Test positions are sampled every 16 bytes. The same positions are used for every route.",
              "- The memory stores next-byte labels under learned latent keys. It is not the symbolic BRN/EDRN parser path and does not test open-domain entity/relation discovery.",
              "- N-gram retrieval is an established strong control. Its bank-building and lookup costs differ from neural training and are reported separately.",
              "- A lower teacher-forced next-byte loss does not establish useful dialogue, broad language competence, continual-learning gains, or a novel architecture.",
              "",
              "## Environment and reproduction", "",
              f"Python {out['environment']['python']}; PyTorch {out['environment']['torch']}; NumPy {out['environment']['numpy']}; device CPU; {out['environment']['cpu_threads']} threads; {out['environment']['cpu']}.",
              "",
              f"Run `.venv\\Scripts\\python.exe scripts\\run_m09_learned_associative_byte_lm_v01.py --config {cfg.get('config_file', 'experiment_configs/m09_learned_associative_byte_lm_v01.json')}`. Exact configuration and raw per-seed records are linked below.",
              "",
              f"- Config: `{cfg.get('config_file', 'experiment_configs/m09_learned_associative_byte_lm_v01.json')}`",
              f"- Architecture: `architectures/experimental/learned_associative_byte_lm_v01.md`",
              f"- Runner: `scripts/run_m09_learned_associative_byte_lm_v01.py`",
              f"- Raw results: `{raw_path.relative_to(ROOT).as_posix()}`",
              f"- Plot: `{plot_path.relative_to(ROOT).as_posix()}`",
              ""]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="experiment_configs/m09_learned_associative_byte_lm_v01.json",
        help="Path to an experiment configuration relative to the lab root.",
    )
    args = parser.parse_args()
    cfg_path = (ROOT / args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["config_file"] = cfg_path.relative_to(ROOT).as_posix()
    global EXP
    EXP = cfg.get("experiment_id", EXP)
    torch.set_num_threads(cfg["cpu_threads"])
    torch.set_num_interop_threads(1)
    raw = (ROOT / cfg["dataset"]).read_bytes()
    n = len(raw)
    train_end = int(n * 0.8)
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    cfg["run_stamp"] = stamp

    process = psutil.Process()
    rss_before_index = process.memory_info().rss
    index = CompactOpenAddressByteNgramV01(cfg["ngram_order"], 1)
    index.build(raw[:train_end])
    ngram_index_delta = max(0, process.memory_info().rss - rss_before_index)

    start = time.perf_counter()
    runs = []
    for seed in cfg["seeds"]:
        row = run_seed(raw, cfg, seed, index)
        runs.append(row)
        print(json.dumps({"seed": seed, "routes": {k: v["test"] for k, v in row["routes"].items()}}, ensure_ascii=False), flush=True)
    summary = summarize(runs, cfg)
    if cfg.get("comparison_source_raw"):
        source_path = ROOT / cfg["comparison_source_raw"]
        source_data = json.loads(source_path.read_text(encoding="utf-8"))
        source_by_seed = {int(row["seed"]): row for row in source_data["runs"]}
        route_map = {
            f"gru20_{cfg['matched_gru_steps']}": "gru20_500",
            "joint_global": "joint_global",
            "ngram_backoff_mix": "ngram_backoff_mix",
        }
        paired_generation = {}
        for new_route, old_route in route_map.items():
            paired_generation[new_route] = {}
            for metric in ("replacement_fraction", "alphabetic_fraction", "whitespace_fraction",
                           "distinct_bigram_ratio", "repeated_fourgram_fraction"):
                deltas = []
                for row in runs:
                    seed = int(row["seed"])
                    new_value = row["generation_diagnostics_first_240_chars"][new_route][metric]
                    old_text = source_by_seed[seed]["samples"][old_route][:240]
                    old_value = text_diagnostics(old_text)[metric]
                    deltas.append(new_value - old_value)
                mean, sd = mean_sd(deltas)
                paired_generation[new_route][metric] = {"mean": mean, "sd": sd, "per_seed": deltas}
        summary["paired_generation_diagnostics_vs_source"] = paired_generation
    out = {
        "experiment_id": EXP,
        "timestamp": stamp,
        "config": cfg,
        "comparison_source_raw": cfg.get("comparison_source_raw"),
        "dataset": {"path": cfg["dataset"], "bytes": n, "train_bytes": train_end,
                    "calibration_bytes": int(n * 0.1), "test_bytes": n - int(n * 0.9),
                    "sha256": __import__("hashlib").sha256(raw).hexdigest()},
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__, "platform": platform.platform(),
                        "cpu": platform.processor(), "cpu_threads": torch.get_num_threads(),
                        "device": "CPU", "cuda_available": torch.cuda.is_available(),
                        "process_rss_bytes": process.memory_info().rss,
                        "peak_rss_observed_bytes": max(r["peak_rss_bytes"] for r in runs),
                        "elapsed_seconds": time.perf_counter() - start,
                        "ngram_index_rss_delta_bytes": ngram_index_delta},
        "runs": runs,
        "summary": summary,
        "limitations": [
            "Sampled held-out positions (stride 16), not every byte.",
            "Only one corpus and one chronological split.",
            "Learned latent byte associations are not symbolic BRN/EDRN and the retrieval primitive is related to established kNN-LM and memory-augmented LM work.",
            "Memory bank and model inference add latency and state beyond parameter counts.",
        ],
    }
    raw_dir = ROOT / "results/raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{EXP}_{stamp}.json"
    raw_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_dir = ROOT / "results/plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_path = plot_dir / f"{EXP}_{stamp}.svg"
    render_svg(summary, plot_path, cfg)
    report_dir = ROOT / "experiments/milestone_08"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{EXP}_{stamp}.md"
    write_report(out, raw_path, report_path, plot_path)

    board = ROOT / "results/leaderboard/learned_associative_byte_lm.csv"
    board.parent.mkdir(parents=True, exist_ok=True)
    import csv
    with board.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if board.stat().st_size == 0:
            writer.writerow(["experiment_id", "route", "seeds", "test_nll_mean", "test_nll_sd",
                             "byte_accuracy_mean", "parameters", "train_seconds_mean",
                             "inference_seconds_mean", "memory_state_bytes", "calibrated_scale_mean"])
        for route, metrics in summary["routes"].items():
            writer.writerow([EXP, route, len(runs), metrics.get("nll", {}).get("mean"),
                             metrics.get("nll", {}).get("sd"), metrics.get("accuracy", {}).get("mean"),
                             metrics["parameters_mean"], metrics["train_seconds_mean"],
                             metrics["inference_seconds_mean"], metrics["memory_state_bytes_mean"],
                             metrics.get("calibrated_scale_mean")])
    print(json.dumps({"raw": str(raw_path), "report": str(report_path), "plot": str(plot_path),
                      "leaderboard": str(board), "primary_gate_passed": summary["primary_gate_passed"],
                      "summary": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
