"""Online hard negative mining (HNM) resampling module."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .dataloader import seed_worker, subset_labels
from .utils import setup_logger

logger = setup_logger('hnm')


def perform_hnm(model, full_dataset, current_train_subset, batch_size, num_workers, device,
                threshold=0.1, keep_easy_ratio=0.1, balanced=False, seed=42):
    """Resample the training subset via online hard negative mining.

    Args:
        threshold: Probability cutoff above which negative samples are flagged as hard negatives.
        keep_easy_ratio: Fraction of easy negatives retained to prevent catastrophic forgetting.

    Returns:
        Tuple of (new_train_loader, new_train_subset).
    """
    logger.info(f"Starting Hard Negative Mining evaluation on {len(current_train_subset)} samples...")
    model.eval()

    # Enforce shuffle=False to preserve 1-to-1 alignment with subset indices
    eval_loader = DataLoader(current_train_subset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers)

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in eval_loader:
            inputs = inputs.to(device, non_blocking=True)
            outputs = model(inputs)
            # Positive class (eccDNA = 1) probability
            probs = torch.softmax(outputs, dim=1)[:, 1]
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    original_indices = np.array(current_train_subset.indices)

    pos_mask = (all_labels == 1)
    neg_mask = (all_labels == 0)

    hard_neg_mask = neg_mask & (all_probs >= threshold)
    easy_neg_mask = neg_mask & (all_probs < threshold)

    pos_indices = original_indices[pos_mask]
    hard_neg_indices = original_indices[hard_neg_mask]
    easy_neg_indices = original_indices[easy_neg_mask]

    logger.info("=== HNM Statistics before resampling ===")
    logger.info(f"  Positives (eccDNA):      {len(pos_indices)}")
    logger.info(f"  Hard Negatives (Prob >= {threshold}): {len(hard_neg_indices)}")
    logger.info(f"  Easy Negatives (Prob <  {threshold}): {len(easy_neg_indices)}")

    # Retain all positives, all hard negatives, and a representative subset of easy negatives
    rng = np.random.default_rng(seed)

    # Match easy negative count to at least the hard negative count to maintain background coverage
    target_easy_count = int(len(easy_neg_indices) * keep_easy_ratio)
    target_easy_count = max(target_easy_count, len(hard_neg_indices))
    target_easy_count = min(target_easy_count, len(easy_neg_indices))

    sampled_easy_neg_indices = rng.choice(easy_neg_indices, size=target_easy_count, replace=False)

    new_indices = np.concatenate([pos_indices, hard_neg_indices, sampled_easy_neg_indices])
    rng.shuffle(new_indices)
    new_train_subset = Subset(full_dataset, new_indices.tolist())

    # Rebuild DataLoader and recompute class-balancing weights when enabled
    sampler = None
    if balanced:
        labels = subset_labels(full_dataset, new_train_subset)
        counts = np.bincount(labels, minlength=2).astype(np.float64)
        weight_per_class = 1.0 / np.maximum(counts, 1)
        weights = weight_per_class[labels]
        sampler = torch.utils.data.WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(weights), replacement=True
        )

    g = torch.Generator().manual_seed(seed)
    new_loader = DataLoader(new_train_subset, batch_size=batch_size, shuffle=(sampler is None),
                            sampler=sampler, num_workers=num_workers,
                            worker_init_fn=seed_worker, generator=g, drop_last=False)

    logger.info("=== HNM Dataset Rebuilt ===")
    logger.info(f"  Total samples now: {len(new_train_subset)}")
    if balanced:
        logger.info(f"  Balanced weights updated for new class counts: {counts.tolist()}")

    return new_loader, new_train_subset