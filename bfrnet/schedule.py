def far_weight(epoch, total_epochs=400, base=0.5):
    """Paper schedule, zero-based epoch t and planned horizon T (not stop epoch)."""
    if total_epochs <= 200:
        raise ValueError("The paper schedule requires total_epochs > 200")
    if epoch < 0:
        raise ValueError("epoch must be nonnegative")
    if epoch < 20:
        return base * (0.1 + 0.9 * epoch / 20)
    if epoch < 200:
        return base
    progress = min((epoch - 200) / (total_epochs - 200), 1.0)
    return base * (1.0 - 0.8 * progress)
