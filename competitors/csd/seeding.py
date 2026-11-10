def seed_everything(seed, tag=""):
    """Seed Python and NumPy from --seed and a tag that tells runs apart."""
    import hashlib, random
    import numpy as np
    s = int(hashlib.sha256(f"{seed}:{tag}".encode()).hexdigest()[:8], 16)
    random.seed(s)
    np.random.seed(s)
    return s
