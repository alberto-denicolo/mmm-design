import os

from hypothesis import settings

# No per-example deadline: the first call of a test pays for imports and
# NumPy warm-up, which made timing-based failures flaky on shared CI runners.
settings.register_profile("default", deadline=None)
settings.register_profile("stress", deadline=None, max_examples=5000)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))
