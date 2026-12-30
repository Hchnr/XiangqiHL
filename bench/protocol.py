"""Versioned pilot policy, applied before looking at play."""
# First chronological opportunity per family per theme. One sampled negative per phase.
# Look at all captures with geometric recapture, distinguish legal from illusory.
# Cannon: legal moved-cannon check with a geometric rook block >=3 squares,
# or the preceding defender choice that can prepare one.
# Rate: family qualifies if two stable tiers, separated by >25 cp (pawn=100).
# Candidate union: MultiPV3 at 2k,32k + witness + one random extra, 1/10 full.
# Force cold 64k,128k; require best on both within 25, worse on both outside 25.
# Count recoverable errors only when quick decision is stably outside, and the
# witness participates in the acceptable set or is the losing decision itself.
# Supply Wilson 95% vs 2%, then errors per 1000 and CPU cost. Equal errors: cheaper.
SEED=2026123003
