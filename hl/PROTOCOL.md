# R101–R200 · v0.0.5

Start at frozen R096 from b572003. The common incremental placement index,
terminal witness, capture generator and static cache are semantics-preserving
speed work, excluded from the 100 experiments. Verify equality of fixed-node
traces against the old build. Always use the actual old executable for the
independent timed comparison.

Generate 4,096 fresh R096 self-play games after excluding all earlier opening
families. Cold-label phase samples at 48k nodes, swing and tension samples at
96k with two principal variations. Hold out indices divisible by eight, grouped
by game. Fit only on training rows. Use neither external labels nor sealed games.

The schedule in recipes.py interleaves 40 search interventions and 60 distinct
estimator/representation combinations. Skip duplicates, empty interventions
and candidates with identical move traces in all 64 parent pairs. Replace them
with the next unused intervention. Do not replace losses. Rejects count as
tested hypotheses. Each candidate starts from the last provisional parent.
Play 64 swapped pairs against it and 16 against unchanged R096, with disjoint
new families and 2,000 nodes per move. Retain at >=54.6875% and >=43.75%,
respectively. Replay the full search and adjudicate independently on host 2.

Freeze the last retained candidate. Use 64 smoke pairs and 256 selection pairs
at 10+0.1. Always report a separate 256-pair confirmation, even on failure.
Promote only if selection exceeds 50%, the one-sided 95% confirmation lower
bound exceeds 50%, and no infrastructure or rules errors occur. For a mixed
winner compare against the same search with all post-R096 fits removed. If
only one intervention class survives, compare that class to optimized R096.
Use another 256 pairs. Resample whole pairs within first-piece strata, 20,000
draws with seed 41903001. Each stage uses independent families. Compare both
versions against the same five reduced external engine settings as before,
on a new set of 64 families. This calibration does not enter selection.
