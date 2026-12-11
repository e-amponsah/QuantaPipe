# Superseded run (diagnostic only - do not use in results)
Active space was selected with a fixed AVAS threshold, so it changed from CAS(9e,12o) to
13 orbitals between r = 1.70 and 1.80 A (visible as the jump in feh_correlation_breakdown.png),
and it lacked Fe 4p, which the core-valence diagnostics showed is needed (sigma 4s-4p).
Also no inner-wall points (< 1.35 A), so D0 was withheld by the DVR confinement guard.
Replaced by configs/feh_local.toml -> results/feh/feh_local_cas15 and configs/feh_production.toml.
Still valid: everything at r <= 1.70 A (consistent 12-orbital space), all CCSD runs converged.
