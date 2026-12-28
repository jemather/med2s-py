# Multi-mediator simulations (MM1–MM7): runner scripts

These are the scripts behind the simulations in the multi-mediator design note
(`/srv/med2s/notes/multimediator_design.md`, sections 9–20, outside this repo). They are
kept **exactly as they ran**, as the record of each run, so some hard-code the paths they
used then (`/srv/med2s/python/src`, `/srv/med2s/python-multimed/src`, or a bundle with
`src/` next to the script).

**Outputs are not in the repo.** They are data: per-panel CSVs and logs, about 54 MB. The
working copy is `/srv/med2s/sims/multimed/out_*`, and the archive copy is
`/archive/med2s/sims/multimed/`. The headline numbers are in the design note.

**Generator.** `tests/multi_dgp.py` in this repo, by revision: r1 for MM1; r2 (rho = 1) for
MM2 on; r3 (clustered) for MM4; r4 (M2-only problems) for MM5 and MM6; r5 (treatment-created
confounder) for MM7. Earlier settings reproduce exactly under later revisions; tests check
this.

| module | script | question | where it ran | code (branch multimed) |
|---|---|---|---|---|
| MM1 | mm1.py | baseline bias; joint vs one run per mediator vs unadjusted | valiant | prototype r1 |
| MM2 | mm2.py, mm2_summary.py | identification, the flags near singularity | valiant | prototype r1, multi_dgp r2 |
| MMcov | mm_cov.py | bootstrap coverage | superleggera (bundle) | prototype r2 (cluster bootstrap) |
| total check | mm_total.py | single-mediator med2s_ci total coverage at 25 and 50 units | superleggera (bundle) | rebased on main 1.1.2 |
| MM3 | mm3.py | one mediator causes the other | valiant | prototype r2 |
| MM4 | mm4.py | few clusters; the e-cig shape, K = 2 and 3 | superleggera (bundle) | multi_dgp r3 |
| MM5 | mm5.py | three mediators | valiant | multi_dgp r4 |
| MM6 | mm6.py | a problem in one mediator; diagnostics run per mediator | valiant | multi_dgp r4 |
| MM6b | mm6b.py | MM6's panels with med2s_multi_diag | superleggera (bundle) | med2s_multi_diag, sens |
| MM7 | mm7.py | validation of med2s_multi_sens | superleggera (bundle) | med2s_multi_sens, multi_dgp r5 |

The commit hashes recorded in the design note predate rebases of this branch onto main.
Each run's code is in the rebased commit with the same message.

**Running one again** from a checkout of this branch:
`PYTHONPATH=src:tests python3 sims/multimed/mm5.py --out /tmp/mm5 --procs 6`.
The scripts that look for a bundle (`mm_cov`, `mm_total`, `mm4`, `mm6b`, `mm7`) also find
`/srv/med2s/python-multimed`. Long runs belong on superleggera.
