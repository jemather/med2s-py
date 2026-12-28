*------------------------------------------------------------------------------
* stata_multi_bootstrap_draws.do  --  r1 2026-12-28 (branch multimed). Stata's
* med2s_ci with three mediators on mm3.csv, and the bsample draws it used, for
* tests/test_multi.py (Python replays the draws; the values must match).
* Run from python-multimed/tests/data with the Stata multimed checkout on the
* ado-path (global MED2S_STATA, default ../../../stata-multimed):
*     stata-mp -b do ../stata/stata_multi_bootstrap_draws.do
* Writes mm_stata_bs_draws.csv (rep, k, state: the original state of the k-th
* drawn cluster), mm_stata_bs_stats.csv (rep, name, value: med2s_ci's saved
* draws) and mm_stata_bs_ci.csv (name, lo, hi, bse, nv).
*------------------------------------------------------------------------------
clear all
set more off
if (`"$MED2S_STATA"' == "") global MED2S_STATA "../../../stata-multimed"
adopath ++ `"$MED2S_STATA"'
local reps 25
import delimited using "mm3.csv", clear asdouble case(preserve)
tempfile saved
med2s_ci, outcome(Y) mediator(M1 M2 M3) absorb(unit time) treatment(D) cluster(state) ///
    reps(`reps') seed(731) dots(0) saving(`saved')
tempname fc
file open `fc' using "mm_stata_bs_ci.csv", write replace
file write `fc' "name,lo,hi,bse,nv" _n
local stats total dev_nie dev_nde
forvalues k = 1/3 {
    local stats `stats' a_`k' b_dev_`k' dev_nie_`k'
}
foreach s of local stats {
    file write `fc' "`s'," %21.15e (r(`s'_lo)) "," %21.15e (r(`s'_hi)) "," %21.15e (r(`s'_bse)) "," (r(`s'_nv)) _n
}
file close `fc'

* the draws: same seed and data order as med2s_ci, one bsample per rep
tempname fd
file open `fd' using "mm_stata_bs_draws.csv", write replace
file write `fd' "rep,k,state" _n
set seed 731
forvalues r = 1/`reps' {
    preserve
        tempvar bsid
        bsample, cluster(state) idcluster(`bsid')
        qui levelsof `bsid', local(ks)
        foreach k of local ks {
            qui su state if `bsid' == `k', meanonly
            file write `fd' "`r',`k'," (r(min)) _n
        }
    restore
}
file close `fd'

use `saved', clear
keep rep rc total dev_nie dev_nde lowsignal pd a_* b_dev_* dev_nie_* lowsignal_* c1_* c0_* S1_* S0_*
tempname fs
file open `fs' using "mm_stata_bs_stats.csv", write replace
file write `fs' "rep,name,value" _n
qui ds rep, not
local vars `r(varlist)'
forvalues i = 1/`=_N' {
    foreach v of local vars {
        local x = `v'[`i']
        if (missing(`x')) file write `fs' "`i',`v'," _n
        else file write `fs' "`i',`v'," %21.15e (`x') _n
    }
}
file close `fs'
