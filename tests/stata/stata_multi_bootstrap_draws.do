*------------------------------------------------------------------------------
* stata_multi_bootstrap_draws.do  --  r2 2026-12-28 (branch multimed). Stata's
* med2s_ci with three mediators on mm3.csv, and the bsample draws it used, for
* tests/test_multi.py (Python replays the draws; the values must match).
* r2: also mm2.csv weighted ([pw=wt], 40 reps, seed 99; files mm2w_stata_bs_*),
* used with mm3's for the med2s_sens / med2s_report fixtures.
* Run from python-multimed/tests/data with the Stata multimed checkout on the
* ado-path (global MED2S_STATA, default ../../../stata-multimed):
*     stata-mp -b do ../stata/stata_multi_bootstrap_draws.do
* Writes, for each run (prefix mm and mm2w): <prefix>_stata_bs_draws.csv (rep,
* k, state: the original state of the k-th drawn cluster),
* <prefix>_stata_bs_stats.csv (rep, name, value: med2s_ci's saved draws) and
* <prefix>_stata_bs_ci.csv (name, lo, hi, bse, nv).
*------------------------------------------------------------------------------
clear all
set more off
if (`"$MED2S_STATA"' == "") global MED2S_STATA "../../../stata-multimed"
adopath ++ `"$MED2S_STATA"'
capture program drop _mmrun
program define _mmrun
    args panel pfx meds wt reps seed
    import delimited using "`panel'.csv", clear asdouble case(preserve)
    local K : word count `meds'
    tempfile saved
    local wpass ""
    if ("`wt'" != "") local wpass "[pw=`wt']"
    med2s_ci `wpass', outcome(Y) mediator(`meds') absorb(unit time) treatment(D) cluster(state) ///
        reps(`reps') seed(`seed') dots(0) saving(`saved')
    tempname fc
    file open `fc' using "`pfx'_stata_bs_ci.csv", write replace
    file write `fc' "name,lo,hi,bse,nv" _n
    local stats total dev_nie dev_nde
    forvalues k = 1/`K' {
        local stats `stats' a_`k' b_dev_`k' dev_nie_`k'
    }
    foreach s of local stats {
        file write `fc' "`s'," %21.15e (r(`s'_lo)) "," %21.15e (r(`s'_hi)) "," %21.15e (r(`s'_bse)) "," (r(`s'_nv)) _n
    }
    file close `fc'
    * the draws: same seed and data order as med2s_ci, one bsample per rep
    tempname fd
    file open `fd' using "`pfx'_stata_bs_draws.csv", write replace
    file write `fd' "rep,k,state" _n
    set seed `seed'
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
    file open `fs' using "`pfx'_stata_bs_stats.csv", write replace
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
end
_mmrun mm3 mm "M1 M2 M3" "" 25 731
_mmrun mm2 mm2w "M1 M2" wt 40 99
