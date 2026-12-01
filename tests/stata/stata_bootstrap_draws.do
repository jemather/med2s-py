*------------------------------------------------------------------------------
* stata_bootstrap_draws.do  --  regenerates Python test reference data from the Stata package.
* Run from python/tests/data with the Stata med2s repo on the ado-path:
*     cd tests/data
*     stata-mp -b do ../stata/stata_bootstrap_draws.do
* Set global MED2S_STATA to the Stata repo (default ../../../med2s).
*------------------------------------------------------------------------------
clear all
set more off
if (`"$MED2S_STATA"' == "") global MED2S_STATA "../../../med2s"
adopath ++ `"$MED2S_STATA"'
set seed 4242
tempname fd fs
file open `fd' using "bs_draws.csv", write replace
file write `fd' "rep,k,state" _n
file open `fs' using "bs_stats.csv", write replace
file write `fs' "rep,name,value" _n
import delimited using "p4.csv", clear asdouble
forvalues r = 1/25 {
  preserve
    tempvar bsid
    bsample, cluster(state) idcluster(`bsid')
    * record the draw: original state for each resampled copy k
    qui levelsof `bsid', local(ks)
    foreach k of local ks {
      qui su state if `bsid'==`k', meanonly
      file write `fd' "`r',`k'," (r(min)) _n
    }
    tempvar newu
    qui egen long `newu' = group(`bsid' unit)
    qui drop unit
    qui rename `newu' unit
    qui drop state
    qui gen long state = `bsid'
    qui med2s, outcome(y) mediator(m) absorb(unit time) treatment(d) cluster(state) lean quietly
    foreach s in total a b_dev dev_nie dev_nde b_dev_unadj sshare lowsignal mom_v1 mom_v0 {
      file write `fs' "`r',`s'," %21.15e (r(`s')) _n
    }
  restore
}
file close `fd'
file close `fs'
