*------------------------------------------------------------------------------
* stata_weights_reference.do  --  REVISION r2 (2026-12-14), Stata med2s 1.1.0
*   r2  adds med2s_diag (stata_w_diag.csv, stata_w_diag_placebo.csv)
* Regenerates the weighted Python test reference data from the Stata package:
*   stata_w.csv          every r() scalar of med2s [pw=wt] on p1-p5 x 12 specs
*   bs_w_draws.csv       25 bsample draws on p4 (cluster state)
*   bs_w_stats.csv       Stata's lean weighted med2s on each of those draws
* The weight is wt = 1 + 0.75 * mod(unit, 4), constant within unit.
* Run from python/tests/data with the Stata med2s repo on the ado-path:
*     cd tests/data
*     stata-mp -b do ../stata/stata_weights_reference.do
* Set global MED2S_STATA to the Stata repo (default ../../../med2s).
*------------------------------------------------------------------------------
clear all
set more off
if (`"$MED2S_STATA"' == "") global MED2S_STATA "../../../med2s"
adopath ++ `"$MED2S_STATA"'
local specs `""cluster(unit)" "cluster(state)" "adjust(none) version(both) cluster(state)" "anticipation(1) adjk(2) cluster(state)" "x(xc) cluster(state)" "covars(xc) cluster(state)" "" "sigcrit(off) minsignal(0.3) cluster(state)" "lean cluster(state)" "cluster(cl_str)" "x(xc) adjust(none) version(both) cluster(state)" "x(xc)""'
tempname fh
file open `fh' using "stata_w.csv", write replace
file write `fh' "panel,spec,name,value" _n
forvalues p = 1/5 {
  import delimited using "p`p'.csv", clear asdouble
  gen double wt = 1 + 0.75 * mod(unit, 4)
  local s = 0
  foreach sp of local specs {
    local ++s
    qui med2s [pw=wt], outcome(y) mediator(m) absorb(unit time) treatment(d) `sp'
    local sc : r(scalars)
    foreach k of local sc {
      file write `fh' "`p',`s',`k'," %21.15e (r(`k')) _n
    }
  }
}
file close `fh'

set seed 4343
tempname fd fs
file open `fd' using "bs_w_draws.csv", write replace
file write `fd' "rep,k,state" _n
file open `fs' using "bs_w_stats.csv", write replace
file write `fs' "rep,name,value" _n
import delimited using "p4.csv", clear asdouble
gen double wt = 1 + 0.75 * mod(unit, 4)
forvalues r = 1/25 {
  preserve
    tempvar bsid
    bsample, cluster(state) idcluster(`bsid')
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
    qui med2s [pw=wt], outcome(y) mediator(m) absorb(unit time) treatment(d) cluster(state) lean quietly
    foreach s in total a b_dev dev_nie dev_nde b_dev_unadj sshare lowsignal mom_v1 mom_v0 {
      file write `fs' "`r',`s'," %21.15e (r(`s')) _n
    }
  restore
}
file close `fd'
file close `fs'

*------------------------------------------------------------------------------
* r2 (2026-12-14): med2s_diag [pw=wt] on p1-p5 x the 7 diag specs of
* stata_diag_reference.do -> stata_w_diag.csv, stata_w_diag_placebo.csv
*------------------------------------------------------------------------------
local dspecs `""cluster(state)" "cluster(unit)" "cluster(state) anticipation(1)" "cluster(state) covars(xc)" "cluster(state) x(xc)" "cluster(state) keepsingletons" "cluster(cl_str) antk(3) gap(0 2) k(2 3)""'
tempname gh gp
file open `gh' using "stata_w_diag.csv", write replace
file write `gh' "panel,spec,name,value" _n
file open `gp' using "stata_w_diag_placebo.csv", write replace
file write `gp' "panel,spec,row,col,value" _n
forvalues p = 1/5 {
  import delimited using "p`p'.csv", clear asdouble
  gen double wt = 1 + 0.75 * mod(unit, 4)
  local s = 0
  foreach sp of local dspecs {
    local ++s
    capture noisily med2s_diag [pw=wt], outcome(y) mediator(m) absorb(unit time) treatment(d) `sp'
    if (_rc) {
      file write `gh' "`p',`s',_rc,`=_rc'" _n
      continue
    }
    local sc : r(scalars)
    foreach k of local sc {
      file write `gh' "`p',`s',`k'," %21.15e (r(`k')) _n
    }
    capture confirm matrix r(placebo)
    if (!_rc) {
      matrix P = r(placebo)
      forvalues i = 1/`=rowsof(P)' {
        forvalues j = 1/`=colsof(P)' {
          file write `gp' "`p',`s',`i',`j'," %21.15e (P[`i',`j']) _n
        }
      }
    }
  }
}
file close `gh'
file close `gp'
