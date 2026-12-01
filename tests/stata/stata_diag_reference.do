*------------------------------------------------------------------------------
* stata_diag_reference.do  --  regenerates Python test reference data from the Stata package.
* Run from python/tests/data:   stata-mp -b do ../stata/stata_diag_reference.do
* Set global MED2S_STATA to the Stata repo (default ../../../med2s).
*------------------------------------------------------------------------------
clear all
set more off
if (`"$MED2S_STATA"' == "") global MED2S_STATA "../../../med2s"
adopath ++ `"$MED2S_STATA"'
local specs `""cluster(state)" "cluster(unit)" "cluster(state) anticipation(1)" "cluster(state) covars(xc)" "cluster(state) x(xc)" "cluster(state) keepsingletons" "cluster(cl_str) antk(3) gap(0 2) k(2 3)""'
tempname fh fp
file open `fh' using "stata_diag.csv", write replace
file write `fh' "panel,spec,name,value" _n
file open `fp' using "stata_diag_placebo.csv", write replace
file write `fp' "panel,spec,row,col,value" _n
forvalues p = 1/5 {
  import delimited using "p`p'.csv", clear asdouble
  local s = 0
  foreach sp of local specs {
    local ++s
    capture noisily med2s_diag, outcome(y) mediator(m) absorb(unit time) treatment(d) `sp'
    if (_rc) {
      file write `fh' "`p',`s',_rc,`=_rc'" _n
      continue
    }
    local sc : r(scalars)
    foreach k of local sc {
      file write `fh' "`p',`s',`k'," %21.15e (r(`k')) _n
    }
    capture confirm matrix r(placebo)
    if (!_rc) {
      matrix P = r(placebo)
      forvalues i = 1/`=rowsof(P)' {
        forvalues j = 1/`=colsof(P)' {
          file write `fp' "`p',`s',`i',`j'," %21.15e (P[`i',`j']) _n
        }
      }
    }
  }
}
file close `fh'
file close `fp'
