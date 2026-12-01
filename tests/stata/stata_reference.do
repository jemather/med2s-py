*------------------------------------------------------------------------------
* stata_reference.do  --  regenerates Python test reference data from the Stata package.
* Run from python/tests/data with the Stata med2s repo on the ado-path:
*     cd tests/data
*     stata-mp -b do ../stata/stata_reference.do
* Set global MED2S_STATA to the Stata repo (default ../../../med2s).
*------------------------------------------------------------------------------
clear all
set more off
if (`"$MED2S_STATA"' == "") global MED2S_STATA "../../../med2s"
adopath ++ `"$MED2S_STATA"'
local specs `""cluster(unit)" "cluster(state)" "adjust(none) version(both) cluster(state)" "anticipation(1) adjk(2) cluster(state)" "x(xc) cluster(state)" "covars(xc) cluster(state)" "" "sigcrit(off) minsignal(0.3) cluster(state)" "lean cluster(state)" "cluster(cl_str)" "x(xc) adjust(none) version(both) cluster(state)" "x(xc)""'
tempname fh
file open `fh' using "stata_r.csv", write replace
file write `fh' "panel,spec,name,value" _n
forvalues p = 1/5 {
  import delimited using "p`p'.csv", clear asdouble
  local s = 0
  foreach sp of local specs {
    local ++s
    qui med2s, outcome(y) mediator(m) absorb(unit time) treatment(d) `sp'
    local sc : r(scalars)
    foreach k of local sc {
      file write `fh' "`p',`s',`k'," %21.15e (r(`k')) _n
    }
  }
}
file close `fh'
