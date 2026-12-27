*------------------------------------------------------------------------------
* stata_g1_reference.do  --  r1 (2026-12-27). Python/R test reference: one
* treated cluster. The example panel cut to state 1 (the only treated state
* kept) and the never-treated states 31-40: 660 rows, 11 clusters. This is
* what a bootstrap draw looks like when it picks one treated cluster.
* Stata 1.1.0 returns every point estimate, b_pl_se 0, sig_se missing.
* Run from python/tests/data with the Stata med2s repo on the ado-path:
*     cd tests/data
*     stata-mp -b do ../stata/stata_g1_reference.do
* Set global MED2S_STATA to the Stata repo (default ../../../med2s).
*------------------------------------------------------------------------------
clear all
set more off
if (`"$MED2S_STATA"' == "") global MED2S_STATA "../../../med2s"
adopath ++ `"$MED2S_STATA"'
local specs `""cluster(state)" "adjust(none) version(both) cluster(state)""'
tempname fh
file open `fh' using "stata_g1.csv", write replace
file write `fh' "spec,name,value" _n
import delimited using "med2s_example.csv", clear asdouble
keep if state == 1 | state >= 31
assert _N == 660
local s = 0
foreach sp of local specs {
  local ++s
  qui med2s, outcome(y) mediator(m) absorb(unit year) treatment(d) `sp'
  local sc : r(scalars)
  foreach k of local sc {
    file write `fh' "`s',`k'," %21.15e (r(`k')) _n
  }
}
file close `fh'
