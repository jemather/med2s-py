*------------------------------------------------------------------------------
* stata_sens_reference.do  --  regenerates Python test reference data from the Stata package.
* Writes draws_*.csv (the shared draws layout) and stata_sens.csv.
* Run from python/tests/data:   stata-mp -b do ../stata/stata_sens_reference.do
* Set global MED2S_STATA to the Stata repo (default ../../../med2s).
*------------------------------------------------------------------------------
clear all
set more off
if (`"$MED2S_STATA"' == "") global MED2S_STATA "../../../med2s"
adopath ++ `"$MED2S_STATA"'
foreach p in 1 2 4 {
  import delimited using "p`p'.csv", clear asdouble
  qui med2s_ci, outcome(y) mediator(m) absorb(unit time) treatment(d) cluster(state) reps(100) seed(`p'01) dots(0) saving(draws_p`p', replace)
}
import delimited using "med2s_example.csv", clear asdouble
qui med2s_ci, outcome(y) mediator(m) absorb(unit year) treatment(d) cluster(state) reps(100) seed(7) dots(0) saving(draws_ex, replace) level(90)
* the draws, as CSV in the shared layout (the test suites read these)
foreach f in draws_p1 draws_p2 draws_p4 draws_ex {
  preserve
  qui use `f', clear
  local lev : char _dta[med2s_level]
  local med : char _dta[med2s_mediator]
  local adj : char _dta[med2s_adjust]
  qui gen double meta_level = `lev'
  qui gen str20 meta_mediator = "`med'"
  qui gen str20 meta_adjust = "`adj'"
  qui export delimited using `f'.csv, replace
  restore
}
tempname fh
file open `fh' using "stata_sens.csv", write replace
file write `fh' "file,spec,mat,row,col,value" _n
local fs draws_p1 draws_p2 draws_p4 draws_ex
local opts `""" "pi(0 0.3)" "share(0 0.25 0.5 1) level(80)" "force""'
foreach f of local fs {
  local s = 0
  foreach o of local opts {
    local ++s
    capture qui med2s_sens using `f', `o'
    if (_rc) {
      file write `fh' "`f',`s',rc,0,0,`=_rc'" _n
      continue
    }
    foreach m in sens breakdown {
      capture confirm matrix r(`m')
      if (!_rc) {
        matrix M = r(`m')
        forvalues i = 1/`=rowsof(M)' {
          forvalues j = 1/`=colsof(M)' {
            file write `fh' "`f',`s',`m',`i',`j'," %21.15e (M[`i',`j']) _n
          }
        }
      }
    }
    foreach k in b_pe a_pe nie_pe total_pe dc_pe dv_pe sshare_pe level lowsignal breakdown_share {
      file write `fh' "`f',`s',`k',0,0," %21.15e (r(`k')) _n
    }
  }
}
qui med2s_report draws_p1 draws_p2 draws_p4 draws_ex, labels("p1" "p2" "p4" "ex") level(90)
matrix T = r(table)
forvalues i = 1/`=rowsof(T)' {
  forvalues j = 1/`=colsof(T)' {
    file write `fh' "report,1,table,`i',`j'," %21.15e (T[`i',`j']) _n
  }
}
* force on draws whose b is undefined must fail (r(459)): record the code
capture qui med2s_report draws_p1 draws_p4, labels("p1" "p4") pi(0.3) force
file write `fh' "report,2,rc,0,0,`=_rc'" _n
file close `fh'
