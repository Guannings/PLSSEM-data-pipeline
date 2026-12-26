/*****************************************************************
 * descriptives_check.sas
 *
 * A second-tool look at the descriptive layer, using SAS native
 * procedures: group sizes, item means and SDs, Cronbach's alpha,
 * correlations between construct mean scores, t-tests and an EFA.
 *
 * What it can and cannot confirm:
 *   - Group sizes (STEP 3) should equal the urban_groups table from
 *     analysis/run_metro_grouping.R, and Cronbach's alpha (STEP 5, the
 *     line SAS labels "Standardized") the Cronbach_alpha column of the
 *     full-sample rows of the quality table from analysis/run_plssem.R.
 *   - The item descriptives, construct correlations, t-tests and EFA
 *     have no counterpart in the R or Python scripts. They are extra
 *     description, not a check of anything.
 *   - PLS-SEM itself is not estimated here. SAS has no native PLS-SEM
 *     procedure (PROC CALIS does covariance-based SEM, a different
 *     algorithm). The PLS estimates are checked against a second
 *     implementation in crosscheck/pls_numpy.py instead.
 *
 * This script is not run by the repository's tests: SAS is not
 * available on the test machine. The December 2026 edits were made
 * without running it: forward slashes; the sort before BY processing; no
 * group for a respondent whose city is missing, or who lives in the
 * secondary city with a missing district; and no apostrophes in the
 * one-line comments, which SAS does not allow there.
 *
 * Usage:
 *   1. Edit DATAPATH below.
 *   2. Submit the whole script in SAS 9.4 / SAS Studio / Enterprise Guide.
 *      The CSV files start with a UTF-8 byte-order mark, so use a UTF-8
 *      session.
 *   3. Compare the listing against the two tables named above.
 *****************************************************************/

* === CONFIGURATION (edit this path) =================================;
%let DATAPATH = /path/to/synthetic_data;

* === STEP 1: import the cleaned CSVs =================================;
proc import datafile="&DATAPATH/survey_a_clean.csv"
            out=survey_a_raw dbms=csv replace;
    getnames=yes; guessingrows=max;
run;
proc import datafile="&DATAPATH/survey_b_clean.csv"
            out=survey_b_raw dbms=csv replace;
    getnames=yes; guessingrows=max;
run;

* === STEP 2: build the urban-stratification grouping ================;
* High-urbanization group = City=1, or City=2 with District in the
* selected high-urbanization district codes. A respondent whose city is
* missing, or who is in City=2 with a missing district, gets no group,
* as in analysis/plssem_functions.R.;
%macro add_group(in=, out=);
    data &out;
        set &in;
        if City = 1 then group = 1;
        else if City = 2 and (District in (1, 2, 3, 4, 5, 6, 7, 8)) then group = 1;
        else if City = 2 and not missing(District) then group = 2;
        AT_score  = mean(of AT1-AT12);
        SN_score  = mean(of SN1-SN12);
        PBC_score = mean(of PBC1-PBC12);
        BI_score  = mean(of BI1-BI12);
        E_score   = mean(of E1-E13);
    run;
    proc sort data=&out; by group; run;   /* STEP 6 uses BY group */
%mend;
%add_group(in=survey_a_raw, out=survey_a);
%add_group(in=survey_b_raw, out=survey_b);

* === STEP 3: sample sizes per group =================================;
title "Sample size per urban-stratification group";
proc freq data=survey_a; tables group / nocum nopercent; title2 "SURVEY A"; run;
proc freq data=survey_b; tables group / nocum nopercent; title2 "SURVEY B"; run;
title;

* === STEP 4: per-item descriptives by group ========================;
%macro item_descriptives(ds=, label=);
    title "Per-item Mean + SD by group - &label";
    proc means data=&ds n mean std maxdec=4;
        class group;
        var AT1-AT12 SN1-SN12 PBC1-PBC12 BI1-BI12 E1-E13;
    run;
    title;
%mend;
%item_descriptives(ds=survey_a, label=SURVEY A);
%item_descriptives(ds=survey_b, label=SURVEY B);

* === STEP 5: Cronbach alpha per construct ===========================;
%macro reliability(ds=, label=);
    title "Cronbach's alpha - &label";
    proc corr data=&ds alpha nomiss; var AT1-AT12;   title2 "&label - AT";  run;
    proc corr data=&ds alpha nomiss; var SN1-SN12;   title2 "&label - SN";  run;
    proc corr data=&ds alpha nomiss; var PBC1-PBC12; title2 "&label - PBC"; run;
    proc corr data=&ds alpha nomiss; var BI1-BI12;   title2 "&label - BI";  run;
    proc corr data=&ds alpha nomiss; var E1-E13;     title2 "&label - E";   run;
    title;
%mend;
%reliability(ds=survey_a, label=SURVEY A);
%reliability(ds=survey_b, label=SURVEY B);

* === STEP 6: correlations between construct scores by group =========;
%macro corrmat(ds=, label=);
    title "Pearson correlations of construct scores by group - &label";
    proc corr data=&ds nosimple noprob;
        where not missing(group);
        by group;
        var AT_score SN_score PBC_score BI_score E_score;
    run;
    title;
%mend;
%corrmat(ds=survey_a, label=SURVEY A);
%corrmat(ds=survey_b, label=SURVEY B);

* === STEP 7: independent-samples t-tests ============================;
%macro ttests(ds=, label=);
    title "Independent-samples t-tests (group 1 vs 2) - &label";
    proc ttest data=&ds;
        class group;
        var AT_score SN_score PBC_score BI_score E_score;
    run;
    title;
%mend;
%ttests(ds=survey_a, label=SURVEY A);
%ttests(ds=survey_b, label=SURVEY B);

* === STEP 8: exploratory factor analysis on E1-E13 ==================;
%macro efa_on_e(ds=, label=);
    title "EFA on E1-E13 - &label";
    proc factor data=&ds method=principal mineigen=1 scree
                msa                /* Kaiser-Meyer-Olkin */
                rotate=varimax;
        var E1-E13;
    run;
    title;
%mend;
%efa_on_e(ds=survey_a, label=SURVEY A);
%efa_on_e(ds=survey_b, label=SURVEY B);

/*****************************************************************
 * NOTE
 * PLS-SEM is not estimated here. SAS PROC CALIS performs covariance-based
 * SEM, which uses a different estimation algorithm and would not produce
 * comparable numbers. This script describes the data only: sample sizes,
 * item descriptives, Cronbach's alpha, inter-construct correlations,
 * t-tests, and the EFA. The PLS estimates are checked against a second
 * implementation in crosscheck/pls_numpy.py.
 *****************************************************************/
