# Milestone 0 — Data Quality & Coverage Audit Report

## 1. Panel Summary
- **Date Range**: `2020-01-01` to `2026-10-13` (1,679 trading days)
- **Total `(date, entity_id)` Rows**: 3,856,800
- **Unique Persistent Entities (`entity_id` / ISIN)**: 4,146
- **NIFTY 500 Unique Members**: 773
- **NIFTY 100 Unique Members**: 161

## 2. Daily Constituent Count & Coverage Audit
- **NIFTY 500 Daily Count Range**: 494–501 (median 499, >5% deviation days: 0)
- **NIFTY 500 Mean OHLCV Coverage**: 100.00% (min 100.00%)
- **NIFTY 100 Daily Count Range**: 97–100 (median 99, >5% deviation days: 0)
- **NIFTY 100 Mean OHLCV Coverage**: 100.00% (min 100.00%)

## 3. Extreme Daily Return Audit (`|adj_ret| > 25%` in NIFTY 500)
- **Total Flagged Days**: 46

| date                | prev_date           |   gap_days | entity_id    | symbol     |   prev_close |   close |   raw_ret |   adj_ret |           volume | purpose                  |
|:--------------------|:--------------------|-----------:|:-------------|:-----------|-------------:|--------:|----------:|----------:|-----------------:|:-------------------------|
| 2020-02-19 00:00:00 | 2020-02-18 00:00:00 |          1 | INE669E01016 | IDEA       |         3    |    4.2  |     40    |     40    |      1.01556e+09 |                          |
| 2020-03-05 00:00:00 | 2020-03-04 00:00:00 |          1 | INE528G01027 | YESBANK    |        29.3  |   36.8  |     25.6  |     25.6  |      7.84703e+08 |                          |
| 2020-03-06 00:00:00 | 2020-03-05 00:00:00 |          1 | INE528G01027 | YESBANK    |        36.8  |   16.15 |    -56.11 |    -56.11 |      1.26492e+09 |                          |
| 2020-03-09 00:00:00 | 2020-03-06 00:00:00 |          3 | INE528G01027 | YESBANK    |        16.15 |   21.25 |     31.58 |     31.58 |      7.27572e+08 |                          |
| 2020-03-11 00:00:00 | 2020-03-09 00:00:00 |          2 | INE528G01027 | YESBANK    |        21.25 |   28.8  |     35.53 |     35.53 |      4.13677e+08 |                          |
| 2020-03-13 00:00:00 | 2020-03-12 00:00:00 |          1 | INE669E01016 | IDEA       |         4.2  |    5.6  |     33.33 |     33.33 |      1.42257e+09 |                          |
| 2020-03-16 00:00:00 | 2020-03-13 00:00:00 |          3 | INE528G01027 | YESBANK    |        25.55 |   37.1  |     45.21 |     45.21 |      1.66522e+08 |                          |
| 2020-03-17 00:00:00 | 2020-03-16 00:00:00 |          1 | INE528G01027 | YESBANK    |        37.1  |   58.65 |     58.09 |     58.09 |      2.23463e+08 |                          |
| 2020-03-18 00:00:00 | 2020-03-17 00:00:00 |          1 | INE669E01016 | IDEA       |         4.85 |    3.15 |    -35.05 |    -35.05 |      2.22998e+09 |                          |
| 2020-03-19 00:00:00 | 2020-03-18 00:00:00 |          1 | INE148I01020 | IBULHSGFIN |       135.45 |   89.75 |    -33.74 |    -33.74 |      7.3987e+07  |                          |
| 2020-03-23 00:00:00 | 2020-03-20 00:00:00 |          3 | INE918I01018 | BAJAJFINSV |      6233.05 | 4621.05 |    -25.86 |    -25.86 | 688028           |                          |
| 2020-03-23 00:00:00 | 2020-03-20 00:00:00 |          3 | INE774D01024 | M&MFIN     |       210    |  149.85 |    -28.64 |    -28.64 |      3.81086e+06 |                          |
| 2020-03-23 00:00:00 | 2020-03-20 00:00:00 |          3 | INE545U01014 | BANDHANBNK |       231.6  |  173.65 |    -25.02 |    -25.02 |      1.14196e+07 |                          |
| 2020-03-23 00:00:00 | 2020-03-20 00:00:00 |          3 | INE988K01017 | EQUITAS    |        51.6  |   38.2  |    -25.97 |    -25.97 |      3.21966e+06 |                          |
| 2020-03-23 00:00:00 | 2020-03-20 00:00:00 |          3 | INE121A01024 | CHOLAFIN   |       193.25 |  136.05 |    -29.6  |    -29.6  |      3.30692e+06 |                          |
| 2020-03-23 00:00:00 | 2020-03-20 00:00:00 |          3 | INE238A01034 | AXISBANK   |       428.15 |  308.65 |    -27.91 |    -27.91 |      3.76228e+07 |                          |
| 2020-03-23 00:00:00 | 2020-03-20 00:00:00 |          3 | INE180A01020 | MFSL       |       407.75 |  288.55 |    -29.23 |    -29.23 |      1.15284e+06 |                          |
| 2020-03-25 00:00:00 | 2020-03-24 00:00:00 |          1 | INE726G01019 | ICICIPRULI |       254.45 |  320.45 |     25.94 |     25.94 |      5.00206e+06 |                          |
| 2020-03-26 00:00:00 | 2020-03-25 00:00:00 |          1 | INE095A01012 | INDUSINDBK |       301.3  |  435.9  |     44.67 |     44.67 |      4.23267e+07 |                          |
| 2020-03-26 00:00:00 | 2020-03-25 00:00:00 |          1 | INE545U01014 | BANDHANBNK |       154.75 |  215.6  |     39.32 |     39.32 |      2.02489e+07 |                          |
| 2020-04-07 00:00:00 | 2020-04-03 00:00:00 |          4 | INE749A01030 | JINDALSTEL |        63.15 |   81.4  |     28.9  |     28.9  |      5.8702e+07  |                          |
| 2020-06-19 00:00:00 | 2020-06-18 00:00:00 |          1 | INE148I01020 | IBULHSGFIN |       155.15 |  203.4  |     31.1  |     31.1  |      9.79522e+07 |                          |
| 2020-06-22 00:00:00 | 2020-06-19 00:00:00 |          3 | INE935A01035 | GLENMARK   |       409.35 |  519.75 |     26.97 |     26.97 |      8.92666e+07 |                          |
| 2020-07-22 00:00:00 | 2020-07-21 00:00:00 |          1 | INE774D01024 | M&MFIN     |       227.9  |  153.85 |    -32.49 |    -32.49 |      8.32041e+07 | RIGHTS 1:1 @ PRM RS 48/- |
| 2020-09-03 00:00:00 | 2020-09-02 00:00:00 |          1 | INE669E01016 | IDEA       |         9.9  |   12.55 |     26.77 |     26.77 |      1.56184e+09 |                          |

### Verified Corporate Action & Extreme Move Notes
- **Total-Return Adjustment Scope**: `adj_close` and `adj_open` adjust causally for splits, bonuses, AND NSE `PR` `Bc` cash dividends (`DIV`/`SPLDIV`/`INTDIV`). Demergers/rights without explicit exchange ratio formulas are logged via `special_flag` without synthetic price guessing.
- **Supplemental Split Overrides** (omitted from raw `PR` `Bc` archives, verified against NSE prices): `360ONE` (`2023-03-02`, 4.0x: FV split Rs 2 -> Re 1 + 1:1 bonus) and `SHRIRAMFIN` (`2025-01-10`, 5.0x: FV split Rs 10 -> Rs 2).
- **`POLICYBZR` (`2026-09-24`, Rs 1,886.30 -> Rs 1,207.20, -36.00%, 27.35M vol)**: Verified genuine market drawdown triggered by IRDAI draft commission-cap consultation proposals (no split/bonus action; falls within the final OOS holding month `2026-09-01` -> `2026-10-01`).

## 4. Delisting / Early Exit Gaps
- **Total Early Price Terminations in NIFTY 500**: 277 (with open/delayed index exit >5d: 0)

| entity_id    | symbol     | canonical_symbol   | last_traded_date   |   last_close | index_valid_to   | gap_while_marked_member   | notes                                                                                          |
|:-------------|:-----------|:-------------------|:-------------------|-------------:|:-----------------|:--------------------------|:-----------------------------------------------------------------------------------------------|
| INE495B01038 | SUVEN      | SUVEN              | 2020-01-15         |       316.1  | 2020-01-16       | False                     | closed by ind_prs09012020.pdf                                                                  |
| INE935Q01015 | FSC        | FSC                | 2020-03-30         |       110.05 | 2020-03-31       | False                     | inferred-exclude: not in NSE current snapshot, no PR found (closed at next semi-annual review) |
| INE013A01015 | RELCAPITAL | RELCAPITAL         | 2020-06-25         |        10.85 | 2020-06-26       | False                     | closed by ind_prs10062020.pdf                                                                  |
| INE126M01010 | IBULISL    | IBULLSLTD          | 2020-06-25         |        53.8  | 2020-06-26       | False                     | closed by ind_prs10062020.pdf                                                                  |
| INE175A01038 | JISLJALEQS | JISLJALEQS         | 2020-06-25         |        11    | 2020-06-26       | False                     | closed by ind_prs10062020.pdf                                                                  |
| INE202B01012 | DHFL       | DHFL               | 2020-06-25         |        15.95 | 2020-06-26       | False                     | closed by ind_prs10062020.pdf                                                                  |
| INE336H01023 | GAYAPROJ   | GAYAPROJ           | 2020-06-25         |        17    | 2020-06-26       | False                     | closed by ind_prs10062020.pdf                                                                  |
| INE452O01016 | FLFL       | FLFL               | 2020-06-25         |       142.7  | 2020-06-26       | False                     | closed by ind_prs10062020.pdf                                                                  |
| INE500L01026 | SHK        | SHK                | 2020-06-25         |        67.95 | 2020-06-26       | False                     | closed by ind_prs10062020.pdf                                                                  |
| INE529A01010 | FMGOETZE   | FMGOETZE           | 2020-06-25         |       398.4  | 2020-06-26       | False                     | closed by ind_prs10062020.pdf                                                                  |
| INE694C01018 | LAKSHVILAS | LAKSHVILAS         | 2020-06-25         |        22.35 | 2020-06-26       | False                     | closed by ind_prs10062020.pdf                                                                  |
| INE785M01013 | PCJEWELLER | PCJEWELLER         | 2020-06-25         |        16.95 | 2020-06-26       | False                     | closed by ind_prs10062020.pdf                                                                  |
| INE883N01014 | PARAGMILK  | PARAGMILK          | 2020-06-25         |       107.95 | 2020-06-26       | False                     | closed by ind_prs10062020.pdf                                                                  |
| INE956G01038 | WABAG      | WABAG              | 2020-06-25         |       115.5  | 2020-06-26       | False                     | closed by ind_prs10062020.pdf                                                                  |
| INE612J01015 | REPCOHOME  | REPCOHOME          | 2020-09-11         |       180.15 | 2020-09-14       | False                     | closed by ind_prs07092020.pdf                                                                  |
| INE955V01021 | ARVINDFASN | ARVINDFASN         | 2020-09-11         |       134.4  | 2020-09-14       | False                     | closed by ind_prs07092020.pdf                                                                  |
| INE049A01027 | HIMATSEIDE | HIMATSEIDE         | 2020-09-24         |        76.9  | 2020-09-25       | False                     | closed by ind_prs20082020.pdf                                                                  |
| INE142I01023 | TAKE       | TAKE               | 2020-09-24         |        44.1  | 2020-09-25       | False                     | closed by ind_prs20082020.pdf                                                                  |
| INE226H01026 | SADBHAV    | SADBHAV            | 2020-09-24         |        47.5  | 2020-09-25       | False                     | closed by ind_prs20082020.pdf                                                                  |
| INE353K01014 | ITDC       | ITDC               | 2020-09-24         |       224.1  | 2020-09-25       | False                     | closed by ind_prs20082020.pdf                                                                  |
| INE386A01015 | VESUVIUS   | VESUVIUS           | 2020-09-24         |       865.9  | 2020-09-25       | False                     | closed by ind_prs20082020.pdf                                                                  |
| INE508G01029 | TIMETECHNO | TIMETECHNO         | 2020-09-24         |        35.9  | 2020-09-25       | False                     | closed by ind_prs20082020.pdf                                                                  |
| INE896L01010 | INDOSTAR   | INDOSTAR           | 2020-09-24         |       262.5  | 2020-09-25       | False                     | closed by ind_prs20082020.pdf                                                                  |
| INE493A01027 | TATACOFFEE | TATACOFFEE         | 2020-09-29         |       104.5  | 2020-09-30       | False                     | inferred-exclude: not in NSE current snapshot, no PR found (closed at next semi-annual review) |
| INE032A01023 | BOMDYEING  | BOMDYEING          | 2021-03-30         |        71.3  | 2021-03-31       | False                     | closed by ind_prs23022021.pdf                                                                  |

## 5. Cross-Dataset Membership Agreement (`nse-historical-membership` vs `Nifty500_Pit_data`)

|   year | eval_date   |   nse_pit_count |   nifty500_pit_count |   intersection |   union |   jaccard_similarity |
|-------:|:------------|----------------:|---------------------:|---------------:|--------:|---------------------:|
|   2014 | 2014-06-30  |             507 |                  500 |            415 |     592 |               0.701  |
|   2015 | 2015-06-30  |             497 |                  494 |            406 |     585 |               0.694  |
|   2016 | 2016-06-30  |             496 |                  493 |            404 |     585 |               0.6906 |
|   2017 | 2017-06-30  |             497 |                  489 |            457 |     529 |               0.8639 |
|   2018 | 2018-06-30  |             498 |                  500 |            478 |     520 |               0.9192 |
|   2019 | 2019-06-30  |             499 |                  494 |            481 |     512 |               0.9395 |
|   2020 | 2020-06-30  |             498 |                  499 |            491 |     506 |               0.9704 |
|   2021 | 2021-06-30  |             498 |                  489 |            477 |     510 |               0.9353 |
|   2022 | 2022-06-30  |             500 |                  501 |            484 |     517 |               0.9362 |
|   2023 | 2023-06-30  |             501 |                  502 |            489 |     514 |               0.9514 |
|   2024 | 2024-06-30  |             500 |                  494 |            492 |     502 |               0.9801 |
|   2025 | 2025-06-30  |             499 |                  499 |            498 |     500 |               0.996  |
|   2026 | 2026-09-30  |             499 |                  526 |            499 |     526 |               0.9487 |
