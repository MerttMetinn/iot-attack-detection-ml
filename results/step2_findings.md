# Step 2 - Label normalization and target derivation

## Canonical mapping

No separate `ATTACK_STEPS` file was supplied with the assignment. The delivered CSVs already contain an `attack_step` column, and Step 1 established that `attack_name -> (attack_step, attack_flag)` is 1:1 and identical in both partitions across all 46,686,579 records, with zero ambiguous names. **That mapping is adopted as the canonical `ATTACK_STEPS` mapping** and is hard-coded in `src/labels.py`, so the pipeline no longer reads the supplied `attack_step` column: `attack_flag` and `attack_step` are derived from the canonical `attack_name` alone. This also keeps the three targets from ever being used to predict one another.

Adopted mapping: `results/step2_attack_steps.json`.

## Normalization

`normalize_label()` applies, in order: trim, lowercase, whitespace -> `_`, collapse repeated separators, explicit alias table (including `benigntraffic -> benign` and `ddos-rstfin_flood -> ddos-rstfinflood` as required by the assignment), then a separator-insensitive fallback match against the 34 canonical names.

| | |
|---|---:|
| distinct raw labels | 34 |
| distinct canonical labels | 34 |
| records whose label text changed | **0** |
| unmapped labels | 0 |

The raw labels in this release are **already canonical**: all 34 values are lowercase and separator-consistent, `benigntraffic` does not occur (only `benign`), and `ddos-rstfin_flood` does not occur (only `ddos-rstfinflood`). Normalization therefore relabels **0 records** and merges nothing - it is kept as a defensive guard, and the alias table still covers the variants named in the assignment should a different release be used. Full raw -> canonical table: `results/step2_label_mapping.csv`.

## Verification of the derived targets

Every `(attack_name, attack_step, attack_flag)` combination that occurs in the data was checked against the derivation (this covers 46,686,579 records):

- `attack_step` mismatches: **0**
- `attack_flag` mismatches: **0**
- `assert_canonical()` passed: exactly **34** classes, no missing, no extra.

## Resulting target distributions (full dataset, both partitions)

### Task 1 - `attack_flag`

| flag | meaning | records | share |
|---|---|---:|---:|
| 0 | Benign | 1,098,195 | 2.352% |
| 1 | Attack (positive class) | 45,588,384 | 97.648% |

### Task 2 - `attack_step`

| step | #attack_names | records | share |
|---|---:|---:|---:|
| benign | 1 | 1,098,195 | 2.3523% |
| reconnaissance | 5 | 354,565 | 0.7595% |
| infection | 8 | 521,179 | 1.1163% |
| persistence | 1 | 3,218 | 0.0069% |
| action | 19 | 44,709,422 | 95.7650% |

### Task 3 - `attack_name` (34 classes)

| # | attack_name | attack_step | flag | records | share |
|---:|---|---|---:|---:|---:|
| 1 | `ddos-icmp_flood` | action | 1 | 7,200,504 | 15.4231% |
| 2 | `ddos-udp_flood` | action | 1 | 5,412,287 | 11.5928% |
| 3 | `ddos-tcp_flood` | action | 1 | 4,497,667 | 9.6337% |
| 4 | `ddos-pshack_flood` | action | 1 | 4,094,755 | 8.7707% |
| 5 | `ddos-syn_flood` | action | 1 | 4,059,190 | 8.6946% |
| 6 | `ddos-rstfinflood` | action | 1 | 4,045,285 | 8.6648% |
| 7 | `ddos-synonymousip_flood` | action | 1 | 3,598,138 | 7.7070% |
| 8 | `dos-udp_flood` | action | 1 | 3,318,595 | 7.1082% |
| 9 | `dos-tcp_flood` | action | 1 | 2,671,445 | 5.7221% |
| 10 | `dos-syn_flood` | action | 1 | 2,028,834 | 4.3456% |
| 11 | `benign` | benign | 0 | 1,098,195 | 2.3523% |
| 12 | `mirai-greeth_flood` | action | 1 | 991,866 | 2.1245% |
| 13 | `mirai-udpplain` | action | 1 | 890,576 | 1.9076% |
| 14 | `mirai-greip_flood` | action | 1 | 751,682 | 1.6101% |
| 15 | `ddos-icmp_fragmentation` | action | 1 | 452,489 | 0.9692% |
| 16 | `mitm-arpspoofing` | infection | 1 | 307,593 | 0.6588% |
| 17 | `ddos-udp_fragmentation` | action | 1 | 286,925 | 0.6146% |
| 18 | `ddos-ack_fragmentation` | action | 1 | 285,104 | 0.6107% |
| 19 | `dns_spoofing` | infection | 1 | 178,911 | 0.3832% |
| 20 | `recon-hostdiscovery` | reconnaissance | 1 | 134,378 | 0.2878% |
| 21 | `recon-osscan` | reconnaissance | 1 | 98,259 | 0.2105% |
| 22 | `recon-portscan` | reconnaissance | 1 | 82,284 | 0.1762% |
| 23 | `dos-http_flood` | action | 1 | 71,864 | 0.1539% |
| 24 | `vulnerabilityscan` | reconnaissance | 1 | 37,382 | 0.0801% |
| 25 | `ddos-http_flood` | action | 1 | 28,790 | 0.0617% |
| 26 | `ddos-slowloris` | action | 1 | 23,426 | 0.0502% |
| 27 | `dictionarybruteforce` | infection | 1 | 13,064 | 0.0280% |
| 28 | `browserhijacking` | infection | 1 | 5,859 | 0.0125% |
| 29 | `commandinjection` | infection | 1 | 5,409 | 0.0116% |
| 30 | `sqlinjection` | infection | 1 | 5,245 | 0.0112% |
| 31 | `xss` | infection | 1 | 3,846 | 0.0082% |
| 32 | `backdoor_malware` | persistence | 1 | 3,218 | 0.0069% |
| 33 | `recon-pingsweep` | reconnaissance | 1 | 2,262 | 0.0048% |
| 34 | `uploading_attack` | infection | 1 | 1,252 | 0.0027% |
