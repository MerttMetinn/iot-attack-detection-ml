# Step 3 - Cleaning, duplicates and conflicting labels

## Precision of the comparison

Deciding whether two records are *identical* is done on the **float64** values, read from a lossless Parquet mirror of the CSVs (`src/ingest_parquet.py`, round-trip verified). This matters: repeating the same duplicate count on a float32 copy of the first 5,000,000 training rows gives

| precision | unique feature vectors | duplicate rows | duplicate share |
|---|---:|---:|---:|
| float64 | 5,000,000 | 0 | 0.0000% |
| float32 | 3,873,389 | 1,126,611 | **22.53%** |

float32 rounding alone would have invented 1,126,611 duplicate records (22.5% of the rows) and a corresponding crop of fake *conflicting labels*. All duplicate and conflict figures below are float64.

## Method

Two independent 64-bit row hashes (`pandas.util.hash_pandas_object`, different hash keys) are computed over the 46 feature columns in a streaming pass. Grouping is done on hash #1; hash #2 is then checked inside every group to detect collisions, and a random sample of duplicate groups is re-read from Parquet and compared value-by-value.

- hash-collision groups (hash #2 disagreed): **0**
- exact float64 re-check: 20 duplicate groups, **0** mismatches

## Invalid values

- NaN cells: **0**, +inf: **0**, -inf: **0**
- records removed or modified for invalid values: **0**

No imputation is required anywhere in this project. A `SimpleImputer` is still kept in the preprocessing pipeline (fit on training data only) so the pipeline stays valid if a future partition does contain gaps.

## Duplicates

| | training partition | evaluation partition |
|---|---:|---:|
| records | 32,688,174 | 13,998,405 |
| distinct feature vectors | 32,688,154 | 13,998,402 |
| duplicate records (features only) | 20 | 3 |
| duplicate records (features **and** label) | 20 | - |

Feature-only and full-row duplicate counts are identical in training (20 = 20), which means every duplicated feature vector also carries the same label.

## Conflicting labels

- feature vectors carrying more than one label: **0**
- records involved: **0**

There are no conflicting labels in this dataset, so the conflict policy never fires. The resolution rule is implemented anyway (`dedup.build_train_keep_mask`, policy `majority`: keep the first record carrying the group's most frequent label, ties broken by the lowest class code) and is reported here for completeness.

## Train / evaluation overlap

- evaluation records whose feature vector also occurs among the retained training records: **11** of 13,998,405 (0.00008%)

## Applied cleaning

| action | records affected |
|---|---:|
| invalid-value removal | 0 |
| training duplicates collapsed to one record each | 20 |
| evaluation duplicates collapsed | 3 |
| evaluation records removed for overlapping training | 11 |

| partition | before | after | retained |
|---|---:|---:|---:|
| train | 32,688,174 | 32,688,154 | 99.9999% |
| test | 13,998,405 | 13,998,391 | 99.9999% |

Because training duplicates are collapsed **before** the validation subset is carved out of the training partition (Step 5), no feature vector can appear in both training and validation either.

All **34** classes survive cleaning in both partitions (classes lost - train: none, test: none).

## Class counts before and after cleaning

| attack_name | step | train before | train after | % kept | test before | test after | % kept |
|---|---|---:|---:|---:|---:|---:|---:|
| `ddos-icmp_flood` | action | 5,042,066 | 5,042,057 | 100.00 | 2,158,438 | 2,158,431 | 100.00 |
| `ddos-udp_flood` | action | 3,788,661 | 3,788,661 | 100.00 | 1,623,626 | 1,623,626 | 100.00 |
| `ddos-tcp_flood` | action | 3,147,924 | 3,147,923 | 100.00 | 1,349,743 | 1,349,742 | 100.00 |
| `ddos-pshack_flood` | action | 2,866,761 | 2,866,760 | 100.00 | 1,227,994 | 1,227,991 | 100.00 |
| `ddos-syn_flood` | action | 2,843,100 | 2,843,098 | 100.00 | 1,216,090 | 1,216,090 | 100.00 |
| `ddos-rstfinflood` | action | 2,833,689 | 2,833,687 | 100.00 | 1,211,596 | 1,211,595 | 100.00 |
| `ddos-synonymousip_flood` | action | 2,520,495 | 2,520,495 | 100.00 | 1,077,643 | 1,077,643 | 100.00 |
| `dos-udp_flood` | action | 2,321,280 | 2,321,279 | 100.00 | 997,315 | 997,315 | 100.00 |
| `dos-tcp_flood` | action | 1,870,797 | 1,870,797 | 100.00 | 800,648 | 800,648 | 100.00 |
| `dos-syn_flood` | action | 1,420,063 | 1,420,063 | 100.00 | 608,771 | 608,771 | 100.00 |
| `benign` | benign | 768,971 | 768,971 | 100.00 | 329,224 | 329,224 | 100.00 |
| `mirai-greeth_flood` | action | 693,871 | 693,871 | 100.00 | 297,995 | 297,995 | 100.00 |
| `mirai-udpplain` | action | 623,456 | 623,456 | 100.00 | 267,120 | 267,120 | 100.00 |
| `mirai-greip_flood` | action | 526,334 | 526,334 | 100.00 | 225,348 | 225,348 | 100.00 |
| `ddos-icmp_fragmentation` | action | 316,737 | 316,737 | 100.00 | 135,752 | 135,752 | 100.00 |
| `mitm-arpspoofing` | infection | 215,478 | 215,478 | 100.00 | 92,115 | 92,115 | 100.00 |
| `ddos-udp_fragmentation` | action | 201,098 | 201,098 | 100.00 | 85,827 | 85,827 | 100.00 |
| `ddos-ack_fragmentation` | action | 199,885 | 199,885 | 100.00 | 85,219 | 85,219 | 100.00 |
| `dns_spoofing` | infection | 125,325 | 125,325 | 100.00 | 53,586 | 53,585 | 100.00 |
| `recon-hostdiscovery` | reconnaissance | 94,256 | 94,256 | 100.00 | 40,122 | 40,121 | 100.00 |
| `recon-osscan` | reconnaissance | 68,753 | 68,753 | 100.00 | 29,506 | 29,506 | 100.00 |
| `recon-portscan` | reconnaissance | 57,907 | 57,903 | 99.99 | 24,377 | 24,377 | 100.00 |
| `dos-http_flood` | action | 50,221 | 50,221 | 100.00 | 21,643 | 21,643 | 100.00 |
| `vulnerabilityscan` | reconnaissance | 26,026 | 26,026 | 100.00 | 11,356 | 11,356 | 100.00 |
| `ddos-http_flood` | action | 20,313 | 20,313 | 100.00 | 8,477 | 8,477 | 100.00 |
| `ddos-slowloris` | action | 16,545 | 16,545 | 100.00 | 6,881 | 6,881 | 100.00 |
| `dictionarybruteforce` | infection | 9,143 | 9,143 | 100.00 | 3,921 | 3,921 | 100.00 |
| `browserhijacking` | infection | 4,100 | 4,100 | 100.00 | 1,759 | 1,759 | 100.00 |
| `commandinjection` | infection | 3,808 | 3,808 | 100.00 | 1,601 | 1,601 | 100.00 |
| `sqlinjection` | infection | 3,697 | 3,697 | 100.00 | 1,548 | 1,548 | 100.00 |
| `xss` | infection | 2,717 | 2,717 | 100.00 | 1,129 | 1,129 | 100.00 |
| `backdoor_malware` | persistence | 2,192 | 2,192 | 100.00 | 1,026 | 1,026 | 100.00 |
| `recon-pingsweep` | reconnaissance | 1,622 | 1,622 | 100.00 | 640 | 640 | 100.00 |
| `uploading_attack` | infection | 883 | 883 | 100.00 | 369 | 369 | 100.00 |
| **total** | | **32,688,174** | **32,688,154** | | **13,998,405** | **13,998,391** | |

Full table: `results/step3_class_counts.csv`. Runtime: 131 s.
