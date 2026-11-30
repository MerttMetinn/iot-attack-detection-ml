# Step 1 - Raw data profile

## Files

| Partition | File | Size (GB) | Rows | Columns | Parse time (s) |
|---|---|---:|---:|---:|---:|
| train | `training-flow.csv` | 9.27 | 32,688,174 | 49 | 252.9 |
| test | `test-flow.csv` | 3.97 | 13,998,405 | 49 | 102.7 |

Total rows: **46,686,579**

## Data quality

- **train**: NaN cells 0, +inf 0, -inf 0; label nulls {'attack_name': 0, 'attack_flag': 0, 'attack_step': 0}
- **test**: NaN cells 0, +inf 0, -inf 0; label nulls {'attack_name': 0, 'attack_flag': 0, 'attack_step': 0}

## Constant and ID-like columns

- `telnet` constant in ['test'] (value {'train': 0.0, 'test': 0.0}) - **drop candidate**
- no monotonically non-decreasing column

## Labels

- distinct raw `attack_name` values: {'train': 34, 'test': 34}
- **train** `attack_flag`: {'1': 31919203, '0': 768971}
- **train** `attack_step`: {'action': 31303296, 'benign': 768971, 'infection': 365151, 'reconnaissance': 248564, 'persistence': 2192}
- **test** `attack_flag`: {'1': 13669181, '0': 329224}
- **test** `attack_step`: {'action': 13406126, 'benign': 329224, 'infection': 156028, 'reconnaissance': 106001, 'persistence': 1026}

- most frequent class: `ddos-icmp_flood` (5,042,066, 15.42%)
- least frequent class: `uploading_attack` (883, 0.0027%)
- imbalance ratio (max/min): **5710 : 1**

## attack_name -> attack_step / attack_flag (derived from the data)

Every `attack_name` maps to exactly one `attack_step` and one `attack_flag` in both partitions - the mapping is consistent.

| attack_step | attack_flag | #names | names |
|---|---|---:|---|
| action | 1 | 19 | `ddos-ack_fragmentation`, `ddos-http_flood`, `ddos-icmp_flood`, `ddos-icmp_fragmentation`, `ddos-pshack_flood`, `ddos-rstfinflood`, `ddos-slowloris`, `ddos-syn_flood`, `ddos-synonymousip_flood`, `ddos-tcp_flood`, `ddos-udp_flood`, `ddos-udp_fragmentation`, `dos-http_flood`, `dos-syn_flood`, `dos-tcp_flood`, `dos-udp_flood`, `mirai-greeth_flood`, `mirai-greip_flood`, `mirai-udpplain` |
| benign | 0 | 1 | `benign` |
| infection | 1 | 8 | `browserhijacking`, `commandinjection`, `dictionarybruteforce`, `dns_spoofing`, `mitm-arpspoofing`, `sqlinjection`, `uploading_attack`, `xss` |
| persistence | 1 | 1 | `backdoor_malware` |
| reconnaissance | 1 | 5 | `recon-hostdiscovery`, `recon-osscan`, `recon-pingsweep`, `recon-portscan`, `vulnerabilityscan` |

## Structure of the supplied train/test partition

- row counts: {'train': '32,688,174', 'test': '13,998,405'} -> test share **29.98%**
- per-class test share: min 28.29%, max 31.88%, std 0.50 pp
- all 34 classes are present in both partitions; the rarest class is `uploading_attack` (883 train / 369 test)
- the near-constant per-class share means the split is a **random, class-stratified row split**, not a device-, session-, capture- or time-based split (see discussion question 8).

## Quasi-constant features (near-zero variance)

| column | train std | train distinct | test distinct | mean |
|---|---:|---|---|---:|
| `smtp` | 0.0001749 | 2 | 2 | 3.059e-08 |
| `telnet` | 0.0001749 | 2 | 1 | 3.059e-08 |
| `irc` | 0.0003029 | 2 | 2 | 9.178e-08 |
| `cwr_flag_number` | 0.0008388 | 2 | 2 | 7.036e-07 |
| `ece_flag_number` | 0.001249 | 2 | 2 | 1.56e-06 |
| `dhcp` | 0.001332 | 2 | 2 | 1.774e-06 |
| `drate` | 0.005955 | 2114 | 830 | 4.689e-06 |
| `ssh` | 0.006301 | 2 | 2 | 3.971e-05 |
| `arp` | 0.008089 | 2 | 2 | 6.544e-05 |
| `ipv` | 0.01059 | 2 | 2 | 0.9999 |
| `llc` | 0.01059 | 2 | 2 | 0.9999 |
| `dns` | 0.01141 | 2 | 2 | 0.0001303 |

These carry almost no signal. They are **not** dropped automatically; any removal is decided once, on the training partition only, and documented in Step 3.

## Target-leakage screening

`range_overlap_ratio` = mean pairwise overlap of the per-class [min, max] intervals. 0 means every class sits in its own disjoint band (a column like that would hand the model the label).

No column assigns a unique constant value per class.

Ten lowest-overlap columns:

| column | overlap ratio | degenerate classes | distinct class constants |
|---|---:|---:|---:|
| `fin_count` | 0.2746 | 0 | 0 |
| `flow_duration` | 0.2818 | 0 | 0 |
| `srate` | 0.3809 | 0 | 0 |
| `rate` | 0.3809 | 0 | 0 |
| `covariance` | 0.4243 | 0 | 0 |
| `urg_count` | 0.4402 | 0 | 0 |
| `header_length` | 0.4720 | 0 | 0 |
| `syn_flag_number` | 0.5009 | 14 | 1 |
| `rst_count` | 0.5067 | 0 | 0 |
| `icmp` | 0.5134 | 21 | 1 |
