# Steps 4-5 - Sampling and partitioning (`pilot`)

## Design

The assignment asks for a pilot of *approximately 200,000 records in total*. The supplied 70/30 train/test ratio is preserved, so the pilot is split 70% / 30% before any sampling policy is applied, and the validation subset is then carved out of the training pool only.

| | policy | result |
|---|---|---|
| training pool | per-class **cap** (`min(available, C)`), C found by binary search; rare classes taken whole | C = **4,501** rows/class |
| validation | stratified on `attack_name`, carved out of the training pool | 15% of the pool |
| evaluation | **proportional** to the real class mix, with a per-class **floor** | floor = **50** rows/class |

Why two different policies: a capped training set stops the ten flood classes (96% of the traffic) from swamping the 24 rare ones, which is what macro F1 is meant to expose. The evaluation set instead keeps the **original proportions**, so reported test performance still describes realistic traffic - but with a floor, because a strictly proportional 60,000-row sample would give `uploading_attack` about 1.6 records and its per-class recall would be pure noise.

Draws use `numpy.random.default_rng([42, class_code])` - one independent stream per class - so re-running reproduces the identical rows, and changing one class's allocation does not reshuffle the others. Only row **indices** are stored (`data/splits/pilot_{train,val,test}.npy`), so all three tasks and every model demonstrably use the same rows.

## Resulting sizes

| partition | rows | share of pilot | share of available pool |
|---|---:|---:|---:|
| train | 119,000 | 59.5% | 0.4283% |
| validation | 21,000 | 10.5% | (part of the training pool) |
| test | 60,000 | 30.0% | 0.4286% |
| **total** | **200,000** | 100% | |

Available after cleaning: 32,688,154 training and 13,998,391 evaluation records, so the pilot uses well under 1% of the data.

## Integrity checks (all assertions passed)

- classes present: train **34**, validation **34**, test **34** of 34
- smallest class: train 751, validation 132, test 50 records
- train/validation index intersection: 0 rows
- no duplicated index inside any partition
- classes too small to stratify (forced into train): none

## Task 1 - `attack_flag` counts

| flag | train | val | test |
|---|---:|---:|---:|
| 0 (Benign) | 3,808 | 672 | 1,403 |
| 1 (Attack) | 115,192 | 20,328 | 58,597 |

## Task 2 - `attack_step` counts

| step | train | val | test |
|---|---:|---:|---:|
| benign | 3,808 | 672 | 1,403 |
| reconnaissance | 16,611 | 2,931 | 502 |
| infection | 24,348 | 4,297 | 922 |
| persistence | 1,863 | 329 | 50 |
| action | 72,370 | 12,771 | 57,123 |

## Task 3 - `attack_name` counts (34 classes)

| attack_name | step | train | val | test | train pool available | test pool available |
|---|---|---:|---:|---:|---:|---:|
| `ddos-icmp_flood` | action | 3,826 | 675 | 9,180 | 5,042,057 | 2,158,431 |
| `ddos-udp_flood` | action | 3,808 | 672 | 6,915 | 3,788,661 | 1,623,626 |
| `ddos-tcp_flood` | action | 3,808 | 672 | 5,748 | 3,147,923 | 1,349,742 |
| `ddos-pshack_flood` | action | 3,808 | 672 | 5,230 | 2,866,760 | 1,227,991 |
| `ddos-syn_flood` | action | 3,808 | 672 | 5,179 | 2,843,098 | 1,216,090 |
| `ddos-rstfinflood` | action | 3,808 | 672 | 5,160 | 2,833,687 | 1,211,595 |
| `ddos-synonymousip_flood` | action | 3,808 | 672 | 4,590 | 2,520,495 | 1,077,643 |
| `dos-udp_flood` | action | 3,808 | 672 | 4,248 | 2,321,279 | 997,315 |
| `dos-tcp_flood` | action | 3,808 | 672 | 3,410 | 1,870,797 | 800,648 |
| `dos-syn_flood` | action | 3,808 | 672 | 2,593 | 1,420,063 | 608,771 |
| `benign` | benign | 3,808 | 672 | 1,403 | 768,971 | 329,224 |
| `mirai-greeth_flood` | action | 3,808 | 672 | 1,270 | 693,871 | 297,995 |
| `mirai-udpplain` | action | 3,808 | 672 | 1,138 | 623,456 | 267,120 |
| `mirai-greip_flood` | action | 3,808 | 672 | 961 | 526,334 | 225,348 |
| `ddos-icmp_fragmentation` | action | 3,808 | 672 | 579 | 316,737 | 135,752 |
| `mitm-arpspoofing` | infection | 3,808 | 672 | 393 | 215,478 | 92,115 |
| `ddos-udp_fragmentation` | action | 3,808 | 672 | 366 | 201,098 | 85,827 |
| `ddos-ack_fragmentation` | action | 3,808 | 672 | 363 | 199,885 | 85,219 |
| `dns_spoofing` | infection | 3,808 | 672 | 229 | 125,325 | 53,585 |
| `recon-hostdiscovery` | reconnaissance | 3,808 | 672 | 172 | 94,256 | 40,121 |
| `recon-osscan` | reconnaissance | 3,808 | 672 | 126 | 68,753 | 29,506 |
| `recon-portscan` | reconnaissance | 3,808 | 672 | 104 | 57,903 | 24,377 |
| `dos-http_flood` | action | 3,808 | 672 | 93 | 50,221 | 21,643 |
| `dictionarybruteforce` | infection | 3,808 | 672 | 50 | 9,143 | 3,921 |
| `ddos-http_flood` | action | 3,808 | 672 | 50 | 20,313 | 8,477 |
| `ddos-slowloris` | action | 3,808 | 672 | 50 | 16,545 | 6,881 |
| `vulnerabilityscan` | reconnaissance | 3,808 | 672 | 50 | 26,026 | 11,356 |
| `browserhijacking` | infection | 3,485 | 615 | 50 | 4,100 | 1,759 |
| `commandinjection` | infection | 3,237 | 571 | 50 | 3,808 | 1,601 |
| `sqlinjection` | infection | 3,142 | 555 | 50 | 3,697 | 1,548 |
| `xss` | infection | 2,309 | 408 | 50 | 2,717 | 1,129 |
| `backdoor_malware` | persistence | 1,863 | 329 | 50 | 2,192 | 1,026 |
| `recon-pingsweep` | reconnaissance | 1,379 | 243 | 50 | 1,622 | 640 |
| `uploading_attack` | infection | 751 | 132 | 50 | 883 | 369 |
| **total** | | **119,000** | **21,000** | **60,000** | | |

## Limitation

Sampling changes what the numbers mean. The training distribution is deliberately flattened, so the models see far more rare-attack evidence than a real sensor would; and the evaluation set, while proportional, has a floor that over-represents the 10 rarest classes relative to live traffic. Macro F1 on this sample is therefore an optimistic estimate of rare-class performance on the full 46,686,545-record dataset, while accuracy and weighted F1 stay close to the real mix. The scaling experiment (Step 11) quantifies how much of this is sample-size effect.
