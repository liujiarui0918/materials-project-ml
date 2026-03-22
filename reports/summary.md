# Crystal Property Benchmark Report

## Data Source

- Source: Matbench v0.1 structure datasets hosted by the Materials Project / Matminer.
- Tasks: matbench_mp_gap, matbench_mp_e_form, matbench_mp_is_metal.
- Models: CGCNN, ALIGNN, M3GNet.

## Task Summaries

### matbench_mp_gap

- Task type: regression
- Samples used: 106113
- Mean sites per structure: 30.02
| model   |    mae |   rmse |     r2 |
|:--------|-------:|-------:|-------:|
| m3gnet  | 0.2244 | 0.4712 | 0.9133 |
| alignn  | 0.2487 | 0.4723 | 0.9129 |
| cgcnn   | 0.2768 | 0.494  | 0.9047 |

Best model: m3gnet

### matbench_mp_e_form

- Task type: regression
- Samples used: 132752
- Mean sites per structure: 29.15
| model   |    mae |   rmse |     r2 |
|:--------|-------:|-------:|-------:|
| alignn  | 0.0313 | 0.0558 | 0.9977 |
| m3gnet  | 0.0315 | 0.0577 | 0.9975 |
| cgcnn   | 0.0563 | 0.092  | 0.9937 |

Best model: alignn
