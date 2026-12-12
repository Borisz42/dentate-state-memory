# EXP-74: derived-edge id fix (Qwen3.5-2B, test, BABILong qa1-qa3, paired n = 60)

| store | arm | qa1 | qa2 | qa3 | all |
| :-- | :-- | --: | --: | --: | --: |
| published | dentate | 20/20 | 14/20 | 16/20 | 50/60 |
| published | esr_render_matched | 8/20 | 7/20 | 1/20 | 16/60 |
| published | binary_flag | 17/20 | 5/20 | 4/20 | 26/60 |
| rblegacy | dentate | 20/20 | 13/20 | 16/20 | 49/60 |
| rblegacy | esr_render_matched | 9/20 | 8/20 | 3/20 | 20/60 |
| rblegacy | binary_flag | 17/20 | 6/20 | 4/20 | 27/60 |
| fixid | dentate | 19/20 | 14/20 | 15/20 | 48/60 |
| fixid | esr_render_matched | 11/20 | 9/20 | 3/20 | 23/60 |
| fixid | binary_flag | 14/20 | 12/20 | 3/20 | 29/60 |

## Store-correct paired split (rows where the dentate arm's stated store value is correct)

| store | n store-correct | dentate | esr_render_matched | binary_flag |
| :-- | --: | --: | --: | --: |
| published | 51 | 45/51 | 16/51 | 23/51 |
| rblegacy | 51 | 44/51 | 20/51 | 24/51 |
| fixid | 51 | 46/51 | 23/51 | 28/51 |

## Dentate rows that change between rblegacy and fixid

- babilong_qa1_qa1_64k_007: gold 'bathroom'; legacy [] -> right; fixid [] -> wrong
- babilong_qa2_qa2_128k_010: gold 'bathroom'; legacy ['bathroom'] -> right; fixid ['bathroom'] -> wrong
- babilong_qa2_qa2_8k_004: gold 'kitchen'; legacy ['kitchen'] -> wrong; fixid ['kitchen'] -> right
- babilong_qa2_qa2_8k_015: gold 'garden'; legacy ['garden'] -> wrong; fixid ['garden'] -> right
- babilong_qa3_qa3_16k_006: gold 'garden'; legacy ['bedroom'] -> right; fixid ['bedroom'] -> wrong
- babilong_qa3_qa3_32k_004: gold 'kitchen'; legacy ['kitchen'] -> wrong; fixid ['kitchen'] -> right
- babilong_qa3_qa3_8k_002: gold 'kitchen'; legacy ['bathroom'] -> right; fixid ['bathroom'] -> wrong

Runs: {"published": {"dentate": "run_20261129_221450_t42_syn_dentate", "esr_render_matched": "run_20261129_235506_t42_syn_esr_render_matched", "binary_flag": "run_20261130_000903_t42_syn_binary_flag"}, "rblegacy": {"dentate": "run_20261204_011922_p1b_rblegacy_dentate", "esr_render_matched": "run_20261204_012058_p1b_rblegacy_esr_render_matched", "binary_flag": "run_20261204_012300_p1b_rblegacy_binary_flag"}, "fixid": {"dentate": "run_20261204_011000_p1b_fixid_dentate", "esr_render_matched": "run_20261204_011246_p1b_fixid_esr_render_matched", "binary_flag": "run_20261204_011551_p1b_fixid_binary_flag"}}
