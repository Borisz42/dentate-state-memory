# Paper 1b CPU Robustness Diagnostics

## Story-Clustered Paired Bootstrap CIs (BABILong)
- Dev 2x2 (500 items, 274 story clusters):
  - `render_term`: +6.4 [+2.3, +10.7] pp
  - `mechanism_modules_off`: +8.6 [+4.4, +12.7] pp
  - `mechanism_modules_on`: +42.6 [+37.3, +48.4] pp
- Test t42 (100 items, 82 story clusters):
  - `dentate_minus_render_matched`: +55.0 [+44.3, +65.3] pp
  - `dentate_minus_binary_flag`: +55.0 [+43.1, +66.3] pp
  - `dentate_minus_hybrid`: +66.0 [+56.0, +75.0] pp
  - `dentate_minus_oracle`: +28.0 [+15.4, +40.2] pp

## BABILong Dev Length Curve (8K..128K, n=100/length)
- `D_on`: 8k:75.0% | 16k:73.0% | 32k:72.0% | 64k:69.0% | 128k:70.0%
- `R_on`: 8k:33.0% | 16k:36.0% | 32k:30.0% | 64k:25.0% | 128k:22.0%
- `D_off`: 8k:47.0% | 16k:39.0% | 32k:39.0% | 64k:32.0% | 128k:37.0%
- `R_off`: 8k:37.0% | 16k:35.0% | 32k:32.0% | 64k:25.0% | 128k:22.0%
- `H`: 8k:23.0% | 16k:28.0% | 32k:26.0% | 64k:24.0% | 128k:18.0%
- `F_on`: 8k:44.0% | 16k:39.0% | 32k:34.0% | 64k:27.0% | 128k:31.0%

## BABILong Test Recall vs Accuracy (n=100)
- `dentate`: any_gold=92.0% (92/100), all_gold=52.0% (52/100), acc=82.0% (82/100)
- `oracle_evidence`: any_gold=100.0% (100/100), all_gold=100.0% (100/100), acc=54.0% (54/100)
- `binary_flag`: any_gold=93.0% (93/100), all_gold=52.0% (52/100), acc=27.0% (27/100)
- `esr_render_matched`: any_gold=94.0% (94/100), all_gold=52.0% (52/100), acc=27.0% (27/100)
- `hybrid_rag`: any_gold=97.0% (97/100), all_gold=49.0% (49/100), acc=16.0% (16/100)

## BABILong Test Strictly Dev-Unseen vs Dev-Seen Stories
- `unseen` (n=60, 51 clusters): dentate=85.0%, oracle_evidence=58.3%, binary_flag=23.3%, esr_render_matched=30.0%, hybrid_rag=16.7%
  - `dentate_minus_hybrid`: +68.3 [+54.5, +80.0] pp
  - `dentate_minus_render_matched`: +55.0 [+40.7, +68.9] pp
  - `dentate_minus_binary_flag`: +61.7 [+47.4, +74.6] pp
- `seen` (n=40, 31 clusters): dentate=77.5%, oracle_evidence=47.5%, binary_flag=32.5%, esr_render_matched=22.5%, hybrid_rag=15.0%
  - `dentate_minus_hybrid`: +62.5 [+48.6, +76.2] pp
  - `dentate_minus_render_matched`: +55.0 [+39.0, +70.3] pp
  - `dentate_minus_binary_flag`: +45.0 [+24.3, +63.6] pp

## Binary-Flag Prompt Sufficiency on 89 Store-Correct BABILong Test Rows
- Gold text in Reader prompt: 63/89 (70.8%)
- Binary-flag accuracy given gold in prompt: 22/63 (34.9%)
- Binary-flag overall accuracy on 89 rows: 22/89 (24.7%)

## Controls Split: Static (n=420) vs Conversational (n=58)
- `q2b`: Static Dentate 52.9% vs Hybrid 46.9% (best dense_rag 49.0%) | Dialogue Dentate 48.3% vs Hybrid 56.9% (best llm_modulo_tools 58.6%)
- `q4b`: Static Dentate 57.9% vs Hybrid 58.1% (best llm_modulo_tools 58.6%) | Dialogue Dentate 53.4% vs Hybrid 65.5% (best hybrid_rag 65.5%)
- `lfm3`: Static Dentate 50.0% vs Hybrid 45.7% (best dense_rag 46.0%) | Dialogue Dentate 55.2% vs Hybrid 60.3% (best dense_rag 63.8%)

## LongMemEval_S Official-Judge Split (t42, Qwen3.5-2B)
- `dentate`: KU=62.5% (10/16), TR=38.5% (10/26), state=47.6%, other=48.3%, all=48.0%
- `hybrid_rag`: KU=81.2% (13/16), TR=50.0% (13/26), state=61.9%, other=56.9%, all=59.0%
- `esr_render_matched`: KU=56.2% (9/16), TR=34.6% (9/26), state=42.9%, other=50.0%, all=47.0%
- `binary_flag`: KU=56.2% (9/16), TR=34.6% (9/26), state=42.9%, other=44.8%, all=44.0%
- Dentate asserted on all 100 (n=8): Dentate 4/8 (50.0%) vs Hybrid 4/8 (50.0%)

## Critic-Repair Rounds (t42_syn)
- `dentate`: state_syn multi-round 19/220 (8.6%, dist={'0': 201, '1': 17, '2': 2}); all_syn 19/340 (5.6%)
- `esr_render_matched`: state_syn multi-round 3/220 (1.4%, dist={'0': 217, '1': 1, '2': 2}); all_syn 3/340 (0.9%)
- `binary_flag`: state_syn multi-round 11/220 (5.0%, dist={'0': 209, '1': 5, '2': 6}); all_syn 11/340 (3.2%)
- `QuantitativeLedgerCritic` VT misfires on Dentate: 2

## Mean Packed Token Utilization (Test, B = 4,096)
- State, synthetic:
  - `dentate`: 3973 tok (97.0% of B, n=220)
  - `esr_render_matched`: 4008 tok (97.8% of B, n=220)
  - `binary_flag`: 4005 tok (97.8% of B, n=220)
  - `hybrid_rag`: 3301 tok (80.6% of B, n=220)
  - `hybrid_rag_tm`: 3886 tok (94.9% of B, n=220)
  - `dense_rag`: 2881 tok (70.3% of B, n=220)
  - `dense_rag_tm`: 3872 tok (94.5% of B, n=220)
- LongMemEval_S (all 100 test):
  - `dentate`: 4083 tok (99.7% of B, n=100)
  - `esr_render_matched`: 4085 tok (99.7% of B, n=100)
  - `binary_flag`: 4086 tok (99.7% of B, n=100)
  - `hybrid_rag`: 2275 tok (55.5% of B, n=100)
  - `hybrid_rag_tm`: 3972 tok (97.0% of B, n=100)
  - `dense_rag`: 1857 tok (45.3% of B, n=100)
  - `dense_rag_tm`: 3957 tok (96.6% of B, n=100)

## Graphiti 8k+16k Slice Parity: 77.5% (40 rows)

