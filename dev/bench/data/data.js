window.BENCHMARK_DATA = {
  "lastUpdate": 1796046086684,
  "repoUrl": "https://github.com/Eldriss-Studio/tardigrade-db",
  "entries": {
    "TardigradeDB Performance": [
      {
        "commit": {
          "author": {
            "email": "flagrare@live.it",
            "name": "Flagrare",
            "username": "Flagrare"
          },
          "committer": {
            "email": "flagrare@live.it",
            "name": "Flagrare",
            "username": "Flagrare"
          },
          "distinct": true,
          "id": "bbe164c07729327e63e51c50010d521df42a0453",
          "message": "🐛 fix(ci): run each criterion bench target individually (again)\n\nThe workspace-level cargo bench passes --output-format bencher to lib\ntest binaries that don't support it. Must run each --bench target by\nname. Previous fix was overwritten when bench.yml was modified.",
          "timestamp": "2026-04-22T15:56:38-03:00",
          "tree_id": "d611f0e1ad8486c88ff1cc7308fbfc7e4a53dfdf",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/bbe164c07729327e63e51c50010d521df42a0453"
        },
        "date": 1776884820441,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 278,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 531,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1077,
            "range": "± 79",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2084,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4161,
            "range": "± 46",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 97,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 185,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 350,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 707,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1366,
            "range": "± 15",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 715,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1418,
            "range": "± 38",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2813,
            "range": "± 24",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 333840,
            "range": "± 46893",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 17850,
            "range": "± 45",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 39,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 95,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 215,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 455,
            "range": "± 15",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 19,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 35,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 64,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 124,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 10848,
            "range": "± 269",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 41304,
            "range": "± 141",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 163650,
            "range": "± 339",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 291669,
            "range": "± 2045",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 8340990,
            "range": "± 22368",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 34054728,
            "range": "± 72691",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14427,
            "range": "± 73",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 29898845,
            "range": "± 1817940",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 304434255,
            "range": "± 9064125",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3027672,
            "range": "± 90147",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 330764,
            "range": "± 63505",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 114981,
            "range": "± 1983",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "flagrare@live.it",
            "name": "Flagrare",
            "username": "Flagrare"
          },
          "committer": {
            "email": "flagrare@live.it",
            "name": "Flagrare",
            "username": "Flagrare"
          },
          "distinct": true,
          "id": "ba12e2ac9cde90ba3cb7e48561f4a0e6faa01e27",
          "message": "🐛 fix(docs): correct API docs link in bench dashboard (../../ not ../)",
          "timestamp": "2026-04-22T16:09:22-03:00",
          "tree_id": "845b25f45a6145206c9d91ae64145b43fe792826",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/ba12e2ac9cde90ba3cb7e48561f4a0e6faa01e27"
        },
        "date": 1776885564730,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 277,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 529,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1070,
            "range": "± 8",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2091,
            "range": "± 9",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4153,
            "range": "± 45",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 96,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 186,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 349,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 707,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1363,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 715,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1418,
            "range": "± 18",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2814,
            "range": "± 86",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 352439,
            "range": "± 29613",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 17371,
            "range": "± 40",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 39,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 95,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 215,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 454,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 19,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 35,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 65,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 124,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 10819,
            "range": "± 32",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 41379,
            "range": "± 39",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 162773,
            "range": "± 353",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 292007,
            "range": "± 11321",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 8089653,
            "range": "± 6793",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 32899480,
            "range": "± 49362",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14413,
            "range": "± 79",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 44061369,
            "range": "± 5875280",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 459207921,
            "range": "± 66443416",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3013460,
            "range": "± 17700",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 482821,
            "range": "± 4845442",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 114655,
            "range": "± 335",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "4cd33b1fba69fd7eecb56d321fba7b65321584d2",
          "message": "ci(bench): make full compare/publish resilient to placeholder baselines",
          "timestamp": "2026-04-22T23:52:24Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/4cd33b1fba69fd7eecb56d321fba7b65321584d2"
        },
        "date": 1776902072355,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 226,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 432,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 845,
            "range": "± 40",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 1678,
            "range": "± 46",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 3374,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 81,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 153,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 294,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 612,
            "range": "± 10",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1178,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 584,
            "range": "± 9",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1139,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2286,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 343210,
            "range": "± 1526517",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 16460,
            "range": "± 94",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 33,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 75,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 180,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 390,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 15,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 28,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 53,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 99,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 8427,
            "range": "± 181",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 32105,
            "range": "± 270",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 126923,
            "range": "± 1816",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 216227,
            "range": "± 308",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 6257664,
            "range": "± 44021",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 25980412,
            "range": "± 204931",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 11606,
            "range": "± 19",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 37465362,
            "range": "± 67970592",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 651632540,
            "range": "± 559683836",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 2819885,
            "range": "± 7861",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 330027,
            "range": "± 1281485",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 99388,
            "range": "± 447",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "58079e622f4034683abfb78f05f84af051798351",
          "message": "✨ feat(vllm): align retrieval key with last-token-of-last-layer (Step 6)\n\nReplace the mean-pooled layer-0 K retrieval key with the last-token K\nprojection from the last layer. Mirror the change on the query side: use\nthe last token's embedding instead of the mean.\n\nWhy:\n- Engine evidence (docs/experiments/kv-cache-validation.md): mean-pool\n  produces a 31% recall \"gravity well\" — averaged vectors land in a dense\n  region near every other averaged vector, so dot products fail to\n  discriminate. Last-token data carries the model's \"current focus\"\n  after attending over the prompt, which is a much sharper signal.\n- Asymmetric save/query strategies match: save uses last-token K from\n  the deepest layer (post-attention); query uses last-token embedding\n  (cheap CPU lookup, no GPU forward). Aligned positionally even though\n  the source representations differ.\n- Constraint: mem_write_pack accepts one key per pack. The richer\n  per-token Top5Avg path that the engine validated to 100% recall\n  needs a different storage primitive (per-cell write); deferred.\n- Constraint: requires hidden_size == kv_dim, which holds for Qwen3-0.6B\n  (1024 == 8*128). For models where they differ, a future projection\n  layer is needed.\n\nResult on the A/B test (test_primed_request_changes_generation_after_relevant_save):\n- Still SKIPs. Diagnostic logging revealed the gating issue is upstream:\n  the scheduler-side connector instance sees pack_count=0 for the entire\n  test session because TardigradeDB engine state is cached at open-time\n  and the scheduler never sees the worker-side writes.\n- This is Gap 7 in the original gap-closure plan: engine cross-process\n  visibility. Documented as a separate Rust engine RFC. Until that lands,\n  Step 6's improved keys are stored correctly but never queried against\n  on the matching path.\n\nThe connector-side change is correct in isolation. Verified by full suite:\n25 passed + 1 skipped (the A/B), 0 regressions on save / load / spy /\ncross-session / format tests.",
          "timestamp": "2026-04-27T02:10:45Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/58079e622f4034683abfb78f05f84af051798351"
        },
        "date": 1777271392089,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 281,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 534,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1072,
            "range": "± 31",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2102,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4160,
            "range": "± 41",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 102,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 185,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 349,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 710,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1449,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 720,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1421,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2812,
            "range": "± 13",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 392195,
            "range": "± 48711",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 17464,
            "range": "± 43",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 17276,
            "range": "± 43",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 17454,
            "range": "± 82",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 17317,
            "range": "± 78",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 17522,
            "range": "± 36",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 17460,
            "range": "± 72",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 17647,
            "range": "± 71",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 37,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 83,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 207,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 447,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 18,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 33,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 62,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 122,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 10877,
            "range": "± 31",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 41349,
            "range": "± 64",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 163460,
            "range": "± 288",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 359349,
            "range": "± 990",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 1481158,
            "range": "± 11864",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 4284358,
            "range": "± 184571",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 291599,
            "range": "± 723",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 8348459,
            "range": "± 49611",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 33093956,
            "range": "± 115864",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14714,
            "range": "± 112",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 36765695,
            "range": "± 3877129",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 364711166,
            "range": "± 24008899",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3020011,
            "range": "± 9526",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 408766,
            "range": "± 4846060",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 114021,
            "range": "± 920",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 467581,
            "range": "± 1765",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 4271831,
            "range": "± 18322",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 8070889,
            "range": "± 172568",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 367930,
            "range": "± 1698",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 367903,
            "range": "± 1434",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 468933,
            "range": "± 2837",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 470691,
            "range": "± 8008",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 757665,
            "range": "± 4327",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 764894,
            "range": "± 1798",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 1911505,
            "range": "± 20787",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 1924509,
            "range": "± 22180",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 4158618,
            "range": "± 19763",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 4170980,
            "range": "± 13907",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 4262609,
            "range": "± 16840",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 4282580,
            "range": "± 17925",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 4556177,
            "range": "± 15317",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 4565157,
            "range": "± 9728",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 5723641,
            "range": "± 11610",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 5736546,
            "range": "± 22300",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 13047053,
            "range": "± 204477",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 13040302,
            "range": "± 257966",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 13262832,
            "range": "± 253461",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 13174146,
            "range": "± 272127",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 13584561,
            "range": "± 265325",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 13580019,
            "range": "± 299624",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 14901673,
            "range": "± 343279",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 14769972,
            "range": "± 299074",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 459556,
            "range": "± 1200",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 458438,
            "range": "± 9369",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 459817,
            "range": "± 2572",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 458745,
            "range": "± 1855",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 460796,
            "range": "± 1998",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 460936,
            "range": "± 1237",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 461295,
            "range": "± 955",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 461842,
            "range": "± 5810",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 4247833,
            "range": "± 17871",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 4253874,
            "range": "± 17231",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 4250395,
            "range": "± 7794",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 4255026,
            "range": "± 14796",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 4291607,
            "range": "± 10449",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 4262881,
            "range": "± 119362",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 4281415,
            "range": "± 20002",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 4277513,
            "range": "± 8977",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 8052955,
            "range": "± 246756",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 7941976,
            "range": "± 133882",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 8121298,
            "range": "± 410692",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 8034420,
            "range": "± 259155",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 8085886,
            "range": "± 201554",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 7969635,
            "range": "± 152126",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 8018772,
            "range": "± 148860",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 8016266,
            "range": "± 233293",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "c7963cdd164aaeb1783070f3f1fff0136af968b2",
          "message": "✨ feat(reranker): cross-encoder Stage-2 — vague R@5 46% → 64%, moderate 28% → 68%\n\nAdds python/tardigrade_hooks/reranker.py::CrossEncoderReranker, a Stage-2\ntext reranker that runs over the engine's top-K candidates when memo text\nis available. Default model: cross-encoder/ms-marco-MiniLM-L-6-v2 (22M\nparams, MiniLM arch arXiv:2002.10957, trained on MS MARCO arXiv:1611.09268,\nwrapped via sentence-transformers arXiv:1908.10084).\n\nWhy this works where PRF didn't: the cross-encoder lets every query token\nattend to every document token jointly — strictly more expressive than\nthe bi-encoder dot product. PRF tried to perturb the query indirectly;\nthe cross-encoder does the right thing directly with a tiny dedicated\nmodel.\n\nEmpirical (RTX 3070 Ti, Qwen3-0.6B, 100-cell corpus, 230 queries):\n\n| mode              | specific | moderate    | vague       | p95   |\n|-------------------|----------|-------------|-------------|-------|\n| baseline (none)   | 100%     | 28%         | 46%         | 67ms  |\n| centered          | 100%     | 59% (+31pp) | 50% (+4pp)  | 58ms  |\n| none + rerank     | 100%     | 57% (+29pp) | 62% (+16pp) | 77ms  |\n| centered + rerank | 100%     | 68% (+40pp) | 64% (+18pp) | 86ms  |\n\nStacking is additive — mean-centering improves the candidate set the\nreranker scores from. The cross-encoder gets the best of both: better\ncandidates AND stronger pairwise scoring.\n\nAPI:\n  from tardigrade_hooks.reranker import CrossEncoderReranker\n  reranker = CrossEncoderReranker()\n  ordered = reranker.rerank(\n      query_text=question,\n      candidates=engine.mem_read_tokens(query_tokens, k=10, owner=1),\n      get_text=lambda h: text_lookup[int(h.cell_id)],\n  )\n\nBench harness integration:\n- TDB_BENCH_RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2 in the\n  Tardigrade adapter enables Stage-2 reranking transparently.\n- docs/experiments/vague_queries/bench_vague.py grew --rerank flag.\n\nCaveat: MS MARCO is short web passages, not first-person diary text.\nFine-tuning the reranker on agent-memory data would likely give another\n5–10pp. Tracked as future work.\n\nTests: +5 Python (test_reranker.py). Full suite green: 300 Rust + 279\nPython = 579 total.\n\nExternal references added to docs/refs/external-references.md:\n- MiniLM (arXiv:2002.10957) in B1\n- Sentence-BERT/sentence-transformers (arXiv:1908.10084) in B1\n- MS MARCO (arXiv:1611.09268) in B1\n- Pinecone two-stage retrieval pattern in B1\n- Cross-encoder reranker in C1 implementation table\n- Mean-centering + Latent PRF rows added to C1 (algorithms implemented)",
          "timestamp": "2026-05-02T22:56:21Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/c7963cdd164aaeb1783070f3f1fff0136af968b2"
        },
        "date": 1777876842830,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 301,
            "range": "± 21",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 573,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1100,
            "range": "± 44",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2169,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4413,
            "range": "± 11",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 111,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 202,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 385,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 790,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1524,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 754,
            "range": "± 102",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1469,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2999,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 217352,
            "range": "± 11812",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 21651,
            "range": "± 62",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 20470,
            "range": "± 272",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 21541,
            "range": "± 192",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 21230,
            "range": "± 160",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 21453,
            "range": "± 88",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 21770,
            "range": "± 58",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 21879,
            "range": "± 47",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 39,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 85,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 219,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 489,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 4,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 9,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 17,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3279,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 10888,
            "range": "± 92",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 40006,
            "range": "± 725",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 138932,
            "range": "± 294",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 683099,
            "range": "± 4037",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3468007,
            "range": "± 11317",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 281527,
            "range": "± 266",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 8329043,
            "range": "± 28269",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 32900070,
            "range": "± 97867",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 15007,
            "range": "± 34",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 21053670,
            "range": "± 1021922",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 210541959,
            "range": "± 7976615",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3734311,
            "range": "± 7095",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 241985,
            "range": "± 80537",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 218543,
            "range": "± 513",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 367917,
            "range": "± 1002",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 1940620,
            "range": "± 7737",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 5270460,
            "range": "± 47707",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 144139,
            "range": "± 581",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 141062,
            "range": "± 541",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 257808,
            "range": "± 798",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 261608,
            "range": "± 826",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 606773,
            "range": "± 1312",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 606174,
            "range": "± 5485",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 1981696,
            "range": "± 3602",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 1995123,
            "range": "± 6784",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 1679456,
            "range": "± 18963",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 1673898,
            "range": "± 6645",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 1804554,
            "range": "± 17206",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 1812603,
            "range": "± 7791",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 2154411,
            "range": "± 19283",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 2166047,
            "range": "± 6786",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 3502578,
            "range": "± 8646",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 3519295,
            "range": "± 20775",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 7498664,
            "range": "± 198262",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 7136612,
            "range": "± 145188",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 7544161,
            "range": "± 573765",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 8749089,
            "range": "± 118912",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 9214039,
            "range": "± 575537",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 9176996,
            "range": "± 137746",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 10824567,
            "range": "± 131774",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 10898211,
            "range": "± 135930",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 356776,
            "range": "± 1145",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 354426,
            "range": "± 910",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 349267,
            "range": "± 1438",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 354993,
            "range": "± 1168",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 354734,
            "range": "± 1426",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 353733,
            "range": "± 3464",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 355288,
            "range": "± 2360",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 355594,
            "range": "± 1294",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 1905504,
            "range": "± 10777",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 1924766,
            "range": "± 12175",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 1921392,
            "range": "± 28243",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 1908867,
            "range": "± 36745",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 1924234,
            "range": "± 16393",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 1931925,
            "range": "± 12452",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 1912158,
            "range": "± 38576",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 1929594,
            "range": "± 18485",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 6284503,
            "range": "± 175054",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 6445073,
            "range": "± 158305",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 6503219,
            "range": "± 139387",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 6167876,
            "range": "± 221576",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 6526412,
            "range": "± 101250",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 6449436,
            "range": "± 332516",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 5435883,
            "range": "± 199356",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 5475046,
            "range": "± 96983",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "c7963cdd164aaeb1783070f3f1fff0136af968b2",
          "message": "✨ feat(reranker): cross-encoder Stage-2 — vague R@5 46% → 64%, moderate 28% → 68%\n\nAdds python/tardigrade_hooks/reranker.py::CrossEncoderReranker, a Stage-2\ntext reranker that runs over the engine's top-K candidates when memo text\nis available. Default model: cross-encoder/ms-marco-MiniLM-L-6-v2 (22M\nparams, MiniLM arch arXiv:2002.10957, trained on MS MARCO arXiv:1611.09268,\nwrapped via sentence-transformers arXiv:1908.10084).\n\nWhy this works where PRF didn't: the cross-encoder lets every query token\nattend to every document token jointly — strictly more expressive than\nthe bi-encoder dot product. PRF tried to perturb the query indirectly;\nthe cross-encoder does the right thing directly with a tiny dedicated\nmodel.\n\nEmpirical (RTX 3070 Ti, Qwen3-0.6B, 100-cell corpus, 230 queries):\n\n| mode              | specific | moderate    | vague       | p95   |\n|-------------------|----------|-------------|-------------|-------|\n| baseline (none)   | 100%     | 28%         | 46%         | 67ms  |\n| centered          | 100%     | 59% (+31pp) | 50% (+4pp)  | 58ms  |\n| none + rerank     | 100%     | 57% (+29pp) | 62% (+16pp) | 77ms  |\n| centered + rerank | 100%     | 68% (+40pp) | 64% (+18pp) | 86ms  |\n\nStacking is additive — mean-centering improves the candidate set the\nreranker scores from. The cross-encoder gets the best of both: better\ncandidates AND stronger pairwise scoring.\n\nAPI:\n  from tardigrade_hooks.reranker import CrossEncoderReranker\n  reranker = CrossEncoderReranker()\n  ordered = reranker.rerank(\n      query_text=question,\n      candidates=engine.mem_read_tokens(query_tokens, k=10, owner=1),\n      get_text=lambda h: text_lookup[int(h.cell_id)],\n  )\n\nBench harness integration:\n- TDB_BENCH_RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2 in the\n  Tardigrade adapter enables Stage-2 reranking transparently.\n- docs/experiments/vague_queries/bench_vague.py grew --rerank flag.\n\nCaveat: MS MARCO is short web passages, not first-person diary text.\nFine-tuning the reranker on agent-memory data would likely give another\n5–10pp. Tracked as future work.\n\nTests: +5 Python (test_reranker.py). Full suite green: 300 Rust + 279\nPython = 579 total.\n\nExternal references added to docs/refs/external-references.md:\n- MiniLM (arXiv:2002.10957) in B1\n- Sentence-BERT/sentence-transformers (arXiv:1908.10084) in B1\n- MS MARCO (arXiv:1611.09268) in B1\n- Pinecone two-stage retrieval pattern in B1\n- Cross-encoder reranker in C1 implementation table\n- Mean-centering + Latent PRF rows added to C1 (algorithms implemented)",
          "timestamp": "2026-05-02T22:56:21Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/c7963cdd164aaeb1783070f3f1fff0136af968b2"
        },
        "date": 1778483197672,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 311,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 566,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1099,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2190,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4327,
            "range": "± 62",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 111,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 203,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 384,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 787,
            "range": "± 14",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1520,
            "range": "± 33",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 755,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1469,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2946,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 212578,
            "range": "± 14260",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 21053,
            "range": "± 94",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 20517,
            "range": "± 46",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 20849,
            "range": "± 36",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 20599,
            "range": "± 48",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 20907,
            "range": "± 33",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 21122,
            "range": "± 60",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 21386,
            "range": "± 74",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 39,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 85,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 219,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 489,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 4,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 9,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 17,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3270,
            "range": "± 55",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 10877,
            "range": "± 22",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 41279,
            "range": "± 157",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 137807,
            "range": "± 560",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 680223,
            "range": "± 4481",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3496298,
            "range": "± 19168",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 282603,
            "range": "± 171",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 8320870,
            "range": "± 54922",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 32916657,
            "range": "± 161945",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 15428,
            "range": "± 52",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 20519677,
            "range": "± 914456",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 211122698,
            "range": "± 7324834",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3703773,
            "range": "± 10840",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 242031,
            "range": "± 96571",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 214067,
            "range": "± 703",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 368711,
            "range": "± 721",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 1941215,
            "range": "± 17260",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 5519090,
            "range": "± 158019",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 147492,
            "range": "± 614",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 145731,
            "range": "± 2924",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 256694,
            "range": "± 4045",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 260730,
            "range": "± 1229",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 593585,
            "range": "± 6255",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 598446,
            "range": "± 2418",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 1945394,
            "range": "± 7217",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 1957463,
            "range": "± 64005",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 1711002,
            "range": "± 9948",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 1706523,
            "range": "± 14173",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 1819745,
            "range": "± 65476",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 1817889,
            "range": "± 18701",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 2171524,
            "range": "± 15152",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 2171228,
            "range": "± 18756",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 3527797,
            "range": "± 17573",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 3540653,
            "range": "± 14335",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 7258781,
            "range": "± 243943",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 7240908,
            "range": "± 205889",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 7398076,
            "range": "± 205627",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 7346917,
            "range": "± 281871",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 7894225,
            "range": "± 258914",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 7836552,
            "range": "± 287227",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 9302156,
            "range": "± 408619",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 9443449,
            "range": "± 419206",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 352244,
            "range": "± 1788",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 352040,
            "range": "± 1435",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 353068,
            "range": "± 5808",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 355224,
            "range": "± 1156",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 351522,
            "range": "± 1487",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 352157,
            "range": "± 1631",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 349894,
            "range": "± 1288",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 351994,
            "range": "± 1192",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 1926426,
            "range": "± 23916",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 1911223,
            "range": "± 29082",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 1928731,
            "range": "± 47607",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 1924128,
            "range": "± 28583",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 1932389,
            "range": "± 29730",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 1933071,
            "range": "± 11829",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 1940127,
            "range": "± 23567",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 1971038,
            "range": "± 109862",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 6619515,
            "range": "± 106148",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 6279503,
            "range": "± 142015",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 6675086,
            "range": "± 108257",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 6362921,
            "range": "± 245092",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 6741612,
            "range": "± 547628",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 6714187,
            "range": "± 137771",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 6965896,
            "range": "± 385563",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 6218299,
            "range": "± 635981",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "88623fcf4337adfb03e4487f8c679c341469a76a",
          "message": "✨ feat(chat): tardigrade chat CLI — a real product you can pick up and use\n\nCloses the 5 consumer-facing gaps between \"engine you can read about\" and \"product you can actually use and test\":\n\n1. **Real engine wired up** (not the random-hash stub). The persistent backend stores into a real `tardigrade_db.Engine` via `TardigradeClient` + the multi-owner shared-engine pattern landed in v0.2.0. Memory IDs are real pack IDs.\n2. **Persistence survives restart.** Engine lives at `~/.tardigrade/chat/engine` by default. Cross-process smoke verified: session 1 stores, exits, session 2 reopens with `--backend persistent` → memories are present.\n3. **Latency is sub-ms and visible.** Each chat turn prints `recalled N memories in X ms` inline. Real numbers from the smoke run: 0.36–2.48 ms.\n4. **Multi-persona subjectivity.** Each persona maps to a TardigradeDB owner id. `--persona NAME` selects, `/switch NAME` changes mid-session, `/personas` lists. Memories don't cross persona boundaries (engine-enforced via owner scoping).\n5. **Cross-session continuity.** A `last_persona.txt` pointer is written on every turn. Re-running `tardigrade chat` with no flags auto-resumes the last persona used.\n\nArchitecture (Strategy + Command patterns):\n\n- `python/tardigrade_chat/session.py` — `MemoryChatSession`, the consumer-facing per-persona surface with the slash-command primitives. Pure-Python; no model loading.\n- `python/tardigrade_chat/backend.py` — `ChatBackend` ABC + two built-ins: `InMemoryBackend` (deterministic, in-process, for tests) and `PersistentBackend` (real engine + echo responses, for the persistence demo). `QwenChatBackend` for full real-model is reserved as the `qwen` subcommand option, lazy-imported only when selected.\n- `python/tardigrade_chat/repl.py` — `Repl` class (Command pattern). Slash-command dispatch on `self._commands`. A `drive(lines)` helper lets tests run the REPL against a string buffer instead of a TTY.\n- `python/tardigrade_cli/chat_cmd.py` — new `Subcommand` wiring it into the existing `tardigrade` CLI. Three backend choices: persistent (default), memory (tests), qwen (real LLM, lazy import).\n\n18 ATs (8 session + 10 REPL), all CPU-only, all clippy/fmt/doc/typos clean across the workspace. End-to-end smoke verified by actually running `tardigrade chat` in two separate processes and watching memories persist across.\n\nSlash commands: `/memories /forget <text> /personas /switch <name> /stats /exit /help`.\n\nReal Qwen3 integration via the existing `tardigrade_hooks.HuggingFaceKVHook` + `KnowledgePackStore` (which already work in `examples/agent_memory.py`) is reserved as the `qwen` backend. That path is phase 2 of this product: the persistent backend already exercises the architecture end-to-end and gives the user something to pick up and try in this commit.",
          "timestamp": "2026-05-17T18:29:23Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/88623fcf4337adfb03e4487f8c679c341469a76a"
        },
        "date": 1779089205067,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 302,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 567,
            "range": "± 23",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1100,
            "range": "± 39",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2170,
            "range": "± 8",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4333,
            "range": "± 11",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 113,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 204,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 391,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 796,
            "range": "± 29",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1519,
            "range": "± 21",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 758,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1475,
            "range": "± 27",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2952,
            "range": "± 8",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 223773,
            "range": "± 18828",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 20622,
            "range": "± 373",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 19911,
            "range": "± 86",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 20253,
            "range": "± 87",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 20040,
            "range": "± 92",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 20469,
            "range": "± 237",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 20573,
            "range": "± 69",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 20828,
            "range": "± 152",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 39,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 85,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 220,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 489,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 4,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 9,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 17,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3280,
            "range": "± 10",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 10916,
            "range": "± 33",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 41439,
            "range": "± 1241",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 138102,
            "range": "± 349",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 679336,
            "range": "± 6867",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3476486,
            "range": "± 99476",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 282286,
            "range": "± 451",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 6184132,
            "range": "± 4256",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 32822915,
            "range": "± 662723",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 15070,
            "range": "± 57",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 21546927,
            "range": "± 1824239",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 222910161,
            "range": "± 11877790",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3562057,
            "range": "± 28690",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 264175,
            "range": "± 71454",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 210600,
            "range": "± 2273",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 908221,
            "range": "± 9045",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 8812888,
            "range": "± 30829",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 14579563,
            "range": "± 590961",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 787921,
            "range": "± 4522",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 787768,
            "range": "± 10813",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 896601,
            "range": "± 2028",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 896903,
            "range": "± 1813",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1225659,
            "range": "± 7201",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1230546,
            "range": "± 3584",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 2539488,
            "range": "± 4804",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 2557184,
            "range": "± 10265",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 8647616,
            "range": "± 22651",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 8626984,
            "range": "± 21071",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 8759534,
            "range": "± 23350",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 8810472,
            "range": "± 59216",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 9075220,
            "range": "± 52943",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 9045305,
            "range": "± 73444",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 10522236,
            "range": "± 142553",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 10785637,
            "range": "± 205791",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 28097915,
            "range": "± 964811",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 28495262,
            "range": "± 675669",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 26376720,
            "range": "± 850988",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 27159400,
            "range": "± 816218",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 28431979,
            "range": "± 827559",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 28365376,
            "range": "± 657897",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 30642261,
            "range": "± 813070",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 30714704,
            "range": "± 184851",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 891547,
            "range": "± 6131",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 887759,
            "range": "± 1207",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 886789,
            "range": "± 2105",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 889763,
            "range": "± 3854",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 889137,
            "range": "± 3666",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 889582,
            "range": "± 2091",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 890416,
            "range": "± 15260",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 889728,
            "range": "± 6407",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 8885696,
            "range": "± 124389",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 9192555,
            "range": "± 147615",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 9487021,
            "range": "± 304030",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 9077200,
            "range": "± 165283",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8997203,
            "range": "± 260464",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8930215,
            "range": "± 194080",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 9466968,
            "range": "± 155412",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 9042563,
            "range": "± 227776",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 15952209,
            "range": "± 328091",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 15876449,
            "range": "± 854476",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 16297537,
            "range": "± 172109",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 15258608,
            "range": "± 901907",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 15019481,
            "range": "± 626822",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 14753746,
            "range": "± 540085",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 16154403,
            "range": "± 462914",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 15896416,
            "range": "± 469460",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "a10b30f6d112fe1c1ac26d911c4a8beedf2f473d",
          "message": "🔖 release: v0.7.7\n\nPatch release adding CalibrationResult.best_score() — a tiny accessor\nthat closes a silent foot-gun. The previous pattern\nresult.scores[result.best_layer] returned the wrong strategy's entry\nwhenever multi-strategy calibration enumerated more than one\n(strategy, layer) candidate. Coincidence kept it working on Qwen3;\nhybrid-model setups (recurrentgemma) would have silently misreported\nrecall. best_score() does the (best_strategy, best_layer) lookup\nexplicitly.\n\nSession ride-alongs (none change consumer behaviour):\n- vLLM connector bridge module (_vllm_bridge.py) isolates vLLM\n  internal-API touches behind one Anti-Corruption Layer.\n- docs/experiments/2026-05-23-vllm-recall-divergence.md: forensic\n  writeup of why the vLLM KV Connector path cannot do content-\n  addressed recall (RoPE applied pre-cache; saved K carries the fact's\n  positional encoding). Path A: semantic memory routes through the\n  prefix client.\n- just test-py / just test-gpu recipes codify the per-file process\n  isolation pattern for heavy-GPU tests (only OS process boundary\n  fully releases VRAM).",
          "timestamp": "2026-05-23T18:42:09Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/a10b30f6d112fe1c1ac26d911c4a8beedf2f473d"
        },
        "date": 1779695256897,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 275,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 522,
            "range": "± 13",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1043,
            "range": "± 26",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2040,
            "range": "± 49",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4069,
            "range": "± 99",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 107,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 203,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 385,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 782,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1511,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 723,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1424,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2822,
            "range": "± 10",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 557612,
            "range": "± 45066",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 17908,
            "range": "± 55",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 17799,
            "range": "± 45",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 18034,
            "range": "± 33",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 17893,
            "range": "± 62",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 18160,
            "range": "± 93",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 17884,
            "range": "± 24",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 18119,
            "range": "± 26",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 37,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 83,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 208,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 447,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 5,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 10,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 16,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3368,
            "range": "± 8",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 11291,
            "range": "± 29",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 42020,
            "range": "± 103",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 149030,
            "range": "± 384",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 697840,
            "range": "± 3400",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3242447,
            "range": "± 8022",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 294610,
            "range": "± 1354",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 8429300,
            "range": "± 25378",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 33131005,
            "range": "± 23774",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14439,
            "range": "± 65",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 27438477,
            "range": "± 957947",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 280514251,
            "range": "± 10781663",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3003043,
            "range": "± 3995",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 556749,
            "range": "± 101712",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 191783,
            "range": "± 443",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 869280,
            "range": "± 1189",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 8400013,
            "range": "± 13709",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 13458274,
            "range": "± 42255",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 793699,
            "range": "± 1456",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 793033,
            "range": "± 1094",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 917164,
            "range": "± 1928",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 918064,
            "range": "± 1324",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1288700,
            "range": "± 3934",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1295714,
            "range": "± 7556",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 2764196,
            "range": "± 6855",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 2791335,
            "range": "± 4415",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 8412825,
            "range": "± 23602",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 8334817,
            "range": "± 18534",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 8434875,
            "range": "± 22371",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 8473074,
            "range": "± 18977",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 8840541,
            "range": "± 15620",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 8835891,
            "range": "± 12997",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 10325192,
            "range": "± 37406",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 10341873,
            "range": "± 36992",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 23776589,
            "range": "± 115949",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 23479036,
            "range": "± 374099",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 23828392,
            "range": "± 77596",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 24033938,
            "range": "± 332472",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 24203507,
            "range": "± 74460",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 24513085,
            "range": "± 105711",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 25655584,
            "range": "± 91053",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 25650386,
            "range": "± 93193",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 910560,
            "range": "± 4560",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 911373,
            "range": "± 1710",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 912831,
            "range": "± 1715",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 912134,
            "range": "± 2803",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 915216,
            "range": "± 5429",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 914718,
            "range": "± 1333",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 912925,
            "range": "± 2087",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 913375,
            "range": "± 2293",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 8433959,
            "range": "± 47328",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 8453779,
            "range": "± 24078",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 8462291,
            "range": "± 13056",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 8457079,
            "range": "± 12502",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8464179,
            "range": "± 18436",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8481312,
            "range": "± 24282",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 8488919,
            "range": "± 57345",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 8472624,
            "range": "± 15102",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 12911550,
            "range": "± 33524",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 12911988,
            "range": "± 70948",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 12867671,
            "range": "± 102639",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 12945250,
            "range": "± 122638",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 12985767,
            "range": "± 53358",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 12922608,
            "range": "± 47169",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 12865298,
            "range": "± 49121",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 12975513,
            "range": "± 46543",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1780305004625,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 289,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 557,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1057,
            "range": "± 14",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2072,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4140,
            "range": "± 16",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 111,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 201,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 388,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 783,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1518,
            "range": "± 28",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 730,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1452,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2858,
            "range": "± 12",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 492089,
            "range": "± 63913",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 21733,
            "range": "± 61",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 21030,
            "range": "± 289",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 21298,
            "range": "± 60",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 21121,
            "range": "± 187",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 21487,
            "range": "± 55",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 21722,
            "range": "± 333",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 21889,
            "range": "± 68",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 39,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 85,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 219,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 489,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 4,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 9,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 17,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3386,
            "range": "± 14",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 11390,
            "range": "± 30",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 42843,
            "range": "± 155",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 139023,
            "range": "± 548",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 676486,
            "range": "± 9371",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3557199,
            "range": "± 137320",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 283998,
            "range": "± 1990",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 8488715,
            "range": "± 45233",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 33331592,
            "range": "± 449772",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14867,
            "range": "± 75",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 21379782,
            "range": "± 1301481",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 216227858,
            "range": "± 10466987",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3487166,
            "range": "± 9217",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 467570,
            "range": "± 89176",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 220861,
            "range": "± 1660",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 918258,
            "range": "± 6707",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 9204280,
            "range": "± 272648",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 15218308,
            "range": "± 293533",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 835842,
            "range": "± 6000",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 822904,
            "range": "± 1119",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 965421,
            "range": "± 1406",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 965459,
            "range": "± 1126",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1388838,
            "range": "± 9724",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1393301,
            "range": "± 8884",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 3080633,
            "range": "± 18476",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 3099014,
            "range": "± 71840",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 8676811,
            "range": "± 39264",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 8814391,
            "range": "± 128300",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 9049797,
            "range": "± 189353",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 8990470,
            "range": "± 146868",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 9487636,
            "range": "± 118935",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 9608559,
            "range": "± 224446",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 11209284,
            "range": "± 160974",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 11276246,
            "range": "± 172023",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 27364102,
            "range": "± 466519",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 26623016,
            "range": "± 607559",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 27293974,
            "range": "± 407245",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 27139727,
            "range": "± 306243",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 27891612,
            "range": "± 288004",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 27959565,
            "range": "± 379852",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 29747278,
            "range": "± 1341399",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 30577784,
            "range": "± 422943",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 963527,
            "range": "± 1101",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 959608,
            "range": "± 5446",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 962828,
            "range": "± 1623",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 960922,
            "range": "± 17510",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 965853,
            "range": "± 6871",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 962111,
            "range": "± 1550",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 964335,
            "range": "± 2075",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 963896,
            "range": "± 13125",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 9222442,
            "range": "± 199122",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 9084614,
            "range": "± 155956",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 9112254,
            "range": "± 118404",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 8961906,
            "range": "± 164357",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8917553,
            "range": "± 79885",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8931214,
            "range": "± 67659",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 9089735,
            "range": "± 155282",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 8955954,
            "range": "± 278874",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 15649533,
            "range": "± 394251",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 15237866,
            "range": "± 606133",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 16305291,
            "range": "± 602917",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 15669443,
            "range": "± 448230",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 15560557,
            "range": "± 428136",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 15367875,
            "range": "± 286666",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 16252813,
            "range": "± 463644",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 15553940,
            "range": "± 581313",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1780908214190,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 284,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 537,
            "range": "± 12",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1055,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2073,
            "range": "± 11",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4132,
            "range": "± 9",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 100,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 185,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 348,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 707,
            "range": "± 15",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1359,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 714,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1399,
            "range": "± 32",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2773,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 499341,
            "range": "± 70385",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 18403,
            "range": "± 243",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 18312,
            "range": "± 412",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 18815,
            "range": "± 82",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 18408,
            "range": "± 170",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 18913,
            "range": "± 814",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 18474,
            "range": "± 81",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 18921,
            "range": "± 95",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 37,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 83,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 206,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 447,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 5,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 10,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 16,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3403,
            "range": "± 20",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 11338,
            "range": "± 126",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 43342,
            "range": "± 166",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 149526,
            "range": "± 2802",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 697186,
            "range": "± 3538",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3234323,
            "range": "± 78032",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 295753,
            "range": "± 680",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 6558816,
            "range": "± 75068",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 34055009,
            "range": "± 209044",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14363,
            "range": "± 126",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 30146803,
            "range": "± 1898858",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 310187894,
            "range": "± 12669899",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3052929,
            "range": "± 3263",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 500139,
            "range": "± 4856342",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 196217,
            "range": "± 3132",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 872357,
            "range": "± 1370",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 8635280,
            "range": "± 293140",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 14789188,
            "range": "± 320152",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 796292,
            "range": "± 16857",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 795690,
            "range": "± 1834",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 920802,
            "range": "± 35182",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 921689,
            "range": "± 3050",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1298510,
            "range": "± 9925",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1302556,
            "range": "± 21487",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 2797796,
            "range": "± 123277",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 2823809,
            "range": "± 30582",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 8539978,
            "range": "± 210255",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 8775289,
            "range": "± 183887",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 8731687,
            "range": "± 268843",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 9011841,
            "range": "± 369110",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 9196249,
            "range": "± 340728",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 9148334,
            "range": "± 108151",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 10721618,
            "range": "± 269464",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 10743686,
            "range": "± 188337",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 26602404,
            "range": "± 275456",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 26490736,
            "range": "± 311044",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 26762434,
            "range": "± 319240",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 26828449,
            "range": "± 257317",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 27619010,
            "range": "± 313241",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 26868536,
            "range": "± 483647",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 27894929,
            "range": "± 807063",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 27876807,
            "range": "± 848456",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 915557,
            "range": "± 11689",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 915687,
            "range": "± 6558",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 915995,
            "range": "± 2778",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 916092,
            "range": "± 23382",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 916720,
            "range": "± 15904",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 916034,
            "range": "± 17881",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 917099,
            "range": "± 1857",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 918290,
            "range": "± 5358",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 8499899,
            "range": "± 62364",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 8517517,
            "range": "± 68541",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 8488594,
            "range": "± 197349",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 8446485,
            "range": "± 166697",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8496317,
            "range": "± 82245",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8528411,
            "range": "± 42561",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 8515274,
            "range": "± 203411",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 8497515,
            "range": "± 142175",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 13533457,
            "range": "± 472075",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 13550487,
            "range": "± 434792",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 13215192,
            "range": "± 350116",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 13240376,
            "range": "± 432489",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 14461639,
            "range": "± 356563",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 14646789,
            "range": "± 236670",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 14630881,
            "range": "± 402601",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 13917420,
            "range": "± 713554",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1781517429752,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 269,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 509,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1019,
            "range": "± 23",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 1980,
            "range": "± 11",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 3949,
            "range": "± 20",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 106,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 203,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 385,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 776,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1503,
            "range": "± 17",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 710,
            "range": "± 11",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1400,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2755,
            "range": "± 19",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 476383,
            "range": "± 62817",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 18195,
            "range": "± 50",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 17994,
            "range": "± 82",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 18215,
            "range": "± 84",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 18023,
            "range": "± 69",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 18312,
            "range": "± 95",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 18293,
            "range": "± 105",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 18433,
            "range": "± 339",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 37,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 84,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 208,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 447,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 5,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 10,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 16,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3344,
            "range": "± 11",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 11606,
            "range": "± 47",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 43046,
            "range": "± 690",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 148447,
            "range": "± 687",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 695168,
            "range": "± 2178",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3302041,
            "range": "± 46895",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 296126,
            "range": "± 2845",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 6626784,
            "range": "± 31743",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 34165429,
            "range": "± 184710",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14330,
            "range": "± 55",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 30237545,
            "range": "± 3139282",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 294868190,
            "range": "± 12045917",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 2992991,
            "range": "± 4924",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 454595,
            "range": "± 4940448",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 193717,
            "range": "± 478",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 871774,
            "range": "± 3121",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 8622090,
            "range": "± 122129",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 14357340,
            "range": "± 239396",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 793434,
            "range": "± 1572",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 793193,
            "range": "± 18555",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 917790,
            "range": "± 2091",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 916981,
            "range": "± 2510",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1290236,
            "range": "± 6641",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1291373,
            "range": "± 11724",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 2773976,
            "range": "± 126321",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 2789446,
            "range": "± 19875",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 8317902,
            "range": "± 71906",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 8355097,
            "range": "± 66718",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 8509178,
            "range": "± 92257",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 8463100,
            "range": "± 100260",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 8905380,
            "range": "± 131435",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 8850014,
            "range": "± 241946",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 10557133,
            "range": "± 385415",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 10339861,
            "range": "± 77563",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 25089591,
            "range": "± 455315",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 26088185,
            "range": "± 354015",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 25452870,
            "range": "± 382752",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 25417449,
            "range": "± 468119",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 26526411,
            "range": "± 445021",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 26241868,
            "range": "± 512059",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 28076497,
            "range": "± 941320",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 27765683,
            "range": "± 451384",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 911293,
            "range": "± 6837",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 911961,
            "range": "± 1832",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 912545,
            "range": "± 2314",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 912730,
            "range": "± 1609",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 912616,
            "range": "± 14316",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 913226,
            "range": "± 2967",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 913536,
            "range": "± 2707",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 913103,
            "range": "± 4950",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 8529779,
            "range": "± 174910",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 8473207,
            "range": "± 46888",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 8498501,
            "range": "± 40156",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 8455229,
            "range": "± 53024",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8478228,
            "range": "± 39338",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8515116,
            "range": "± 107708",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 8482550,
            "range": "± 62957",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 8495054,
            "range": "± 143139",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 13446744,
            "range": "± 255373",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 13389028,
            "range": "± 278602",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 13495461,
            "range": "± 242892",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 13663704,
            "range": "± 696851",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 13597253,
            "range": "± 270208",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 14156541,
            "range": "± 442273",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 14093323,
            "range": "± 469683",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 13965738,
            "range": "± 336442",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1782121509651,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 289,
            "range": "± 17",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 543,
            "range": "± 8",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1055,
            "range": "± 18",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2076,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4141,
            "range": "± 17",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 111,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 201,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 385,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 782,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1523,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 729,
            "range": "± 17",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1421,
            "range": "± 23",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2857,
            "range": "± 30",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 496927,
            "range": "± 89618",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 21765,
            "range": "± 131",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 21031,
            "range": "± 118",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 21336,
            "range": "± 171",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 21211,
            "range": "± 167",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 21575,
            "range": "± 52",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 21774,
            "range": "± 54",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 21867,
            "range": "± 201",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 39,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 85,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 219,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 489,
            "range": "± 14",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 4,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 9,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 17,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3111,
            "range": "± 9",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 10303,
            "range": "± 23",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 38306,
            "range": "± 540",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 138550,
            "range": "± 3640",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 683361,
            "range": "± 5046",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3685456,
            "range": "± 131244",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 282495,
            "range": "± 350",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 6357407,
            "range": "± 35333",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 33484690,
            "range": "± 336093",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14961,
            "range": "± 312",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 20577560,
            "range": "± 1333777",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 211416187,
            "range": "± 11569550",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3525298,
            "range": "± 49587",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 458087,
            "range": "± 95527",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 221423,
            "range": "± 652",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 917833,
            "range": "± 16855",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 9266963,
            "range": "± 203636",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 16417382,
            "range": "± 1347984",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 825197,
            "range": "± 32113",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 824938,
            "range": "± 5466",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 968063,
            "range": "± 64757",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 968280,
            "range": "± 6710",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1401969,
            "range": "± 38896",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1402901,
            "range": "± 4007",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 3120324,
            "range": "± 28160",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 3135075,
            "range": "± 12179",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 9110573,
            "range": "± 175805",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 9092206,
            "range": "± 245587",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 9275479,
            "range": "± 183128",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 9317760,
            "range": "± 230639",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 9680063,
            "range": "± 112159",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 9747364,
            "range": "± 115949",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 11816304,
            "range": "± 126237",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 11777267,
            "range": "± 193055",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 27935285,
            "range": "± 309922",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 28440148,
            "range": "± 253982",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 28531903,
            "range": "± 1283777",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 28991381,
            "range": "± 208129",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 29310838,
            "range": "± 317688",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 29460437,
            "range": "± 225773",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 31207837,
            "range": "± 237770",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 31285939,
            "range": "± 241299",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 962721,
            "range": "± 1759",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 963842,
            "range": "± 1874",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 961549,
            "range": "± 2032",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 963362,
            "range": "± 14556",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 963837,
            "range": "± 2269",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 962176,
            "range": "± 18564",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 963435,
            "range": "± 1557",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 965656,
            "range": "± 2020",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 9240252,
            "range": "± 122558",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 9026797,
            "range": "± 178644",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 8962215,
            "range": "± 162472",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 9000955,
            "range": "± 99790",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8949945,
            "range": "± 101453",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8918071,
            "range": "± 68658",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 8913020,
            "range": "± 89983",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 8939974,
            "range": "± 91907",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 14431204,
            "range": "± 426582",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 14495489,
            "range": "± 318016",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 14508813,
            "range": "± 337382",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 14746349,
            "range": "± 486976",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 14738052,
            "range": "± 315109",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 15049407,
            "range": "± 356149",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 14542809,
            "range": "± 422094",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 14611918,
            "range": "± 376815",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1782722919355,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 289,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 545,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1054,
            "range": "± 26",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2072,
            "range": "± 21",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4142,
            "range": "± 41",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 111,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 202,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 390,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 789,
            "range": "± 10",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1518,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 730,
            "range": "± 24",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1421,
            "range": "± 10",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2888,
            "range": "± 18",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 500496,
            "range": "± 88418",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 21541,
            "range": "± 78",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 20984,
            "range": "± 237",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 21283,
            "range": "± 59",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 21087,
            "range": "± 127",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 21463,
            "range": "± 46",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 21696,
            "range": "± 80",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 21757,
            "range": "± 70",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 39,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 85,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 219,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 489,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 4,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 9,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 17,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3106,
            "range": "± 10",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 10291,
            "range": "± 178",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 38704,
            "range": "± 150",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 139625,
            "range": "± 741",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 678150,
            "range": "± 11303",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3464315,
            "range": "± 76360",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 282131,
            "range": "± 426",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 8360776,
            "range": "± 21204",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 32755408,
            "range": "± 220338",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14957,
            "range": "± 23",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 20513325,
            "range": "± 1077373",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 210477930,
            "range": "± 9903798",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3529777,
            "range": "± 8548",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 466857,
            "range": "± 80420",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 220190,
            "range": "± 522",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 916957,
            "range": "± 6382",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 8795842,
            "range": "± 28631",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 14506079,
            "range": "± 289410",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 825280,
            "range": "± 2788",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 824216,
            "range": "± 6806",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 968539,
            "range": "± 37728",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 967884,
            "range": "± 1425",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1400134,
            "range": "± 14173",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1401258,
            "range": "± 22463",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 3100035,
            "range": "± 91590",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 3114763,
            "range": "± 33519",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 8666130,
            "range": "± 21920",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 8717846,
            "range": "± 178871",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 8894120,
            "range": "± 41786",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 8861661,
            "range": "± 114986",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 9327880,
            "range": "± 74083",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 9268957,
            "range": "± 30680",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 11032012,
            "range": "± 34026",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 11083933,
            "range": "± 37004",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 25752451,
            "range": "± 198273",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 25887510,
            "range": "± 509457",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 25839730,
            "range": "± 378428",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 26085550,
            "range": "± 720138",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 26387247,
            "range": "± 253572",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 26626136,
            "range": "± 523005",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 28336756,
            "range": "± 210399",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 28589851,
            "range": "± 791368",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 962855,
            "range": "± 10044",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 961762,
            "range": "± 2355",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 962734,
            "range": "± 1645",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 962463,
            "range": "± 13246",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 962242,
            "range": "± 1164",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 963087,
            "range": "± 2345",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 965896,
            "range": "± 9438",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 966400,
            "range": "± 2226",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 8881535,
            "range": "± 62923",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 8905501,
            "range": "± 23075",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 8943839,
            "range": "± 223475",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 8880378,
            "range": "± 22480",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8839382,
            "range": "± 63114",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8885908,
            "range": "± 28158",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 8890327,
            "range": "± 130659",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 8932660,
            "range": "± 42563",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 13856267,
            "range": "± 343797",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 14005398,
            "range": "± 590530",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 13943358,
            "range": "± 438052",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 13972830,
            "range": "± 246744",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 14048598,
            "range": "± 123520",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 14105666,
            "range": "± 257435",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 14289123,
            "range": "± 310605",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 14173084,
            "range": "± 291785",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1783324062974,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 267,
            "range": "± 11",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 507,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1015,
            "range": "± 51",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 1975,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 3945,
            "range": "± 25",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 99,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 184,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 347,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 703,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1369,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 692,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1357,
            "range": "± 13",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2679,
            "range": "± 22",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 483901,
            "range": "± 64603",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 20096,
            "range": "± 511",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 19817,
            "range": "± 87",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 19811,
            "range": "± 110",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 19701,
            "range": "± 327",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 20089,
            "range": "± 694",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 19974,
            "range": "± 38",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 20083,
            "range": "± 2796",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 37,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 84,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 207,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 447,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 5,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 10,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 16,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3335,
            "range": "± 8",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 11333,
            "range": "± 102",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 42473,
            "range": "± 304",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 148157,
            "range": "± 508",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 700587,
            "range": "± 23533",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3284262,
            "range": "± 24405",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 295950,
            "range": "± 14402",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 6603827,
            "range": "± 197154",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 33792259,
            "range": "± 70936",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14456,
            "range": "± 36",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 31190983,
            "range": "± 1904656",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 312817745,
            "range": "± 15974523",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3327169,
            "range": "± 23157",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 499554,
            "range": "± 4923000",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 210248,
            "range": "± 2389",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 888900,
            "range": "± 14373",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 8420013,
            "range": "± 35368",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 13873076,
            "range": "± 300377",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 800180,
            "range": "± 10414",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 800388,
            "range": "± 12121",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 934665,
            "range": "± 17237",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 933817,
            "range": "± 7238",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1333843,
            "range": "± 34400",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1346695,
            "range": "± 24758",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 2905613,
            "range": "± 26927",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 2923209,
            "range": "± 9695",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 8323986,
            "range": "± 32101",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 8346558,
            "range": "± 40934",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 8458418,
            "range": "± 273638",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 8508291,
            "range": "± 56549",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 8867794,
            "range": "± 54660",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 8913899,
            "range": "± 245637",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 10517145,
            "range": "± 49552",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 10534561,
            "range": "± 24695",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 24922553,
            "range": "± 646096",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 24569150,
            "range": "± 814124",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 24788406,
            "range": "± 407874",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 25266157,
            "range": "± 324462",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 25605563,
            "range": "± 415479",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 25375684,
            "range": "± 350279",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 27362527,
            "range": "± 588040",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 27441058,
            "range": "± 452687",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 928854,
            "range": "± 2173",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 928923,
            "range": "± 6832",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 930191,
            "range": "± 2020",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 927843,
            "range": "± 2467",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 931840,
            "range": "± 4826",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 932829,
            "range": "± 13272",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 930244,
            "range": "± 16114",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 929950,
            "range": "± 1579",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 8506942,
            "range": "± 31673",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 8507769,
            "range": "± 34799",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 8461269,
            "range": "± 28890",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 8495950,
            "range": "± 333084",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8454612,
            "range": "± 32866",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8506737,
            "range": "± 30484",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 8504764,
            "range": "± 64306",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 8489825,
            "range": "± 299499",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 13162268,
            "range": "± 196235",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 13209822,
            "range": "± 253206",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 13425960,
            "range": "± 548773",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 13420187,
            "range": "± 289905",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 13390979,
            "range": "± 378520",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 13432130,
            "range": "± 452269",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 13428106,
            "range": "± 280262",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 13553976,
            "range": "± 356576",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1783925659594,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 237,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 449,
            "range": "± 8",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 902,
            "range": "± 9",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 1777,
            "range": "± 22",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 3526,
            "range": "± 48",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 78,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 146,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 286,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 583,
            "range": "± 20",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1116,
            "range": "± 11",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 593,
            "range": "± 15",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1183,
            "range": "± 19",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2361,
            "range": "± 40",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 390834,
            "range": "± 3678597",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 9263,
            "range": "± 154",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 9025,
            "range": "± 120",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 9262,
            "range": "± 306",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 9071,
            "range": "± 84",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 8972,
            "range": "± 242",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 9188,
            "range": "± 101",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 9438,
            "range": "± 306",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 18,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 45,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 105,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 251,
            "range": "± 8",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 4,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 5,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 9,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 18,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 2797,
            "range": "± 50",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 9281,
            "range": "± 144",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 35006,
            "range": "± 1266",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 116762,
            "range": "± 2545",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 554167,
            "range": "± 5956",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 2619462,
            "range": "± 56937",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 182194,
            "range": "± 3746",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 3925548,
            "range": "± 12841",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 19085040,
            "range": "± 67265",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 10791,
            "range": "± 395",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 38687163,
            "range": "± 77100989",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 376106926,
            "range": "± 114122033",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 1558187,
            "range": "± 29349",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 461521,
            "range": "± 2011727",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 95204,
            "range": "± 2514",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 441302,
            "range": "± 6682",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 5017960,
            "range": "± 87681",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 8289570,
            "range": "± 240016",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 409090,
            "range": "± 9095",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 408888,
            "range": "± 6411",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 486238,
            "range": "± 5658",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 485659,
            "range": "± 15435",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 702636,
            "range": "± 15815",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 710191,
            "range": "± 19013",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 1594835,
            "range": "± 29747",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 1572904,
            "range": "± 22455",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 4982838,
            "range": "± 181222",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 5060613,
            "range": "± 178199",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 5130801,
            "range": "± 88510",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 5080121,
            "range": "± 91420",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 5395556,
            "range": "± 167991",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 5365090,
            "range": "± 108366",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 6191885,
            "range": "± 109056",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 6273445,
            "range": "± 103989",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 14768969,
            "range": "± 286847",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 14417804,
            "range": "± 292006",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 14520230,
            "range": "± 557012",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 14684627,
            "range": "± 302043",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 15027983,
            "range": "± 289257",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 15112637,
            "range": "± 275123",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 15833390,
            "range": "± 314062",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 15898342,
            "range": "± 521374",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 483750,
            "range": "± 17767",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 477684,
            "range": "± 5777",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 477528,
            "range": "± 3128",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 478083,
            "range": "± 4350",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 479138,
            "range": "± 11357",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 480491,
            "range": "± 7806",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 478489,
            "range": "± 11508",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 482505,
            "range": "± 4216",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 5098755,
            "range": "± 87080",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 4997615,
            "range": "± 94672",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 5063740,
            "range": "± 77977",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 5065702,
            "range": "± 118162",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 5033612,
            "range": "± 77669",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 5053955,
            "range": "± 93103",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 5072305,
            "range": "± 83652",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 5026837,
            "range": "± 85639",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 7867494,
            "range": "± 123226",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 7892099,
            "range": "± 133545",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 7879762,
            "range": "± 116171",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 8048998,
            "range": "± 263677",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 7947716,
            "range": "± 144319",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 7993114,
            "range": "± 129315",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 7993972,
            "range": "± 164029",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 8031252,
            "range": "± 146607",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1784530271824,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 283,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 535,
            "range": "± 10",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1057,
            "range": "± 22",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2063,
            "range": "± 45",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4174,
            "range": "± 57",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 99,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 184,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 347,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 703,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1369,
            "range": "± 9",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 716,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1399,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2790,
            "range": "± 12",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 527718,
            "range": "± 49506",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 20044,
            "range": "± 195",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 20041,
            "range": "± 121",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 20306,
            "range": "± 169",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 20031,
            "range": "± 231",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 20391,
            "range": "± 195",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 20160,
            "range": "± 153",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 20240,
            "range": "± 372",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 37,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 83,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 206,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 447,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 5,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 10,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 16,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3380,
            "range": "± 31",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 11348,
            "range": "± 55",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 43344,
            "range": "± 871",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 150580,
            "range": "± 831",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 700251,
            "range": "± 3936",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3240503,
            "range": "± 23316",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 295188,
            "range": "± 4091",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 8376822,
            "range": "± 7984",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 33183762,
            "range": "± 58461",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14286,
            "range": "± 1294",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 26595145,
            "range": "± 857763",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 271860493,
            "range": "± 5965454",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3411522,
            "range": "± 17579",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 514340,
            "range": "± 72584",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 213833,
            "range": "± 3034",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 891582,
            "range": "± 17316",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 8425038,
            "range": "± 100417",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 13044741,
            "range": "± 357190",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 800277,
            "range": "± 9178",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 800034,
            "range": "± 10593",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 933048,
            "range": "± 10652",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 934439,
            "range": "± 13897",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1337301,
            "range": "± 26278",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1345096,
            "range": "± 4793",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 2941247,
            "range": "± 9200",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 2958319,
            "range": "± 9779",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 8368591,
            "range": "± 51916",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 8371770,
            "range": "± 23237",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 8514818,
            "range": "± 32043",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 8463042,
            "range": "± 32065",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 8873370,
            "range": "± 15824",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 8837754,
            "range": "± 15225",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 10487684,
            "range": "± 32955",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 10500686,
            "range": "± 36042",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 23785397,
            "range": "± 298616",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 23645667,
            "range": "± 338176",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 23833371,
            "range": "± 308632",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 23690891,
            "range": "± 400386",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 24210506,
            "range": "± 258192",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 24283760,
            "range": "± 302233",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 26042538,
            "range": "± 472027",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 25882043,
            "range": "± 364025",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 930751,
            "range": "± 10558",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 930854,
            "range": "± 11645",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 930270,
            "range": "± 10582",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 930930,
            "range": "± 1782",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 933148,
            "range": "± 12208",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 932952,
            "range": "± 1260",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 931620,
            "range": "± 3291",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 933045,
            "range": "± 15235",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 8459681,
            "range": "± 324503",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 8458772,
            "range": "± 34714",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 8465636,
            "range": "± 32507",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 8511250,
            "range": "± 85791",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8449716,
            "range": "± 92485",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8448596,
            "range": "± 59832",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 8479870,
            "range": "± 98869",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 8476203,
            "range": "± 131453",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 12787834,
            "range": "± 226338",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 12907036,
            "range": "± 222909",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 12793940,
            "range": "± 153027",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 12918490,
            "range": "± 199940",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 12969687,
            "range": "± 291205",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 12985298,
            "range": "± 324978",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 12886057,
            "range": "± 215999",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 12914063,
            "range": "± 195985",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1785135830999,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 280,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 534,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1059,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2073,
            "range": "± 8",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4186,
            "range": "± 78",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 99,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 185,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 347,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 706,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1358,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 714,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1404,
            "range": "± 10",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2813,
            "range": "± 26",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 517352,
            "range": "± 110763",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 20015,
            "range": "± 48",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 20134,
            "range": "± 86",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 20413,
            "range": "± 59",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 20275,
            "range": "± 98",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 20491,
            "range": "± 44",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 20304,
            "range": "± 109",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 20599,
            "range": "± 78",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 37,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 83,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 207,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 447,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 5,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 10,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 16,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3375,
            "range": "± 10",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 11333,
            "range": "± 40",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 43473,
            "range": "± 190",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 151532,
            "range": "± 1608",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 700186,
            "range": "± 3613",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3265061,
            "range": "± 10339",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 294565,
            "range": "± 954",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 6548969,
            "range": "± 6015",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 33402441,
            "range": "± 92769",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14264,
            "range": "± 837",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 30057617,
            "range": "± 3192607",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 311678607,
            "range": "± 14114096",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3423289,
            "range": "± 11981",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 500269,
            "range": "± 4906244",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 215090,
            "range": "± 452",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 892780,
            "range": "± 939",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 8481801,
            "range": "± 47573",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 13569605,
            "range": "± 313112",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 803426,
            "range": "± 2326",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 804053,
            "range": "± 1116",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 943091,
            "range": "± 1961",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 938523,
            "range": "± 1767",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1344294,
            "range": "± 4407",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1349694,
            "range": "± 17085",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 2951493,
            "range": "± 22460",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 2970445,
            "range": "± 6615",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 8380739,
            "range": "± 23153",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 8392821,
            "range": "± 45404",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 8529049,
            "range": "± 33275",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 8527873,
            "range": "± 34442",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 8925902,
            "range": "± 32738",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 8906344,
            "range": "± 47014",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 10547251,
            "range": "± 65142",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 10557453,
            "range": "± 71468",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 24140120,
            "range": "± 475296",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 24312801,
            "range": "± 494067",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 24217718,
            "range": "± 435648",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 24533872,
            "range": "± 451604",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 24861971,
            "range": "± 596518",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 25261830,
            "range": "± 512772",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 26669741,
            "range": "± 590748",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 26685026,
            "range": "± 435515",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 934474,
            "range": "± 1486",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 933527,
            "range": "± 1999",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 934099,
            "range": "± 3608",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 932444,
            "range": "± 1425",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 933940,
            "range": "± 1766",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 933558,
            "range": "± 2075",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 934788,
            "range": "± 1942",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 935673,
            "range": "± 2580",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 8531459,
            "range": "± 23001",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 8465425,
            "range": "± 33410",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 8475205,
            "range": "± 50456",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 8471031,
            "range": "± 71285",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8518713,
            "range": "± 36779",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8537637,
            "range": "± 33347",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 8528905,
            "range": "± 20166",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 8523348,
            "range": "± 25604",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 13015250,
            "range": "± 249523",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 13048470,
            "range": "± 329277",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 13046781,
            "range": "± 250213",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 13344529,
            "range": "± 705680",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 13025357,
            "range": "± 341779",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 13161753,
            "range": "± 343937",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 13102583,
            "range": "± 345018",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 13103962,
            "range": "± 280605",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1785740285080,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 281,
            "range": "± 10",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 534,
            "range": "± 17",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1058,
            "range": "± 41",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2073,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4140,
            "range": "± 49",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 99,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 184,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 347,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 704,
            "range": "± 20",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1358,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 713,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1399,
            "range": "± 20",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2773,
            "range": "± 18",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 479346,
            "range": "± 66963",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 20468,
            "range": "± 73",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 20257,
            "range": "± 234",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 20733,
            "range": "± 129",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 20071,
            "range": "± 100",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 20379,
            "range": "± 36",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 20621,
            "range": "± 66",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 20562,
            "range": "± 126",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 37,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 83,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 208,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 447,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 5,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 10,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 16,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3473,
            "range": "± 21",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 11446,
            "range": "± 113",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 43783,
            "range": "± 224",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 150544,
            "range": "± 396",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 700427,
            "range": "± 3206",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3325850,
            "range": "± 31685",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 295686,
            "range": "± 3754",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 8448484,
            "range": "± 44457",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 33795339,
            "range": "± 115081",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14322,
            "range": "± 71",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 29934245,
            "range": "± 2794471",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 292079479,
            "range": "± 10342185",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3448437,
            "range": "± 91230",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 488380,
            "range": "± 4900875",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 214000,
            "range": "± 695",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 894367,
            "range": "± 3432",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 9079356,
            "range": "± 252715",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 14820483,
            "range": "± 268141",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 802776,
            "range": "± 2027",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 803385,
            "range": "± 1742",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 938562,
            "range": "± 2587",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 939565,
            "range": "± 2013",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1345289,
            "range": "± 25623",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1346345,
            "range": "± 21107",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 2946258,
            "range": "± 74956",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 2967819,
            "range": "± 8608",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 8740818,
            "range": "± 159427",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 8398547,
            "range": "± 240017",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 8524097,
            "range": "± 243258",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 8504171,
            "range": "± 187471",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 8966340,
            "range": "± 32649",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 8893872,
            "range": "± 36284",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 10851748,
            "range": "± 248675",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 11138637,
            "range": "± 302689",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 27138143,
            "range": "± 253831",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 26738382,
            "range": "± 236472",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 27162426,
            "range": "± 574777",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 27192584,
            "range": "± 280735",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 27442333,
            "range": "± 241192",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 28398131,
            "range": "± 599048",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 29441098,
            "range": "± 377662",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 30072716,
            "range": "± 280960",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 933413,
            "range": "± 1909",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 932116,
            "range": "± 2280",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 933257,
            "range": "± 2920",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 932976,
            "range": "± 2044",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 934968,
            "range": "± 1681",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 934316,
            "range": "± 2536",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 934444,
            "range": "± 6474",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 933874,
            "range": "± 2028",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 8990560,
            "range": "± 122533",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 8826804,
            "range": "± 90718",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 8898674,
            "range": "± 126500",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 8959122,
            "range": "± 104669",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8904750,
            "range": "± 164027",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8856093,
            "range": "± 102991",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 8875118,
            "range": "± 101718",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 9135344,
            "range": "± 123661",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 14980132,
            "range": "± 153574",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 14848221,
            "range": "± 258471",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 15056416,
            "range": "± 248249",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 14828691,
            "range": "± 169179",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 14188271,
            "range": "± 382415",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 14959038,
            "range": "± 382538",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 15220181,
            "range": "± 232043",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 15450982,
            "range": "± 270214",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1786338824882,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 267,
            "range": "± 9",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 508,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1014,
            "range": "± 33",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 1978,
            "range": "± 22",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 3942,
            "range": "± 64",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 99,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 185,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 350,
            "range": "± 22",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 708,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1366,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 698,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1360,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2683,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 834966,
            "range": "± 140924",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 20060,
            "range": "± 53",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 19950,
            "range": "± 203",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 20198,
            "range": "± 948",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 20024,
            "range": "± 476",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 20258,
            "range": "± 252",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 20087,
            "range": "± 59",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 20333,
            "range": "± 475",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 37,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 84,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 207,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 447,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 5,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 10,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 16,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3334,
            "range": "± 9",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 11166,
            "range": "± 26",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 42775,
            "range": "± 161",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 147156,
            "range": "± 2632",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 701411,
            "range": "± 3047",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3227755,
            "range": "± 8157",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 294310,
            "range": "± 464",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 8380190,
            "range": "± 18610",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 33194171,
            "range": "± 82344",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14316,
            "range": "± 60",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 38589338,
            "range": "± 13653532",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 635289201,
            "range": "± 126696078",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3398058,
            "range": "± 5842",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 836993,
            "range": "± 5902095",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 213461,
            "range": "± 1180",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 890288,
            "range": "± 1843",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 8487332,
            "range": "± 29271",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 13725171,
            "range": "± 229981",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 803095,
            "range": "± 1370",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 802919,
            "range": "± 1073",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 939369,
            "range": "± 24927",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 938764,
            "range": "± 3534",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1344055,
            "range": "± 67391",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1351155,
            "range": "± 8156",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 2949281,
            "range": "± 14014",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 2973039,
            "range": "± 9372",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 8353520,
            "range": "± 15347",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 8440457,
            "range": "± 19271",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 8488092,
            "range": "± 21964",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 8533753,
            "range": "± 298959",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 8889128,
            "range": "± 41159",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 8894520,
            "range": "± 26165",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 10531355,
            "range": "± 26687",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 10546826,
            "range": "± 30179",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 24001802,
            "range": "± 670377",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 24251663,
            "range": "± 424056",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 24048176,
            "range": "± 300642",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 24285293,
            "range": "± 333395",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 24778177,
            "range": "± 300084",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 25246414,
            "range": "± 492507",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 26734047,
            "range": "± 329906",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 26562335,
            "range": "± 410231",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 931723,
            "range": "± 1890",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 931481,
            "range": "± 1289",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 932971,
            "range": "± 1843",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 932997,
            "range": "± 1905",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 935444,
            "range": "± 2201",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 935139,
            "range": "± 1614",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 934541,
            "range": "± 2876",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 933321,
            "range": "± 1330",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 8496701,
            "range": "± 66748",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 8527366,
            "range": "± 27795",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 8508197,
            "range": "± 19492",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 8492348,
            "range": "± 20276",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8460877,
            "range": "± 42457",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8515079,
            "range": "± 59502",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 8514603,
            "range": "± 75057",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 8506475,
            "range": "± 22434",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 12921903,
            "range": "± 155405",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 12837266,
            "range": "± 222091",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 12939263,
            "range": "± 202210",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 13057697,
            "range": "± 279090",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 13064656,
            "range": "± 244159",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 13181584,
            "range": "± 251961",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 13095154,
            "range": "± 278653",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 13101135,
            "range": "± 230560",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1787545633057,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 310,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 597,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1194,
            "range": "± 19",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2330,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4643,
            "range": "± 24",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 102,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 187,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 362,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 743,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1426,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 785,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1549,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 3128,
            "range": "± 11",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 518040,
            "range": "± 69499",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 9704,
            "range": "± 46",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 9340,
            "range": "± 24",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 9577,
            "range": "± 20",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 9373,
            "range": "± 24",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 9668,
            "range": "± 23",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 9640,
            "range": "± 43",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 9947,
            "range": "± 88",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 43,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 88,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 235,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 532,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 5,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 7,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 14,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 27,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3476,
            "range": "± 8",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 11187,
            "range": "± 44",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 43436,
            "range": "± 439",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 144938,
            "range": "± 485",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 726727,
            "range": "± 3179",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3489527,
            "range": "± 55943",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 269859,
            "range": "± 243",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 5908827,
            "range": "± 18801",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 29041981,
            "range": "± 119798",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14367,
            "range": "± 76",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 21086470,
            "range": "± 1167016",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 214034553,
            "range": "± 10302876",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 1525180,
            "range": "± 7964",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 499520,
            "range": "± 78007",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 104049,
            "range": "± 840",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 737604,
            "range": "± 1605",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 8198390,
            "range": "± 143696",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 14505771,
            "range": "± 209892",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 696792,
            "range": "± 1669",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 694756,
            "range": "± 2753",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 768827,
            "range": "± 3207",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 768060,
            "range": "± 8156",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 984524,
            "range": "± 5490",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 989067,
            "range": "± 4235",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 1861606,
            "range": "± 13100",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 1870189,
            "range": "± 13328",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 8024192,
            "range": "± 107680",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 8152018,
            "range": "± 150277",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 8181691,
            "range": "± 101088",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 8105640,
            "range": "± 122540",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 8360327,
            "range": "± 123873",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 8342814,
            "range": "± 172352",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 9236042,
            "range": "± 102254",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 9352295,
            "range": "± 173932",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 25257460,
            "range": "± 315794",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 25517058,
            "range": "± 388635",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 25243875,
            "range": "± 259096",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 25385161,
            "range": "± 262646",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 25706823,
            "range": "± 247738",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 25802653,
            "range": "± 480615",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 26473888,
            "range": "± 290165",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 26613867,
            "range": "± 298818",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 766149,
            "range": "± 4830",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 766320,
            "range": "± 3655",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 764220,
            "range": "± 1914",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 764294,
            "range": "± 2716",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 765670,
            "range": "± 3669",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 765217,
            "range": "± 19082",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 764636,
            "range": "± 3143",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 766560,
            "range": "± 1575",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 8083588,
            "range": "± 113444",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 8204798,
            "range": "± 118566",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 8056381,
            "range": "± 123704",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 8156530,
            "range": "± 129612",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8079635,
            "range": "± 126182",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8193536,
            "range": "± 119783",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 8228836,
            "range": "± 117984",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 8179010,
            "range": "± 143493",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 14038551,
            "range": "± 239764",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 13560762,
            "range": "± 226354",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 13759709,
            "range": "± 2009008",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 13759792,
            "range": "± 204368",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 13844680,
            "range": "± 262650",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 15115192,
            "range": "± 296172",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 14186121,
            "range": "± 266182",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 14201030,
            "range": "± 309688",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1788170453371,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 280,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 534,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1055,
            "range": "± 31",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2073,
            "range": "± 15",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4189,
            "range": "± 10",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 98,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 184,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 347,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 701,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1358,
            "range": "± 31",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 712,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1399,
            "range": "± 69",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2782,
            "range": "± 9",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 549814,
            "range": "± 57129",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 19560,
            "range": "± 112",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 19438,
            "range": "± 143",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 19616,
            "range": "± 37",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 19444,
            "range": "± 63",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 19730,
            "range": "± 50",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 19589,
            "range": "± 126",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 19692,
            "range": "± 40",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 37,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 83,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 208,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 447,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 6,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 10,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 16,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3380,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 11393,
            "range": "± 36",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 43427,
            "range": "± 375",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 151492,
            "range": "± 277",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 699969,
            "range": "± 3174",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3267049,
            "range": "± 11146",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 295263,
            "range": "± 1535",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 8409650,
            "range": "± 10937",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 33434031,
            "range": "± 42454",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14403,
            "range": "± 74",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 27077619,
            "range": "± 1151794",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 277589127,
            "range": "± 7712949",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3293673,
            "range": "± 7289",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 543502,
            "range": "± 89221",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 207135,
            "range": "± 4044",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 882075,
            "range": "± 2443",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 8412130,
            "range": "± 66921",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 13369779,
            "range": "± 371941",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 794382,
            "range": "± 6839",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 793972,
            "range": "± 865",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 924675,
            "range": "± 1078",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 924985,
            "range": "± 1375",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1322284,
            "range": "± 24112",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1324894,
            "range": "± 45841",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 2895272,
            "range": "± 15545",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 2907302,
            "range": "± 9612",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 8291013,
            "range": "± 195393",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 8275324,
            "range": "± 188988",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 8471247,
            "range": "± 170514",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 8429907,
            "range": "± 26148",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 8826348,
            "range": "± 28256",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 8816860,
            "range": "± 21358",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 10414952,
            "range": "± 41089",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 10438308,
            "range": "± 24530",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 24235262,
            "range": "± 536290",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 23829578,
            "range": "± 292458",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 24121364,
            "range": "± 631153",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 24506479,
            "range": "± 403915",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 24543987,
            "range": "± 373590",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 25800016,
            "range": "± 574541",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 26124903,
            "range": "± 383539",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 26605056,
            "range": "± 664521",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 921724,
            "range": "± 1559",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 919817,
            "range": "± 3289",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 921118,
            "range": "± 1482",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 922952,
            "range": "± 17369",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 921066,
            "range": "± 1953",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 921469,
            "range": "± 2000",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 920807,
            "range": "± 1661",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 921310,
            "range": "± 14440",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 8405458,
            "range": "± 51681",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 8424693,
            "range": "± 18318",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 8478581,
            "range": "± 20900",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 8422029,
            "range": "± 27015",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8453545,
            "range": "± 39577",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8416843,
            "range": "± 24146",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 8445298,
            "range": "± 25888",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 8418790,
            "range": "± 16899",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 12787016,
            "range": "± 227075",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 12908951,
            "range": "± 221502",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 12904857,
            "range": "± 217250",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 13144260,
            "range": "± 228331",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 13104010,
            "range": "± 243114",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 12998669,
            "range": "± 258929",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 13032943,
            "range": "± 248883",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 13054148,
            "range": "± 300342",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1788770141634,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 281,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 536,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1055,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2076,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4184,
            "range": "± 10",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 99,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 184,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 348,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 705,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1442,
            "range": "± 10",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 715,
            "range": "± 14",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1401,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2810,
            "range": "± 13",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 496698,
            "range": "± 58140",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 19689,
            "range": "± 96",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 19399,
            "range": "± 145",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 19643,
            "range": "± 130",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 19439,
            "range": "± 74",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 19718,
            "range": "± 52",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 19663,
            "range": "± 65",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 19933,
            "range": "± 664",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 37,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 83,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 208,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 447,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 5,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 10,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 16,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3397,
            "range": "± 19",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 11381,
            "range": "± 37",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 43292,
            "range": "± 245",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 151768,
            "range": "± 1903",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 707191,
            "range": "± 5987",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3311330,
            "range": "± 40317",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 297105,
            "range": "± 1949",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 8560940,
            "range": "± 54032",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 33781117,
            "range": "± 195316",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14426,
            "range": "± 421",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 29533173,
            "range": "± 4299669",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 292551271,
            "range": "± 11490159",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3288684,
            "range": "± 5332",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 577969,
            "range": "± 92624",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 207893,
            "range": "± 476",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 880498,
            "range": "± 1115",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 8462523,
            "range": "± 202368",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 14327240,
            "range": "± 555234",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 795518,
            "range": "± 2652",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 794275,
            "range": "± 1453",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 925386,
            "range": "± 9625",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 928043,
            "range": "± 4710",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1320703,
            "range": "± 8255",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1323885,
            "range": "± 7183",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 2898012,
            "range": "± 9703",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 2925345,
            "range": "± 63722",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 8272822,
            "range": "± 24301",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 8315328,
            "range": "± 58252",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 8413103,
            "range": "± 30524",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 8402314,
            "range": "± 22891",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 8835734,
            "range": "± 35870",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 8822453,
            "range": "± 56736",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 10449997,
            "range": "± 45233",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 10463649,
            "range": "± 246695",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 25207086,
            "range": "± 443525",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 24996639,
            "range": "± 476243",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 24956929,
            "range": "± 369689",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 25283110,
            "range": "± 538758",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 25660128,
            "range": "± 446158",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 25999413,
            "range": "± 428088",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 27498694,
            "range": "± 507431",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 27964083,
            "range": "± 452086",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 921203,
            "range": "± 1566",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 920697,
            "range": "± 1902",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 920240,
            "range": "± 9173",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 919397,
            "range": "± 2504",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 920641,
            "range": "± 2430",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 920725,
            "range": "± 1607",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 923552,
            "range": "± 6190",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 921986,
            "range": "± 2498",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 8449641,
            "range": "± 47546",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 8447418,
            "range": "± 49714",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 8428988,
            "range": "± 150854",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 8427955,
            "range": "± 46005",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8428784,
            "range": "± 44859",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8472955,
            "range": "± 92072",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 8486826,
            "range": "± 56859",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 8445673,
            "range": "± 32980",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 13466013,
            "range": "± 386870",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 13359963,
            "range": "± 356314",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 13508038,
            "range": "± 368959",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 13724999,
            "range": "± 436222",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 13587631,
            "range": "± 370432",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 13742738,
            "range": "± 416010",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 13895973,
            "range": "± 473894",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 13840237,
            "range": "± 397147",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1789377201745,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 280,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 532,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1053,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2072,
            "range": "± 8",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4191,
            "range": "± 10",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 99,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 184,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 348,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 712,
            "range": "± 8",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1360,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 714,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1401,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2771,
            "range": "± 67",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 541423,
            "range": "± 81618",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 19653,
            "range": "± 125",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 19304,
            "range": "± 49",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 19733,
            "range": "± 159",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 19532,
            "range": "± 749",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 19766,
            "range": "± 198",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 20260,
            "range": "± 117",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 20063,
            "range": "± 101",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 37,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 83,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 208,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 447,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 5,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 10,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 16,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3392,
            "range": "± 27",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 11314,
            "range": "± 49",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 43595,
            "range": "± 290",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 151765,
            "range": "± 325",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 707816,
            "range": "± 3528",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3270622,
            "range": "± 11388",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 294464,
            "range": "± 447",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 6570553,
            "range": "± 41112",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 33683646,
            "range": "± 114265",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14826,
            "range": "± 79",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 32311195,
            "range": "± 2466905",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 332275967,
            "range": "± 15244896",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3283880,
            "range": "± 4383",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 552723,
            "range": "± 4926348",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 209037,
            "range": "± 2019",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 879400,
            "range": "± 10198",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 8478714,
            "range": "± 123540",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 14060839,
            "range": "± 455051",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 792908,
            "range": "± 11605",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 793032,
            "range": "± 12622",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 925260,
            "range": "± 15274",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 925423,
            "range": "± 15382",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1320304,
            "range": "± 110913",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1322083,
            "range": "± 19869",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 2883982,
            "range": "± 11242",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 2904067,
            "range": "± 21287",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 8579418,
            "range": "± 244995",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 8370655,
            "range": "± 112253",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 8506002,
            "range": "± 126914",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 8841941,
            "range": "± 369315",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 9016091,
            "range": "± 181506",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 9216091,
            "range": "± 230650",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 11135354,
            "range": "± 327547",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 11162283,
            "range": "± 290841",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 26892591,
            "range": "± 899205",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 26965412,
            "range": "± 314615",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 27195961,
            "range": "± 796584",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 26896198,
            "range": "± 351753",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 26619741,
            "range": "± 986218",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 26688465,
            "range": "± 670036",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 28960834,
            "range": "± 647127",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 27527435,
            "range": "± 713355",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 919134,
            "range": "± 1569",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 919107,
            "range": "± 3710",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 919647,
            "range": "± 10702",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 917391,
            "range": "± 6958",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 921018,
            "range": "± 10551",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 917764,
            "range": "± 9199",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 919891,
            "range": "± 13300",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 919775,
            "range": "± 2445",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 8379532,
            "range": "± 31452",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 8419549,
            "range": "± 29551",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 8423757,
            "range": "± 31064",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 8371151,
            "range": "± 147015",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8363571,
            "range": "± 299671",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8386860,
            "range": "± 190197",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 8411303,
            "range": "± 30830",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 8419397,
            "range": "± 30928",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 13265684,
            "range": "± 726522",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 13808529,
            "range": "± 691125",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 13141788,
            "range": "± 516050",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 13534383,
            "range": "± 575047",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 12977398,
            "range": "± 362462",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 13073026,
            "range": "± 279731",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 13938228,
            "range": "± 743365",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 13183260,
            "range": "± 424294",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1790589785044,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 281,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 535,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1054,
            "range": "± 18",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 2073,
            "range": "± 27",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 4187,
            "range": "± 29",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 99,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 184,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 348,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 708,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1359,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 714,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1400,
            "range": "± 9",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2773,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 508416,
            "range": "± 55075",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 19579,
            "range": "± 60",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 19276,
            "range": "± 105",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 19510,
            "range": "± 395",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 19490,
            "range": "± 48",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 19599,
            "range": "± 52",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 19570,
            "range": "± 100",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 19811,
            "range": "± 43",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 37,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 83,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 208,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 447,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 5,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 9,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 17,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3358,
            "range": "± 12",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 11091,
            "range": "± 75",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 42715,
            "range": "± 144",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 148982,
            "range": "± 497",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 697008,
            "range": "± 3833",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3348279,
            "range": "± 66735",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 295447,
            "range": "± 183",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 8523790,
            "range": "± 22362",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 33702052,
            "range": "± 248223",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14420,
            "range": "± 35",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 22409788,
            "range": "± 1143065",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 228467382,
            "range": "± 7714601",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3269314,
            "range": "± 17178",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 492506,
            "range": "± 72651",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 205495,
            "range": "± 3276",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 877235,
            "range": "± 1464",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 8590224,
            "range": "± 208853",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 14667612,
            "range": "± 267143",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 792269,
            "range": "± 3662",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 792711,
            "range": "± 1860",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 921597,
            "range": "± 1697",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 923152,
            "range": "± 17984",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1311999,
            "range": "± 10767",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1316248,
            "range": "± 4475",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 2865054,
            "range": "± 11496",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 2887881,
            "range": "± 11906",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 8373715,
            "range": "± 134367",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 8390797,
            "range": "± 139100",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 8510594,
            "range": "± 147393",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 8483028,
            "range": "± 93446",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 8916441,
            "range": "± 150387",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 9093717,
            "range": "± 187329",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 10590660,
            "range": "± 148000",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 10530525,
            "range": "± 192892",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 25906825,
            "range": "± 483110",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 25822859,
            "range": "± 481701",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 26258766,
            "range": "± 464563",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 26211020,
            "range": "± 362375",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 26449094,
            "range": "± 363169",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 26216623,
            "range": "± 367043",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 28263182,
            "range": "± 383607",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 28302824,
            "range": "± 468232",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 917387,
            "range": "± 2633",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 916452,
            "range": "± 9722",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 916318,
            "range": "± 9963",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 916725,
            "range": "± 1892",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 917769,
            "range": "± 1696",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 917716,
            "range": "± 1868",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 919089,
            "range": "± 8658",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 918052,
            "range": "± 1445",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 8569875,
            "range": "± 135615",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 8507367,
            "range": "± 132601",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 8653215,
            "range": "± 208860",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 8655442,
            "range": "± 155349",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8459741,
            "range": "± 96057",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8496025,
            "range": "± 109656",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 8697938,
            "range": "± 170400",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 8591115,
            "range": "± 289672",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 14279744,
            "range": "± 294247",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 14231916,
            "range": "± 349969",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 14646340,
            "range": "± 354321",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 14349383,
            "range": "± 337301",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 14477810,
            "range": "± 695009",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 14655061,
            "range": "± 294459",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 14603507,
            "range": "± 209871",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 14638632,
            "range": "± 323002",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1791196877654,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 262,
            "range": "± 19",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 499,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 998,
            "range": "± 19",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 1941,
            "range": "± 13",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 3865,
            "range": "± 23",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 106,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 204,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 385,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 780,
            "range": "± 30",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1508,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 698,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1374,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2753,
            "range": "± 156",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 493025,
            "range": "± 67896",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 19641,
            "range": "± 89",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 19446,
            "range": "± 52",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 19709,
            "range": "± 63",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 19516,
            "range": "± 133",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 19783,
            "range": "± 45",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 19692,
            "range": "± 84",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 19849,
            "range": "± 160",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 37,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 83,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 208,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 447,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 5,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 7,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 10,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 18,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3309,
            "range": "± 10",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 11009,
            "range": "± 27",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 42865,
            "range": "± 256",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 151424,
            "range": "± 640",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 709644,
            "range": "± 14469",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3248745,
            "range": "± 19906",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 284469,
            "range": "± 4812",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 6287865,
            "range": "± 8831",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 32242926,
            "range": "± 119287",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14326,
            "range": "± 27",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 21513774,
            "range": "± 1130583",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 221034072,
            "range": "± 6654501",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3277607,
            "range": "± 15180",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 487553,
            "range": "± 72450",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 208187,
            "range": "± 668",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 889046,
            "range": "± 63925",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 8489614,
            "range": "± 49003",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 13552720,
            "range": "± 231757",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 800990,
            "range": "± 3606",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 800586,
            "range": "± 3640",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 932301,
            "range": "± 1909",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 932158,
            "range": "± 16484",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1323294,
            "range": "± 18215",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1329198,
            "range": "± 5594",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 2897740,
            "range": "± 13137",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 2912072,
            "range": "± 9331",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 8602263,
            "range": "± 126217",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 8369326,
            "range": "± 22077",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 8464530,
            "range": "± 52014",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 8471171,
            "range": "± 27296",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 8874140,
            "range": "± 44830",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 8953320,
            "range": "± 67354",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 10480463,
            "range": "± 44153",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 10564145,
            "range": "± 109190",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 25558885,
            "range": "± 759953",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 25384970,
            "range": "± 655560",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 25373334,
            "range": "± 598364",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 24196440,
            "range": "± 448118",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 24629630,
            "range": "± 573139",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 25185845,
            "range": "± 447340",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 28310206,
            "range": "± 892386",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 26684449,
            "range": "± 559046",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 928838,
            "range": "± 3538",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 925451,
            "range": "± 1787",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 927356,
            "range": "± 2633",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 925099,
            "range": "± 2013",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 925824,
            "range": "± 1876",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 927056,
            "range": "± 2407",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 926533,
            "range": "± 2972",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 927916,
            "range": "± 2130",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 8519832,
            "range": "± 240934",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 8512770,
            "range": "± 96368",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 8646309,
            "range": "± 145720",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 8523868,
            "range": "± 119845",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8520177,
            "range": "± 98881",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8601664,
            "range": "± 117522",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 8589465,
            "range": "± 116228",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 8525151,
            "range": "± 81759",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 12883533,
            "range": "± 244275",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 13349442,
            "range": "± 468376",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 13204622,
            "range": "± 334884",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 13439346,
            "range": "± 378497",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 14531538,
            "range": "± 477000",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 13626647,
            "range": "± 409563",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 13631788,
            "range": "± 517398",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 13123606,
            "range": "± 477751",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1792400903445,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 261,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 495,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 1012,
            "range": "± 14",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 1933,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 3861,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 99,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 184,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 347,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 703,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1359,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 677,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1333,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2640,
            "range": "± 12",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 533305,
            "range": "± 193533",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 19547,
            "range": "± 47",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 19378,
            "range": "± 40",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 19575,
            "range": "± 58",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 19356,
            "range": "± 68",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 19788,
            "range": "± 77",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 19481,
            "range": "± 62",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 19712,
            "range": "± 58",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 37,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 85,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 207,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 447,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 5,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 6,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 10,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 16,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 3310,
            "range": "± 22",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 11004,
            "range": "± 61",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 42793,
            "range": "± 319",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 150382,
            "range": "± 660",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 710052,
            "range": "± 4591",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 3253149,
            "range": "± 36093",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 286231,
            "range": "± 2097",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 8078944,
            "range": "± 15318",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 32063642,
            "range": "± 94537",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 14497,
            "range": "± 47",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 23460053,
            "range": "± 2243208",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 267197980,
            "range": "± 11533635",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3254908,
            "range": "± 7807",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 554134,
            "range": "± 105059",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 206192,
            "range": "± 602",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 885444,
            "range": "± 2551",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 8488049,
            "range": "± 21057",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 14449584,
            "range": "± 151455",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 800573,
            "range": "± 1423",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 800542,
            "range": "± 1406",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 930899,
            "range": "± 1398",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 932433,
            "range": "± 1013",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1327903,
            "range": "± 4000",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1330002,
            "range": "± 5805",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 2903613,
            "range": "± 8522",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 2916830,
            "range": "± 6713",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 8398880,
            "range": "± 31774",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 8402706,
            "range": "± 41627",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 8455123,
            "range": "± 26148",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 8486936,
            "range": "± 29639",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 8868986,
            "range": "± 27498",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 8855187,
            "range": "± 14825",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 10468241,
            "range": "± 35624",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 10474760,
            "range": "± 38424",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 24306016,
            "range": "± 509286",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 24147567,
            "range": "± 339703",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 24764398,
            "range": "± 702430",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 24924159,
            "range": "± 724789",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 26496503,
            "range": "± 395937",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 25297384,
            "range": "± 449390",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 27884141,
            "range": "± 435657",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 26426225,
            "range": "± 416799",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 926594,
            "range": "± 2043",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 927396,
            "range": "± 1582",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 926659,
            "range": "± 1906",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 926602,
            "range": "± 1635",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 927442,
            "range": "± 1985",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 929905,
            "range": "± 2192",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 927512,
            "range": "± 2720",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 927652,
            "range": "± 2442",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 8560889,
            "range": "± 44887",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 8538185,
            "range": "± 39873",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 8483114,
            "range": "± 26627",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 8525445,
            "range": "± 15013",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 8498900,
            "range": "± 85820",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 8514951,
            "range": "± 52984",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 8516589,
            "range": "± 38096",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 8501098,
            "range": "± 17322",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 12945968,
            "range": "± 280459",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 12832689,
            "range": "± 298588",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 12914958,
            "range": "± 243931",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 13187370,
            "range": "± 404944",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 12971298,
            "range": "± 292991",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 13467571,
            "range": "± 464981",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 13005620,
            "range": "± 181073",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 13161274,
            "range": "± 282504",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1794827777748,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 215,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 403,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 809,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 1576,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 3128,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 70,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 133,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 265,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 549,
            "range": "± 38",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1033,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 526,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1061,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2118,
            "range": "± 9",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 559177,
            "range": "± 80295",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 7255,
            "range": "± 85",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 7115,
            "range": "± 17",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 7288,
            "range": "± 21",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 7154,
            "range": "± 35",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 7367,
            "range": "± 24",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 7314,
            "range": "± 27",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 7472,
            "range": "± 59",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 18,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 44,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 115,
            "range": "± 3",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 237,
            "range": "± 2",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 3,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 5,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 8,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 17,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 2442,
            "range": "± 12",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 8222,
            "range": "± 23",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 29049,
            "range": "± 108",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 107505,
            "range": "± 313",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 499853,
            "range": "± 1239",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 2411949,
            "range": "± 17826",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 153937,
            "range": "± 651",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 3554199,
            "range": "± 13316",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 17589234,
            "range": "± 139435",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 10348,
            "range": "± 33",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 9289560,
            "range": "± 744551",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 93383463,
            "range": "± 6974989",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 1227375,
            "range": "± 8217",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 364249,
            "range": "± 76219",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 78746,
            "range": "± 974",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 400376,
            "range": "± 3012",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 4632420,
            "range": "± 69277",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 8481997,
            "range": "± 419961",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 397596,
            "range": "± 2668",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 392980,
            "range": "± 2152",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 472582,
            "range": "± 4844",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 473531,
            "range": "± 3735",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 701634,
            "range": "± 4300",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 708064,
            "range": "± 9445",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 1619110,
            "range": "± 11006",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 1633984,
            "range": "± 19079",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 4591104,
            "range": "± 60023",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 4604665,
            "range": "± 53177",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 4706913,
            "range": "± 60811",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 4741697,
            "range": "± 107104",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 4908948,
            "range": "± 65922",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 4903999,
            "range": "± 78351",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 5906069,
            "range": "± 91525",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 5927612,
            "range": "± 71002",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 14481100,
            "range": "± 339777",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 14579182,
            "range": "± 441553",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 15181598,
            "range": "± 380417",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 15550703,
            "range": "± 535184",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 16086215,
            "range": "± 427153",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 16102817,
            "range": "± 501131",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 17196464,
            "range": "± 342742",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 17249332,
            "range": "± 489184",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 471468,
            "range": "± 17737",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 472032,
            "range": "± 3402",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 468082,
            "range": "± 3809",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 465698,
            "range": "± 2893",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 474059,
            "range": "± 3485",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 465825,
            "range": "± 10970",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 466000,
            "range": "± 12610",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 464563,
            "range": "± 2370",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 4791653,
            "range": "± 71261",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 4693647,
            "range": "± 71715",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 4722022,
            "range": "± 64942",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 4719103,
            "range": "± 83152",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 4745853,
            "range": "± 71386",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 4700162,
            "range": "± 82854",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 4771887,
            "range": "± 99982",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 4763986,
            "range": "± 68301",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 7726948,
            "range": "± 129889",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 7741009,
            "range": "± 154863",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 7801030,
            "range": "± 140424",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 7708779,
            "range": "± 167115",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 7818384,
            "range": "± 164954",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 7938659,
            "range": "± 205289",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 8640414,
            "range": "± 306261",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 8113257,
            "range": "± 242706",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "committer": {
            "name": "Flagrare",
            "username": "Flagrare",
            "email": "flagrare@live.it"
          },
          "id": "505048013067d003daaa0a3af1de4edaf82a3018",
          "message": "📝 docs(release): reconcile RELEASE.md with actual practice\n\nThe version policy section described strict Cargo SemVer (patch =\nadditive, minor = breaking), which is correct by-the-book but\ncontradicted by every shipped release this project has cut. v0.5,\nv0.6, v0.7, v0.8 are all additive-only milestone bumps; if the\nproject were following the documented rule they would have been\nv0.4.X, v0.4.Y, etc. Next release manager reading RELEASE.md first\nwould have picked the wrong bump.\n\nUpdates:\n\n- Version policy rewritten to describe the milestone-marker\n  convention the project actually follows: minor = milestone\n  consumers should pay attention to (new surface, new architectural\n  primitives, coherent batch); patch = incremental additions and\n  bug fixes within the current track. Explicitly flags this as a\n  pre-1.0 deviation from Cargo SemVer with a \"migrate to strict\n  SemVer at 1.0\" plan. Cross-references the matching one-line rule\n  in CHANGELOG.md so the two docs can't drift again.\n- Pre-release checklist extended: CITATION.cff version + date,\n  README.md status banner + current-version line, SECURITY.md\n  supported-versions table (only on minor bumps), the\n  pyproject.toml-vs-Cargo.toml duality (maturin reads pyproject for\n  the wheel filename), explicit tag-the-release-commit-not-main\n  guidance with the verify-via-git-show step, and the publish\n  workflow watching + PyPI artifact-actually-landed checks.\n- CHANGELOG entry guidance rewritten to match the themed-section\n  style the project adopted around v0.7.x (General / Public API /\n  HTTP API / Behaviour / Observability / Performance / Test\n  Infrastructure / CI / Bug Fixes / Community Standards) instead\n  of the Keep-A-Changelog template (Added / Changed / Deprecated /\n  Removed / Fixed). Per-entry style guide (bold anchor + colon +\n  delta, declarative present tense). Explicit no-internal-doc-\n  references rule.\n- typos.toml: allowlist 'Dota' (false-positive for 'Data') —\n  RELEASE.md cites Dota 2 patch notes as the changelog-writing\n  reference.",
          "timestamp": "2026-05-26T00:58:49Z",
          "url": "https://github.com/Eldriss-Studio/tardigrade-db/commit/505048013067d003daaa0a3af1de4edaf82a3018"
        },
        "date": 1796046084292,
        "tool": "cargo",
        "benches": [
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/64",
            "value": 208,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/128",
            "value": 403,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/256",
            "value": 790,
            "range": "± 17",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/512",
            "value": 1571,
            "range": "± 27",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 quantize — compress f32 → 4-bit (GGML Q4_0)/floats/1024",
            "value": 3131,
            "range": "± 27",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/64",
            "value": 80,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/128",
            "value": 152,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/256",
            "value": 294,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/512",
            "value": 605,
            "range": "± 11",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 dequantize — decompress 4-bit → f32/floats/1024",
            "value": 1180,
            "range": "± 76",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/128",
            "value": 549,
            "range": "± 4",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/256",
            "value": 1080,
            "range": "± 9",
            "unit": "ns/iter"
          },
          {
            "name": "Q4 round-trip — quantize + dequantize end-to-end/floats/512",
            "value": 2196,
            "range": "± 10",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool append — Q4-compress and fsync one cell to segment (dim=128)",
            "value": 357651,
            "range": "± 151634",
            "unit": "ns/iter"
          },
          {
            "name": "Block pool random read — dequantize one cell from 10K on disk (dim=128)",
            "value": 19812,
            "range": "± 459",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-100/100",
            "value": 19205,
            "range": "± 67",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-100/100",
            "value": 19453,
            "range": "± 215",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-1000/1000",
            "value": 19433,
            "range": "± 77",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-1000/1000",
            "value": 19564,
            "range": "± 360",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-128-cells-10000/10000",
            "value": 20052,
            "range": "± 72",
            "unit": "ns/iter"
          },
          {
            "name": "BlockPool get — storage hydration/payload-256-cells-10000/10000",
            "value": 20073,
            "range": "± 895",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/64",
            "value": 31,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/128",
            "value": 70,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/256",
            "value": 174,
            "range": "± 1",
            "unit": "ns/iter"
          },
          {
            "name": "FP32 dot product — baseline attention score/dim/512",
            "value": 384,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/64",
            "value": 4,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/128",
            "value": 4,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/256",
            "value": 7,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "INT8 dot product — NEON-accelerated attention score/dim/512",
            "value": 14,
            "range": "± 0",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/256",
            "value": 2477,
            "range": "± 44",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/1024",
            "value": 8018,
            "range": "± 50",
            "unit": "ns/iter"
          },
          {
            "name": "SLB query — hot-path INT8 cache lookup (top-5)/entries/4096",
            "value": 30492,
            "range": "± 197",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-100/100",
            "value": 106579,
            "range": "± 575",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/1000",
            "value": 533187,
            "range": "± 3913",
            "unit": "ns/iter"
          },
          {
            "name": "PerTokenRetriever Top5Avg query — encoded per-token keys/cells-r1-100-r5-100-gw-1-cand-320/10000",
            "value": 2739690,
            "range": "± 31365",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/100",
            "value": 211635,
            "range": "± 267",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/500",
            "value": 4846630,
            "range": "± 64538",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana index build — DiskANN-style graph construction (dim=32)/nodes/1000",
            "value": 26182996,
            "range": "± 335880",
            "unit": "ns/iter"
          },
          {
            "name": "Vamana query — greedy beam search over 1K-node graph (dim=32, top-10)",
            "value": 11556,
            "range": "± 57",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/100",
            "value": 23287589,
            "range": "± 43212028",
            "unit": "ns/iter"
          },
          {
            "name": "WAL append — fsync'd causal edge writes/edges/1000",
            "value": 305735834,
            "range": "± 223900435",
            "unit": "ns/iter"
          },
          {
            "name": "WAL replay — crash recovery: read 1K edges from disk",
            "value": 3301094,
            "range": "± 45482",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_write — single cell persist with fsync (dim=64)",
            "value": 515403,
            "range": "± 4257632",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — full pipeline: SLB → retriever → governance (1K cells, dim=64, top-5)",
            "value": 201767,
            "range": "± 3563",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-100-vamana-changed-...",
            "value": 740851,
            "range": "± 17358",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-...",
            "value": 7082662,
            "range": "± 151042",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read — encoded per-token Top5Avg path/cells-r1-100-r5-100-gw-1-cand-320-vamana-changed-... #2",
            "value": 13393743,
            "range": "± 757072",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-...",
            "value": 654907,
            "range": "± 13690",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-...",
            "value": 653660,
            "range": "± 14805",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-...",
            "value": 778858,
            "range": "± 14545",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-...",
            "value": 779264,
            "range": "± 18508",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-...",
            "value": 1154995,
            "range": "± 113562",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-...",
            "value": 1157965,
            "range": "± 27171",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128...",
            "value": 2651477,
            "range": "± 32706",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256...",
            "value": 2666402,
            "range": "± 31043",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #2",
            "value": 6768842,
            "range": "± 230650",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #2",
            "value": 6993562,
            "range": "± 137675",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #2",
            "value": 6957271,
            "range": "± 294115",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #2",
            "value": 6952230,
            "range": "± 127148",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #2",
            "value": 7404489,
            "range": "± 350615",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #2",
            "value": 7343269,
            "range": "± 66281",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #2",
            "value": 8913061,
            "range": "± 284761",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #2",
            "value": 9097785,
            "range": "± 177409",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-128-... #3",
            "value": 23973523,
            "range": "± 422864",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-0-payload-256-... #3",
            "value": 24228662,
            "range": "± 449464",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-128-... #3",
            "value": 23820725,
            "range": "± 320574",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-1-payload-256-... #3",
            "value": 23848968,
            "range": "± 478064",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-128-... #3",
            "value": 24114290,
            "range": "± 686871",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-4-payload-256-... #3",
            "value": 23455028,
            "range": "± 708576",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-128... #3",
            "value": 24220106,
            "range": "± 483994",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack — encoded per-token Top5Avg path/target-true-dedup-true-layers-16-payload-256... #3",
            "value": 25542316,
            "range": "± 1129950",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind...",
            "value": 773790,
            "range": "± 25870",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind...",
            "value": 773581,
            "range": "± 14753",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind...",
            "value": 773652,
            "range": "± 6139",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind...",
            "value": 773379,
            "range": "± 3593",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind...",
            "value": 774820,
            "range": "± 4521",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind...",
            "value": 774228,
            "range": "± 8622",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in...",
            "value": 775838,
            "range": "± 15778",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in...",
            "value": 776228,
            "range": "± 10918",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #2",
            "value": 6992313,
            "range": "± 144938",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #2",
            "value": 6894202,
            "range": "± 170883",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #2",
            "value": 6862648,
            "range": "± 33445",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #2",
            "value": 6990415,
            "range": "± 279924",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #2",
            "value": 7040438,
            "range": "± 190768",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #2",
            "value": 6925354,
            "range": "± 145884",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #2",
            "value": 7073641,
            "range": "± 191692",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #2",
            "value": 7104826,
            "range": "± 166157",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-128-ind... #3",
            "value": 12677095,
            "range": "± 379162",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-0-payload-256-ind... #3",
            "value": 13050165,
            "range": "± 696819",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-128-ind... #3",
            "value": 13079265,
            "range": "± 547188",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-1-payload-256-ind... #3",
            "value": 12876455,
            "range": "± 462965",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-128-ind... #3",
            "value": 13477224,
            "range": "± 315114",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-4-payload-256-ind... #3",
            "value": 12824614,
            "range": "± 446004",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-128-in... #3",
            "value": 13128318,
            "range": "± 271984",
            "unit": "ns/iter"
          },
          {
            "name": "Engine mem_read_pack profile — retrieval cell only/target-true-dedup-true-layers-16-payload-256-in... #3",
            "value": 13832408,
            "range": "± 180089",
            "unit": "ns/iter"
          }
        ]
      }
    ]
  }
}