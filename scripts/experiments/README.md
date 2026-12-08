# Experiments

One-off benchmarks and research scripts. Nothing in the app, the README setup or `start.bat` depends on them,
and they may need data or models that are not part of a normal install.

| Script | What it does |
|---|---|
| `bench/bench_coarse.py` | Times the coarse pass (presence scan + tracked pose pass) on clips |
| `bench/bench_describe.py` | Runs coarse pass -> keyframes -> SigLIP 2 -> Qwen3-VL profiles on one clip |
| `bench/bench_episodes.py` | Compares the two presence finders (`coarse.presence: motion` vs `scan`) |
| `bench/bench_pipeline.py` | Runs the real job graph in a `data_bench/` sandbox and reports per-stage timings |
| `bench/bench_search.py` | Exercises the appearance API against the `data_bench/` sandbox |
| `bench/bench_stage2_parts.py` | Times the parts of the tracked (stage 2) pass |
| `bench/bench_vlm_grammar.py` | Compares grammar-constrained vs plain JSON decoding in llama-server |
| `bench/milvus_smoke.py` | Milvus Lite connectivity smoke test |
| `match_face.py` | Matches a face image against the Milvus face index |
| `process_raw_videos.py` | Runs every video in `PS04_demo_data/raw_videos` through the gallery pipeline |
| `recon_stills.py` | Runs face reconstruction on still images (sample input in `bad_faces/`) |

Run them from the repo root, e.g. `python scripts/experiments/bench/bench_coarse.py <video>`.
