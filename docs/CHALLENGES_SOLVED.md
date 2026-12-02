# Engineering Challenges Solved on Live Google Cloud TPU `v6e-1`

Building and benchmarking a real PyTorch + TorchTPU + TorchRec recommendation pipeline on live Google Cloud TPU `v6e-1` (Trillium) hardware surfaced **7 non-trivial systems, compiler, and cloud infrastructure challenges**. Below is the root-cause postmortem and concrete engineering fix for each.

---

## Challenge 1: `torch_tpu 0.3.0` Restricted Internal Device Checks (`RuntimeError`)

- **Symptom**: Calling `torch.tpu.is_available()` or `torch.tpu.device_count()` during runtime initialization raised:
  ```text
  RuntimeError: is_available is internal to TorchTPU and can only be called by the PyTorch framework
  (torch and torch_tpu). Use torch.accelerator.is_available instead.
  ```
  Because our initial detection wrapped this in a fallback, the first cloud run silently fell back to CPU despite `libtpu.so` and PJRT initializing cleanly.
- **Root Cause**: `torch_tpu 0.3.0` enforces PyTorch 2.15's device-agnostic `torch.accelerator` standard and guards internal `torch.tpu.*` helpers with `@internal_api` annotations.
- **Fix ([runtime.py](../src/sparsescale/engine/runtime.py))**:
  - Migrated device detection and synchronization to `torch.accelerator.is_available()`, `torch.accelerator.current_accelerator()`, `torch.accelerator.device_count()`, and `torch.accelerator.synchronize()`.
  - Queried `torch.tpu.get_device_properties()` to log verified hardware telemetry (`TPU v6e`, `32 GB HBM`, `918 TFLOPs BF16`, `2 SparseCores`, SIMD width `8`).
  - Wired programmatic mode switching via `torch.tpu.set_eager_mode(torch.tpu.EagerMode.{DEFER_NEVER_AND_LAUNCH_BLOCKING | DEFER_NEVER | DEFER_AND_FUSE})`.
- **Impact**: Unlocked native `tpu:0` execution, raising DLRM throughput from ~43.5k samples/s (host CPU) to **136,961 samples/s** on `TPU v6e-1` (**3.1× speedup**).

---

## Challenge 2: `torchrec` Pulled CUDA `fbgemm-gpu` on a CUDA-Free TPU VM

- **Symptom**: Installing `torchrec` from default PyPI pulled the CUDA-compiled `fbgemm-gpu` wheel, crashing every import of `torchrec` on the TPU VM:
  ```text
  OSError: libtorch_cuda.so: cannot open shared object file: No such file or directory
  ```
- **Root Cause**: TorchTPU requires `torch+cpu` (`torch-2.15.0+cpu`) paired with `libtpu`, so no CUDA runtime libraries exist on TPU VMs.
- **Fix ([setup_env.sh](../infra/setup_env.sh), [batch.py](../src/sparsescale/data/batch.py), [embeddings.py](../src/sparsescale/models/embeddings.py))**:
  - Uninstalled CUDA `fbgemm-gpu` and explicitly installed `fbgemm-gpu` from the PyTorch CPU wheel index (`--index-url https://download.pytorch.org/whl/cpu`), installing `fbgemm-gpu 1.10.0+cpu`.
  - Guarded all optional `torchrec` / `torchrec.experimental.torch_tpu` imports with resilient exception handling so mismatched wheels degrade cleanly instead of crashing training.
- **Impact**: TorchRec `EmbeddingBagCollection` loaded and executed natively on `TPU v6e-1` (`78,241 samples/s` in `defer_and_fuse`, **99.0%** XLA cache hit rate).

---

## Challenge 3: OpenXLA `e0102` Backward Shape Mismatch in `EmbeddingBag` Under `torch.compile(backend="tpu")`

- **Symptom**: Both TorchRec `EmbeddingBagCollection` and standard `nn.EmbeddingBag` executed cleanly in `debug`, `eager`, and `defer_and_fuse`, but failed during the backward pass under `torch.compile(model, backend="tpu")`:
  ```text
  INVALID_ARGUMENT: e0102: RuntimeProgramInputMismatch:
  Executable(batch_L44_split1_bwd) expected parameter 21 of size 0 (s64[0]{0})
  but got buffer with incompatible size 32768 (s64[4096]{0:T(1024)})
  ```
- **Root Cause**: In `torch_tpu 0.3.0`, the TorchDynamo → StableHLO lowering for `aten._embedding_bag_backward` expects a zero-length `offsets` buffer (`s64[0]`) for 2D fixed-length inputs (and mismatched `B+1` vs `B` offsets for jagged inputs), triggering a runtime buffer-size mismatch in OpenXLA.
- **Fix ([embeddings.py](../src/sparsescale/models/embeddings.py))**:
  - Engineered a mathematically identical TPU-compilable `tpu_gather` backend inside `PyTorchEmbeddingBagCollection` (`use_gather_reduce=True` automatically when `device.type == "tpu"`): replaces `nn.EmbeddingBag(V, D, mode="sum")(ids_2d)` with `nn.Embedding(V, D)(ids_2d).sum(dim=1)`.
  - Preserves exact sum/mean pooling numerical parity while lowering cleanly to standard static XLA gather/scatter ops.
- **Impact**: Eliminates the `e0102` backward mismatch so full-graph `torch.compile(model, backend="tpu")` can fuse embeddings + Bottom MLP + Interaction + Top MLP on `TPU v6e`.

---

## Challenge 4: TPU Host Memory Allocator Contention (`glibc ptmalloc` vs. `tcmalloc`)

- **Symptom**: On initial TPU VM execution, both `libtpu` and `torch_tpu` warned:
  ```text
  //TorchTpu/Performance/TcMalloc// tcmalloc is not loaded; TorchTPU host performance
  may be degraded due to glibc ptmalloc contention.
  ```
- **Root Cause**: Multi-threaded host-to-TPU batch staging + PJRT async dispatch threads contend heavily on glibc's default `ptmalloc` arena locks.
- **Fix ([run_tpu_benchmark_job.sh](../infra/run_tpu_benchmark_job.sh))**:
  - Automated `apt-get install -y libgoogle-perftools4` and exported `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4` prior to Python startup.
- **Impact**: Eliminated host allocator warnings and helped keep host input stalls to **0.39%–0.43%** (0.12 ms avg wait) at `batch_size=4096`.

---

## Challenge 5: Spot TPU Stockouts, Preemptions & Firewall-Blocked SSH

- **Symptom**:
  1. `us-east5-b` Spot `v6e-1` queued indefinitely (`WAITING_FOR_RESOURCES`).
  2. `us-east1-d` Spot `v6e-1` booted and was preempted after ~10 minutes.
  3. `us-central1-b` Spot `v6e-1` booted (`READY`) but direct TCP port 22 from the local WiFi timed out.
- **Root Cause**: High demand for Spot TPU v6e capacity in US zones + local network routing restrictions on certain GCE IP blocks.
- **Fix ([run_tpu_benchmark_job.sh](../infra/run_tpu_benchmark_job.sh), [provision_tpu.ps1](../infra/provision_tpu.ps1), [teardown_tpu.sh](../infra/teardown_tpu.sh))**:
  - Audited live project quotas via `gcloud beta quotas info list` to confirm **512 on-demand / 1,536 Spot `v6e`** quota across available zones (`europe-west4-a`, `us-central1-b`, `us-east1-d`, `us-east5-b`).
  - Built an **autonomous GCS startup-script runner** (`--metadata=startup-script-url=gs://.../run_tpu_benchmark_job.sh`) with `EXIT` traps that continuously streams `live.log`, `STATUS.txt`, benchmark JSONs, charts, and XProf `.xplane.pb` traces to GCS — requiring **zero SSH interaction**.
  - Added automated teardown scripts and verified `0` active TPU VMs after completion.

---

## Challenge 6: Cross-Platform Windows → Linux TPU Packaging Hazards

- **Symptom**:
  1. Creating `.tar.gz` bundles on Windows with `str(path)` wrote backslash paths (`src\sparsescale\data\batch.py`), breaking Linux Python package imports.
  2. Excluding any path segment named `data` accidentally excluded `src/sparsescale/data/`.
  3. Windows CRLF line endings broke `bash` scripts on Ubuntu 24.04.
- **Fix**:
  - Enforced POSIX paths (`f.as_posix()`), top-level-only ignore sets (`f.parts[0] not in skip_top`), and LF byte normalization across all `infra/*.sh` scripts.
  - Added an automated verification check (`'src/sparsescale/data/batch.py' in tar.getnames()` and `not any('\\' in n for n in names)`).

---

## Challenge 7: Zipfian Hot-Key Skew & Multi-Chip `v6e-4` HBM Imbalance

- **Symptom**: Naive `table_wise` bin-packing of 26 power-law recommendation tables (**28.45 GB** weights + AdaGrad state) across 4 `v6e` chips produced a **1.341× load imbalance** (Chip 0: `9.54 GB` vs. Chip 3: `6.12 GB`) and concentrated hot-key lookups onto a single chip's SparseCores.
- **Fix ([sharding.py](../src/sparsescale/engine/sharding.py), [plan_sharding.py](../scripts/plan_sharding.py))**:
  - Implemented an offline multi-chip sharding planner comparing `table_wise`, `row_wise`, `column_wise`, and hybrid `table_row_wise` strategies plus live TorchRec `DistributedModelParallel` wrapping.
  - `table_row_wise` shards all large tables (≥ 200K rows) row-wise across all 4 chips (distributing Zipfian hot keys across all 8 SparseCores) while packing small tables table-wise to minimize ICI All-to-All overhead.
- **Impact**: Reduced multi-chip HBM load imbalance from **1.341× → 1.000×** (`7.11 GB` max per chip, leaving >77% HBM headroom on 31.25 GiB `v6e` chips).
