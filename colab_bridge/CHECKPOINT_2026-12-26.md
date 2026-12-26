# V6 checkpoint — 2026-12-26, free Colab quota exhausted

**State:** paused intentionally; user reported free GPU limit at 23:39 UTC+4. The 12-hour figure is a maximum, not a reserved allowance ([Colab FAQ](https://research.google.com/colaboratory/faq.html#resource-limits)). Do not keep sessions alive artificially, automatically switch accounts, purchase compute, or restart the local GPU without the user's direction.

## Verified counts and evidence

- Corpus: 733 distinct audio hashes. Physical features: 733/733; MERT: 733/733.
- Demucs: **291/733** verified on PC (75 original local + 216 in **separate** cloud cache), 442 remaining. Neither the original dataset nor main is modified by this transport. No V6 training run.
- First production batch (old plan) accepted 8. Revised plan batches **001–026** accepted and transport copies cleaned (208 additional). Batch 027 was executing when quota was exhausted; there was no confirmed output in Drive. Batch 028 input uploaded, not executed. These two are retained, not counted; recheck Drive before doing anything. Other jobs are unstarted. One long job is explicitly deferred by the 512 MiB batch cap; do not silently omit it.
- Active private plan ID `693af21ec7433946c432b3fb5e59e04e82a50990168e66b6eb27c4eaf0915e3c` (139 normal batches plus one oversize). The earlier plan is archived, not active.
- Runtime pilot: Tesla T4, Python 3.13.18, PyTorch 2.14.1+cu130, NumPy 2.2.6; runtime ID `254d2ea17cb8f0ccde990aa30610132f015fd5afcb7e4f74205b307dacf90e3a`. One 120.419 s real source: 17.573 s GPU time vs local 49.875 s, exact PCM/masks/coverage, max grouped spectral MAE 8.10e-6. This is a gate for the particular tested stack, not a claim that every runtime is equivalent.
- MP3 libsndfile decoded PCM matched byte-for-byte in tested jobs; OGG differs between libraries/platforms. Lossless local FP32 sidecar is mandatory for OGG/FFmpeg fallback, validated by exact SHA-256 and geometry. No numerical tolerance relaxation. Producer code stays fixed.
- Three-stream pipeline: one upload/preparation, one GPU compute, one download/accept/cleanup. Up to 3 in flight; measured concurrent reservations 248 MB + 435 MB + 31 MB, about 714 MB versus 1.31 GB static. Input only reserved for ready jobs; full output upper bound during compute; actual bytes for completed jobs. Keep ≥1 GiB free on Drive and recheck actual capacity. Measured end-to-end ~1.57× over prior serial transport (two intervals; not a universal speed guarantee). Connector transfers were the main remaining bottleneck. Lossless byte-shuffling experiments reduced output bytes ~19%, but NOT deployed: exact NPZ/container hashes must remain verifiable.
- Issue #55 contains original detailed evidence and chronology: https://github.com/Testtesttestestes/AIManiaMapper4k/issues/55.

## Private state: preserve, do not commit

Existing local workspace is the V6 lab checkout, relative to repository root. Read **colab_bridge/spool/relay-state.json** first; it is quota_paused. It records exact private Drive IDs, plan, last accepted, pending input/output, and authorization state. Per-batch `relay.json`, `manifest.json`, `accepted.json`, `cleanup.json`, `out/*.receipt.json` and central `spool/accepted/*.json` are authoritative. Separate numeric result data in `spool/cloud-cache/*.npz` + JSON. Original physical/MERT/stems under `experiments-20261226/`. Do not regenerate, overwrite, merge, or delete these without verification. Private state and credentials are intentionally excluded from Git. Public checkpoint contains no actual audio, beatmaps, Drive IDs, account details, or OAuth data.

Before resuming, run:
```powershell
cd colab_bridge
python -B bridge.py status
Get-Content -Raw -LiteralPath spool/relay-state.json
```
Verify exactly 75 local / 216 cloud (or a newer independently verified count), unique audio hash coverage, paired metadata/NPZ checksum. Verify 027/028 input archives and exact Drive folder IDs from private relay records; check whether 027 output appeared after pause; if present download/validate/accept it, otherwise do not count any partial output. If old runtime is definitively gone, and input is intact, set its per-batch state to uploaded only after the check. 028 remains uploaded. Do not start a duplicate job; no old automation remains active. Resume on explicit user confirmation of available GPU.

## Runtime restore and pilot

Use normal Colab notebook UI and user-authorized Drive mount. Restore original source bundle from `reproducibility/source-bundle.zip` (SHA-256 `7d64401d33b43d12b5595af3ce0c059ceb94fcc56607dd5866f57ff1314565f3`); copy to private Drive folder and local `spool/source-bundle.zip` only if missing, verify hash first. The ZIP is code-only (17 source entries + manifest); it preserves raw bytes across checkout newline differences. Do not rebuild it blindly from the working tree. Download pinned official weights repo `adefossez/HTDemucs` revision `bf35a81b663819a8255c8fefee17f9d812b786b5`: weights SHA `d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd`, bag SHA `239c445d0b14454d541ad8bd9bb271c9e536d267e8a4625208744cbb2e7bb66c`. New resume notebook contains controlled setup and explicit batch launch; read its cells before running, no broad worker loop by default.

Restore the separately versioned wrappers `worker_pcm.py`, `batch_worker_pcm.py`, `batch_transport_pcm.py`; verify their exact bytes against repository checksums / private uploaded copies before executing. Check actual device and runtime ID. If runtime differs (including dependencies, decoder, flags, GPU), perform one new isolated numerical pilot against an existing local 75 result, verify PCM and feature metrics, approve only the reviewed new runtime, regenerate pending queue and staged jobs for that runtime while excluding all previously accepted cloud hashes. Preserve old spool and markers. Do not quietly accept a new runtime or rewrite old runtime identity.

## Continue safely (commands and stages)

Commands are relative to `colab_bridge`. Use the exact private plan path from state; avoid creating a new plan unnecessarily.
```powershell
$plan='spool/queues/<verified-plan-id>/plan.json'
$batch=Join-Path (Split-Path $plan) 'batch-027'
python -B batch_queue.py stage $plan 27
python -B batch_transport.py pack $batch
# OGG/FFmpeg only:
python -B pcm_sidecar.py $batch
```
The staged 027/028 packages already exist; replay preparation only if identity check requires it, never duplicate their Drive objects. Verify upload SHA/size/parent. New jobs require explicit reviewed runtime approval, stored in `spool/reports/approved-runtime.json`.

Colab, after setup and verified private folder selection:
```python
args = [sys.executable, "-B", str(work/"batch_transport_pcm.py"), "run",
        str(batch_folder/"batch-input.zip"), input_sha,
        str(batch_folder/"batch-output.zip"), "--weights", str(weights), "--bag", str(bag)]
# if PCM sidecar exists, pass --pcm-sidecar and --pcm-sha with exact known hash
proc = subprocess.Popen(args, cwd=work, text=True, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT)
for line in proc.stdout:
    print(line, end="", flush=True)
print("EXIT", proc.wait())
```
Official MCP can return partial stdout before a cell completes: check actual cell ID/index and execution count, expect complete `EXIT 0` plus `BATCH_OUTPUT size sha256`. ID3 parsing warnings are not fatal if PCM/hash checks and EXIT succeed. If quota error, stop all new work, preserve generated artifacts.

On PC, after private Drive metadata and actual downloaded ZIP are independently checked:
```powershell
python -B batch_transport.py receive $batch (Join-Path $batch 'batch-output.zip') '<verified output SHA256>'
python -B batch_queue.py accept $batch
python -B batch_cleanup.py $batch '<input SHA256>' '<output SHA256>'
# Add --sidecar-sha <verified SHA256> when required.
# Only after all final NPZ hashes and accepted markers verify, remove exact corresponding remote transport copies.
# After remote removal verified, apply local cleanup:
python -B batch_cleanup.py $batch '<input SHA256>' '<output SHA256>' --apply
```
Never empty general trash or remove unrelated files. Local checksum-verified generated ZIPs only; remote deletion requires known IDs, exact parent, size and digest, authorized cleanup after local acceptance. If a connector deletion is uncertain verify the folder first; no blind retries. Retain manifests, receipts, acceptance markers and final feature files. Continue queue from next missing batch. Oversize job must be handled individually with actual free-space/reserve and explicitly tested cap; do not silently skip.

The parameterized `pipeline_orchestrator.js` is the Code Mode helper (not standalone Node): pass private config `{base, python, plan, productionFolder, progressFile, mcpSession, reserveBudget}` using values from local authorized state. It assumes an accepted_cleaned boundary and can resume already uploaded/computed per-batch relay states. Reconcile failed/active jobs first, never run two orchestrators simultaneously. It is the last verified dynamic reservation pipeline with private values removed. Optional portable rclone v1.76.1 prepared locally but not authorized/configured; no new OAuth required to use current connector pipeline.

After all 733 unique sources have verified local or separately approved cloud cache entries, do final provenance/frozen split and feature lineage review; no automatic merge/training. Continue G0/G1/G2 plan from issue #55.
