"""Task 6 - Reproducible Dask performance optimization & scaling benchmarks.

Benchmarks:
  1. Scale (Pandas vs Dask): 1x..30x head-to-head + Dask out-of-core at 50x (5M rows)
  2. Partitioning sweep: 2, 4, 8, 16, 32, 64 partitions (1.5M rows)
  3. Topology sweep: (1x4), (2x2), (4x1), (4x2), (8x1) workers x threads (1.5M rows)
  4. Inference path ablation (naive DMatrix vs broadcast pandas inplace vs NumPy float32 inplace)
     + streaming batch_size throughput-vs-p99-latency sweep
  5. Memory & storage footprint (int64 vs int16, pandas float64 vs NumPy float32, CSV vs Parquet)
"""
import gc
import json
from pathlib import Path
import shutil
import time

import dask.dataframe as dd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import seaborn as sns

from ..data import dask_client
from ..features import RAW_COLS, TARGET, downcast_raw_df, engineer_features_fast, engineer_features_pandas
from ..inference import load_bundle, score_batch
from ..streaming import AlertManager, FileReplaySource, RealtimePhishingPipeline

sns.set_theme(style="whitegrid")


def _save(fig, fdir: Path, name: str):
    fig.tight_layout()
    fig.savefig(fdir / name, dpi=140)
    plt.close(fig)


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def _build_replicated_parquet(
    raw_df: pd.DataFrame,
    out_dir: Path,
    scale_x: int,
    n_partitions: int,
    *,
    compact: bool = True,
) -> Path:
    """Write scale_x copies of raw_df into n_partitions Snappy Parquet files."""
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    base = downcast_raw_df(raw_df[RAW_COLS + [TARGET]]) if compact else raw_df[RAW_COLS + [TARGET]]
    total_rows = len(base) * scale_x
    rows_per_part = int(np.ceil(total_rows / n_partitions))
    base_len = len(base)

    written = 0
    for p_idx in range(n_partitions):
        remaining = total_rows - written
        if remaining <= 0:
            break
        take = min(rows_per_part, remaining)
        chunks = []
        offset = written % base_len
        left = take
        while left > 0:
            avail = base_len - offset
            step = min(avail, left)
            chunks.append(base.iloc[offset : offset + step])
            offset = 0
            left -= step
        part_df = pd.concat(chunks, ignore_index=True) if len(chunks) > 1 else chunks[0]
        table = pa.Table.from_pandas(part_df, preserve_index=False)
        pq.write_table(table, out_dir / f"part.{p_idx:04d}.parquet", compression="snappy")
        written += take
    return out_dir


def _dask_score_parquet_file(parquet_path: str, bundle: dict) -> int:
    df = pd.read_parquet(parquet_path, columns=RAW_COLS)
    probs = score_batch(df, bundle, use_inplace=True, use_fast_features=True)
    return int((probs >= 0.5).sum())


def _naive_dmatrix_worker(df: pd.DataFrame, model_path: str) -> int:
    bundle = joblib.load(model_path)
    probs = score_batch(df, bundle, use_inplace=False, use_fast_features=False)
    return int((probs >= 0.5).sum())


def _broadcast_pandas_worker(df: pd.DataFrame, bundle: dict) -> int:
    probs = score_batch(df, bundle, use_inplace=True, use_fast_features=False)
    return int((probs >= 0.5).sum())


def _broadcast_numpy_worker(df: pd.DataFrame, bundle: dict) -> int:
    probs = score_batch(df, bundle, use_inplace=True, use_fast_features=True)
    return int((probs >= 0.5).sum())


def _run_dask_parquet_score(parquet_dir: Path, client, bundle_future) -> tuple[float, int, float]:
    rss_before = _rss_mb()
    t0 = time.perf_counter()
    files = sorted(str(p) for p in parquet_dir.glob("*.parquet"))
    # Direct worker-side Parquet reads + broadcasted Future keep both data
    # and model off the client and prevent graph bloat / serialization overhead.
    part_futs = [
        client.submit(_dask_score_parquet_file, fp, bundle_future, pure=False)
        for fp in files
    ]
    flagged = int(sum(client.gather(part_futs)))
    elapsed = time.perf_counter() - t0
    rss_after = _rss_mb()
    return elapsed, flagged, max(0.0, rss_after - rss_before)


def _dir_size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024)


def run(cfg: dict) -> dict:
    mdir = cfg["paths"]["metrics_dir"]
    fdir = cfg["paths"]["figures_dir"]
    pdir = cfg["paths"]["processed_dir"]
    ocfg = cfg.get("optimization", {})
    root = cfg["paths"]["models_dir"].parent
    model_path = root / cfg.get("streaming", {}).get("model_path", "models/best_model.joblib")
    bundle = load_bundle(model_path)

    scales = [int(s) for s in ocfg.get("scales", [1, 5, 15, 30])]
    ooc_scale = int(ocfg.get("dask_out_of_core_scale", 50))
    sweep_scale = int(ocfg.get("sweep_scale", 15))
    part_sweep = [int(p) for p in ocfg.get("partition_sweep", [2, 4, 8, 16, 32, 64])]
    topo_sweep = [tuple(int(x) for x in pair) for pair in ocfg.get("topology_sweep", [[1, 4], [2, 2], [4, 1], [4, 2], [8, 1]])]
    topo_mem = str(ocfg.get("topology_memory_limit", "1GB"))
    batch_sweep = [int(b) for b in ocfg.get("batch_size_sweep", [64, 256, 1024, 4096, 8192])]
    inf_rows = int(ocfg.get("inference_rows", 50000))
    stream_events = int(ocfg.get("stream_bench_events", 10000))

    raw_df = pd.read_csv(cfg["paths"]["raw_csv"])
    raw_df.columns = [c.strip() for c in raw_df.columns]
    base_rows = len(raw_df)

    tmp_root = pdir / "bench_tmp"
    summary: dict = {"base_rows": int(base_rows), "cpu_count": int(psutil.cpu_count(logical=True))}

    try:
        # ------------------------------------------------- 1. Memory & Storage Proof
        print("[opt 1/5] Memory & storage optimization benchmark ...", flush=True)
        raw_i64_mb = raw_df[RAW_COLS + [TARGET]].memory_usage(deep=True).sum() / (1024 * 1024)
        raw_compact = downcast_raw_df(raw_df[RAW_COLS + [TARGET]])
        raw_i16_mb = raw_compact.memory_usage(deep=True).sum() / (1024 * 1024)

        eng_pd = engineer_features_pandas(raw_df[RAW_COLS])
        eng_pd_mb = eng_pd.memory_usage(deep=True).sum() / (1024 * 1024)
        del eng_pd
        eng_np = engineer_features_fast(raw_df[RAW_COLS], out_dtype=np.float32)
        eng_np_mb = eng_np.nbytes / (1024 * 1024)
        del eng_np

        csv_mb = _dir_size_mb(cfg["paths"]["raw_csv"])
        pq_full_dir = _build_replicated_parquet(raw_df, tmp_root / "pq_full_1x", 1, 4, compact=False)
        pq_full_mb = _dir_size_mb(pq_full_dir)
        pq_comp_dir = _build_replicated_parquet(raw_df, tmp_root / "pq_comp_1x", 1, 4, compact=True)
        pq_comp_mb = _dir_size_mb(pq_comp_dir)

        mem_rows = [
            {"category": "in_memory_raw", "variant": "pandas_int64", "mb_100k": round(raw_i64_mb, 3), "mb_5m_est": round(raw_i64_mb * 50, 1)},
            {"category": "in_memory_raw", "variant": "compact_int16", "mb_100k": round(raw_i16_mb, 3), "mb_5m_est": round(raw_i16_mb * 50, 1)},
            {"category": "in_memory_engineered", "variant": "pandas_f64", "mb_100k": round(eng_pd_mb, 3), "mb_5m_est": round(eng_pd_mb * 50, 1)},
            {"category": "in_memory_engineered", "variant": "numpy_f32", "mb_100k": round(eng_np_mb, 3), "mb_5m_est": round(eng_np_mb * 50, 1)},
            {"category": "disk_storage", "variant": "csv_raw", "mb_100k": round(csv_mb, 3), "mb_5m_est": round(csv_mb * 50, 1)},
            {"category": "disk_storage", "variant": "parquet_int64_snappy", "mb_100k": round(pq_full_mb, 3), "mb_5m_est": round(pq_full_mb * 50, 1)},
            {"category": "disk_storage", "variant": "parquet_int16_snappy", "mb_100k": round(pq_comp_mb, 3), "mb_5m_est": round(pq_comp_mb * 50, 1)},
        ]
        mem_df = pd.DataFrame(mem_rows)
        mem_df.to_csv(mdir / "optimization_memory.csv", index=False)
        gc.collect()

        # ------------------------------------------------- 2. Scale: Pandas vs Dask
        print("[opt 2/5] Scaling benchmark (Pandas vs Dask) ...", flush=True)
        scale_rows = []
        all_scales = sorted(set(scales + [ooc_scale]))
        with dask_client(cfg, dashboard_address=None) as client:
            bundle_fut = client.scatter(bundle, broadcast=True)
            for sc in all_scales:
                n_parts = max(4, min(32, sc))
                sc_dir = _build_replicated_parquet(raw_df, tmp_root / f"scale_{sc}x", sc, n_parts, compact=True)
                n_rows = sc * base_rows

                # Dask optimized (always runs, including out-of-core 50x)
                dask_s, dask_flag, dask_rss_delta = _run_dask_parquet_score(sc_dir, client, bundle_fut)

                # Pandas baseline (skip if scale > max head-to-head scale or low RAM)
                avail_gb = psutil.virtual_memory().available / (1024 ** 3)
                if sc in scales and avail_gb >= 1.0:
                    rss_b = _rss_mb()
                    t0 = time.perf_counter()
                    pdf = pd.read_parquet(sc_dir, columns=RAW_COLS)
                    probs = score_batch(pdf, bundle, use_inplace=False, use_fast_features=False)
                    pd_flag = int((probs >= 0.5).sum())
                    pd_s = time.perf_counter() - t0
                    pd_rss_delta = max(0.0, _rss_mb() - rss_b)
                    del pdf, probs
                    gc.collect()
                    speedup = round(pd_s / max(dask_s, 1e-6), 3)
                    status = "ok"
                    assert pd_flag == dask_flag, f"Mismatch at {sc}x: pandas={pd_flag} dask={dask_flag}"
                else:
                    pd_s, pd_rss_delta, speedup = None, None, None
                    status = "dask_only_ooc" if sc not in scales else "skipped_low_ram"

                scale_rows.append({
                    "scale_x": sc,
                    "n_rows": n_rows,
                    "n_partitions": n_parts,
                    "pandas_seconds": round(pd_s, 4) if pd_s is not None else np.nan,
                    "dask_seconds": round(dask_s, 4),
                    "pandas_rows_per_sec": round(n_rows / pd_s, 1) if pd_s else np.nan,
                    "dask_rows_per_sec": round(n_rows / dask_s, 1),
                    "speedup_dask_vs_pandas": speedup if speedup is not None else np.nan,
                    "pandas_rss_delta_mb": round(pd_rss_delta, 1) if pd_rss_delta is not None else np.nan,
                    "dask_client_rss_delta_mb": round(dask_rss_delta, 1),
                    "status": status,
                })
                print(
                    f"  scale={sc:>2}x ({n_rows:>9,} rows)  "
                    f"pandas={f'{pd_s:.2f}s' if pd_s else status:>14}  "
                    f"dask={dask_s:.2f}s ({n_rows/dask_s:,.0f} rows/s)",
                    flush=True,
                )
                shutil.rmtree(sc_dir, ignore_errors=True)
        scale_df = pd.DataFrame(scale_rows)
        scale_df.to_csv(mdir / "optimization_scale.csv", index=False)

        # ------------------------------------------------- 3. Partitioning Sweep
        print(f"[opt 3/5] Partition sweep on {sweep_scale}x rows ...", flush=True)
        part_rows = []
        with dask_client(cfg, dashboard_address=None) as client:
            bundle_fut = client.scatter(bundle, broadcast=True)
            for n_parts in part_sweep:
                p_dir = _build_replicated_parquet(raw_df, tmp_root / f"part_{n_parts}", sweep_scale, n_parts, compact=True)
                n_rows = sweep_scale * base_rows
                # Warmup is minimal; run twice and take median-like average
                t1, _, _ = _run_dask_parquet_score(p_dir, client, bundle_fut)
                t2, _, _ = _run_dask_parquet_score(p_dir, client, bundle_fut)
                elapsed = (t1 + t2) / 2.0
                avg_part_mb = _dir_size_mb(p_dir) / n_parts
                part_rows.append({
                    "n_partitions": n_parts,
                    "n_rows": n_rows,
                    "avg_part_parquet_mb": round(avg_part_mb, 3),
                    "seconds": round(elapsed, 4),
                    "rows_per_sec": round(n_rows / elapsed, 1),
                })
                print(f"  partitions={n_parts:>2}  time={elapsed:.3f}s  {n_rows/elapsed:,.0f} rows/s", flush=True)
                shutil.rmtree(p_dir, ignore_errors=True)
        part_df = pd.DataFrame(part_rows)
        part_df.to_csv(mdir / "optimization_partitions.csv", index=False)
        best_parts = int(part_df.sort_values("seconds").iloc[0]["n_partitions"])

        # ------------------------------------------------- 4. Worker x Thread Topology Sweep
        print(f"[opt 4/5] Worker x thread topology sweep on {sweep_scale}x rows ...", flush=True)
        topo_dir = _build_replicated_parquet(raw_df, tmp_root / "topo", sweep_scale, best_parts, compact=True)
        topo_rows = []
        base_topo_s = None
        for nw, tp in topo_sweep:
            with dask_client(
                cfg,
                n_workers=nw,
                threads_per_worker=tp,
                memory_limit=topo_mem,
                dashboard_address=None,
            ) as client:
                bundle_fut = client.scatter(bundle, broadcast=True)
                t1, _, _ = _run_dask_parquet_score(topo_dir, client, bundle_fut)
                t2, _, _ = _run_dask_parquet_score(topo_dir, client, bundle_fut)
                elapsed = (t1 + t2) / 2.0
            if base_topo_s is None:
                base_topo_s = elapsed
            n_rows = sweep_scale * base_rows
            topo_rows.append({
                "topology": f"{nw}x{tp}",
                "n_workers": nw,
                "threads_per_worker": tp,
                "total_threads": nw * tp,
                "n_rows": n_rows,
                "n_partitions": best_parts,
                "seconds": round(elapsed, 4),
                "rows_per_sec": round(n_rows / elapsed, 1),
                "speedup_vs_first": round(base_topo_s / max(elapsed, 1e-6), 3),
            })
            print(f"  topology={nw}x{tp}  time={elapsed:.3f}s  {n_rows/elapsed:,.0f} rows/s", flush=True)
        shutil.rmtree(topo_dir, ignore_errors=True)
        topo_df = pd.DataFrame(topo_rows)
        topo_df.to_csv(mdir / "optimization_topology.csv", index=False)
        best_topo = topo_df.sort_values("seconds").iloc[0]

        # ------------------------------------------------- 5. Inference Path & Batch-Size Sweep
        print("[opt 5/5] Inference path ablation & streaming batch-size sweep ...", flush=True)
        inf_df = raw_df[RAW_COLS].head(inf_rows).reset_index(drop=True)
        chunk_size = 1000
        chunks = [inf_df.iloc[i : i + chunk_size] for i in range(0, len(inf_df), chunk_size)]
        inf_rows_out = []

        with dask_client(
            cfg,
            n_workers=int(best_topo["n_workers"]),
            threads_per_worker=int(best_topo["threads_per_worker"]),
            dashboard_address=None,
        ) as client:
            bundle_fut = client.scatter(bundle, broadcast=True)

            # 3 inference paths
            t0 = time.perf_counter()
            futs = [client.submit(_naive_dmatrix_worker, ch, str(model_path), pure=False) for ch in chunks]
            _ = sum(client.gather(futs))
            t_naive = time.perf_counter() - t0

            t0 = time.perf_counter()
            futs = [client.submit(_broadcast_pandas_worker, ch, bundle_fut, pure=False) for ch in chunks]
            _ = sum(client.gather(futs))
            t_pd_inp = time.perf_counter() - t0

            t0 = time.perf_counter()
            futs = [client.submit(_broadcast_numpy_worker, ch, bundle_fut, pure=False) for ch in chunks]
            _ = sum(client.gather(futs))
            t_np_inp = time.perf_counter() - t0

            for label, elapsed in [
                ("naive_dmatrix", t_naive),
                ("broadcast_pandas_inplace", t_pd_inp),
                ("broadcast_numpy_f32_inplace", t_np_inp),
            ]:
                inf_rows_out.append({
                    "experiment": "inference_path",
                    "variant": label,
                    "batch_size": chunk_size,
                    "n_events": len(inf_df),
                    "seconds": round(elapsed, 4),
                    "throughput_eps": round(len(inf_df) / max(elapsed, 1e-6), 1),
                    "speedup_vs_naive": round(t_naive / max(elapsed, 1e-6), 3),
                    "p50_ms": np.nan,
                    "p95_ms": np.nan,
                    "p99_ms": np.nan,
                })
                print(
                    f"  path={label:<28}  {elapsed:.3f}s  "
                    f"{len(inf_df)/elapsed:,.0f} eps  ({t_naive/elapsed:.2f}x)",
                    flush=True,
                )

            # Streaming batch_size sweep (no console/disk sink overhead)
            silent_am = AlertManager(sinks=[], alert_threshold=0.52, cooldown_seconds=0.0)
            pipe = RealtimePhishingPipeline(cfg, client=client, alert_manager=silent_am)
            stream_src_path = cfg["paths"]["raw_csv"]
            for bs in batch_sweep:
                src = FileReplaySource(stream_src_path, max_events=stream_events)
                res = pipe.run(src, batch_size=bs, max_wait_ms=250, max_in_flight=8, write_summary=False)
                lat = res["batch_latency_ms"]
                inf_rows_out.append({
                    "experiment": "batch_size_sweep",
                    "variant": f"batch_{bs}",
                    "batch_size": bs,
                    "n_events": res["events_processed"],
                    "seconds": res["elapsed_seconds"],
                    "throughput_eps": res["throughput_eps"],
                    "speedup_vs_naive": np.nan,
                    "p50_ms": lat["p50"],
                    "p95_ms": lat["p95"],
                    "p99_ms": lat["p99"],
                })
                print(
                    f"  batch_size={bs:>4}  {res['throughput_eps']:>9,.1f} eps  "
                    f"p50={lat['p50']:.1f}ms  p99={lat['p99']:.1f}ms",
                    flush=True,
                )

        inf_res_df = pd.DataFrame(inf_rows_out)
        inf_res_df.to_csv(mdir / "optimization_inference.csv", index=False)

        # ------------------------------------------------- Plots (opt_01..04)
        # opt_01: Scale (Pandas vs Dask)
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        pd_ok = scale_df.dropna(subset=["pandas_seconds"])
        ax[0].plot(pd_ok["n_rows"] / 1e6, pd_ok["pandas_seconds"], "o-", label="Pandas (baseline)", color="#e34a33")
        ax[0].plot(scale_df["n_rows"] / 1e6, scale_df["dask_seconds"], "s-", label="Dask (optimized)", color="#2b8cbe")
        ax[0].set(xlabel="Dataset size (million rows)", ylabel="Wall time (s)", title="End-to-End Scoring Runtime")
        ax[0].legend()
        ax[1].plot(pd_ok["n_rows"] / 1e6, pd_ok["pandas_rows_per_sec"] / 1e3, "o-", label="Pandas (baseline)", color="#e34a33")
        ax[1].plot(scale_df["n_rows"] / 1e6, scale_df["dask_rows_per_sec"] / 1e3, "s-", label="Dask (optimized)", color="#2b8cbe")
        ax[1].set(xlabel="Dataset size (million rows)", ylabel="Throughput (K rows/s)", title="Throughput Scaling")
        ax[1].legend()
        _save(fig, fdir, "opt_01_scale_pandas_vs_dask.png")

        # opt_02: Partitions & Topology
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        ax[0].plot(part_df["n_partitions"], part_df["rows_per_sec"] / 1e3, "o-", color="#2b8cbe")
        ax[0].axvline(best_parts, color="gray", ls="--", label=f"best={best_parts}")
        ax[0].set(xlabel="Number of partitions", ylabel="Throughput (K rows/s)",
                  title=f"Partition Sweep ({sweep_scale * base_rows / 1e6:.1f}M rows)")
        ax[0].legend()
        sns.barplot(data=topo_df, x="topology", y=topo_df["rows_per_sec"] / 1e3, color="#41ab5d", ax=ax[1])
        ax[1].set(xlabel="Workers x Threads", ylabel="Throughput (K rows/s)",
                  title=f"Cluster Topology Sweep ({best_parts} partitions)")
        _save(fig, fdir, "opt_02_partition_and_topology.png")

        # opt_03: Inference path speedup & streaming batch_size
        fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
        path_df = inf_res_df[inf_res_df["experiment"] == "inference_path"]
        bars = ax[0].bar(path_df["variant"], path_df["throughput_eps"] / 1e3, color=["#bdbdbd", "#6baed6", "#2b8cbe"])
        for b, sp in zip(bars, path_df["speedup_vs_naive"]):
            ax[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{sp:.2f}x", ha="center", va="bottom", fontsize=9)
        ax[0].set(ylabel="Throughput (K events/s)", title="Distributed Inference Path Ablation")
        ax[0].tick_params(axis="x", rotation=12, labelsize=8.5)

        bs_df = inf_res_df[inf_res_df["experiment"] == "batch_size_sweep"]
        ax[1].plot(bs_df["batch_size"], bs_df["throughput_eps"], "o-", color="#2b8cbe", label="Throughput (eps)")
        ax[1].set_xscale("log", base=2)
        ax[1].set(xlabel="Micro-batch size (log2)", ylabel="Throughput (events/s)", title="Batch Size: Throughput vs p99 Latency")
        ax2 = ax[1].twinx()
        ax2.plot(bs_df["batch_size"], bs_df["p99_ms"], "s--", color="#e34a33", label="p99 batch latency (ms)")
        ax2.set_ylabel("p99 batch latency (ms)", color="#e34a33")
        lines1, labels1 = ax[1].get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax[1].legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
        _save(fig, fdir, "opt_03_inference_throughput_latency.png")

        # opt_04: Memory & Storage Optimization
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        inmem = mem_df[mem_df["category"].str.startswith("in_memory")]
        sns.barplot(data=inmem, x="variant", y="mb_5m_est", hue="category", ax=ax[0])
        ax[0].set(xlabel="", ylabel="Estimated RAM for 5M rows (MB)", title="In-Memory Footprint Optimization")
        ax[0].tick_params(axis="x", rotation=12, labelsize=8.5)
        disk = mem_df[mem_df["category"] == "disk_storage"]
        bars_d = ax[1].bar(disk["variant"], disk["mb_5m_est"], color=["#e34a33", "#6baed6", "#41ab5d"])
        for b, v in zip(bars_d, disk["mb_5m_est"]):
            ax[1].text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f} MB", ha="center", va="bottom", fontsize=8.5)
        ax[1].set(ylabel="Estimated disk for 5M rows (MB)", title="Storage Format Optimization")
        ax[1].tick_params(axis="x", rotation=10, labelsize=8.5)
        _save(fig, fdir, "opt_04_memory_optimization.png")

        # ------------------------------------------------- Consolidated Summary
        best_bs = int(bs_df.sort_values("throughput_eps", ascending=False).iloc[0]["batch_size"])
        summary.update({
            "memory_reduction_raw_pct": round((1.0 - raw_i16_mb / raw_i64_mb) * 100.0, 1),
            "memory_reduction_engineered_pct": round((1.0 - eng_np_mb / eng_pd_mb) * 100.0, 1),
            "disk_reduction_csv_to_compact_parquet_pct": round((1.0 - pq_comp_mb / csv_mb) * 100.0, 1),
            "best_partitions_at_sweep_scale": best_parts,
            "best_topology": {
                "topology": str(best_topo["topology"]),
                "n_workers": int(best_topo["n_workers"]),
                "threads_per_worker": int(best_topo["threads_per_worker"]),
                "rows_per_sec": float(best_topo["rows_per_sec"]),
            },
            "inference_speedup_numpy_vs_naive": round(float(t_naive / max(t_np_inp, 1e-6)), 2),
            "inference_speedup_numpy_vs_pandas_inplace": round(float(t_pd_inp / max(t_np_inp, 1e-6)), 2),
            "best_stream_batch_size": best_bs,
            "max_stream_throughput_eps": float(bs_df["throughput_eps"].max()),
            "dask_50x_rows_per_sec": float(scale_df.loc[scale_df["scale_x"] == ooc_scale, "dask_rows_per_sec"].iloc[0])
            if (scale_df["scale_x"] == ooc_scale).any() else None,
            "max_scale_speedup_dask_vs_pandas": float(scale_df["speedup_dask_vs_pandas"].max())
            if scale_df["speedup_dask_vs_pandas"].notna().any() else None,
        })
        (mdir / "optimization_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
