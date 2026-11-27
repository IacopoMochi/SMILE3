"""
One-off analysis script (not part of the app): find the SMILE edge-detection threshold T
that minimizes sum_k(abs(CD_k - 15.69)) across the 7 sigma_XX subfolders of
/Users/iacopo/scratch/sem-xil220901h.

For a given T, in each subfolder k, CD_k is the CD of whichever image comes closest to
15.69 nm (i.e. minimizes abs(CD_k - 15.69) within that subfolder). Unlike
find_calibration_threshold.py (which looks for a T where the *signed* sum crosses zero),
here the objective sum_k(abs(CD_k - 15.69)) is non-negative everywhere, so we directly
search for its minimum over T rather than a root.

Run with:
    QT_QPA_PLATFORM=offscreen PYTHONPATH=<repo root> /Users/iacopo/.venvs/SMILE3/bin/python3 \
        scripts/find_calibration_threshold_abs_h.py
"""
import os
import sys
import time
import multiprocessing as mp

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root on path

from app.models.image_container import Image  # noqa: E402
from app.processors.parameters_collector import gather_parameters  # noqa: E402
from app.controllers.folder_image_loader import FolderImageLoader  # noqa: E402

ROOT_FOLDER = "/Users/iacopo/scratch/sem-xil220901h"
TARGET_CD = 15.69
T_BOUNDS = (0.05, 0.95)


def harvest_default_parameters() -> dict:
    """Instantiate one real headless MainWindow just to read off the GUI defaults via the
    app's own gather_parameters(), so we never have to hand-transcribe .ui values."""

    from PyQt6 import QtWidgets
    from app.controllers.main_window_controller import MainWindow

    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()

    dummy = Image(-1, ROOT_FOLDER, "__dummy__")
    dummy.pixel_size = 1.0
    gather_parameters(window, dummy)
    params = dict(dummy.parameters)
    app.quit()
    return params


def discover_images() -> list[tuple[str, str, str]]:
    """Returns list of (folder_name, folder_path, file_name) across the 7 subfolders."""

    entries = []
    for folder_name in sorted(os.listdir(ROOT_FOLDER)):
        folder_path = os.path.join(ROOT_FOLDER, folder_name)
        if not os.path.isdir(folder_path):
            continue
        for file_name in sorted(os.listdir(folder_path)):
            if file_name.lower().endswith(FolderImageLoader.IMAGE_EXTENSIONS):
                entries.append((folder_name, folder_path, file_name))
    return entries


# ---- worker-side state (one set per process, populated by _worker_init) ----
_worker_images = None  # list of (folder_name, file_name, Image) with pre_processing() already run
_worker_default_params = None


def _worker_init(entries, default_params):
    global _worker_images, _worker_default_params
    _worker_default_params = default_params
    _worker_images = []
    for folder_name, folder_path, file_name in entries:
        img = Image(0, folder_path, file_name)
        img.load_image()
        img.parameters = dict(default_params)
        img.parameters["PixelSize"] = img.pixel_size
        img.pre_processing()
        _worker_images.append((folder_name, file_name, img))


def _worker_evaluate(thresholds):
    """For each pre-loaded image in this worker, compute CD at every requested threshold.
    Returns dict: (folder_name, file_name) -> {threshold: cd_or_nan}
    """
    results = {}
    for folder_name, file_name, img in _worker_images:
        per_t = {}
        for T in thresholds:
            try:
                img.parameters = dict(_worker_default_params)
                img.parameters["Threshold"] = float(T)
                img.parameters["PixelSize"] = img.pixel_size
                img.find_edges()
                img.post_processing(False)
                img.multi_taper(False)
                cd = np.mean(
                    np.nanmedian(img.consolidated_trailing_edges - img.consolidated_leading_edges, axis=1)
                ) * img.pixel_size
                per_t[T] = float(cd) if np.isfinite(cd) else float("nan")
            except Exception:
                per_t[T] = float("nan")
        results[(folder_name, file_name)] = per_t
    return results


def objective_for_threshold(cd_table, entries_by_folder, T):
    """cd_table: (folder,file) -> {T: cd}. Returns (total_abs, total_signed, per_folder_breakdown list)."""
    breakdown = []
    total_abs = 0.0
    total_signed = 0.0
    for folder_name, files in entries_by_folder.items():
        candidates = []
        for file_name in files:
            cd = cd_table[(folder_name, file_name)][T]
            if np.isfinite(cd):
                candidates.append((file_name, cd))
        if not candidates:
            breakdown.append((folder_name, None, float("nan"), float("nan")))
            total_abs += float("nan")
            total_signed += float("nan")
            continue
        file_name, cd = min(candidates, key=lambda fc: abs(fc[1] - TARGET_CD))
        residual = cd - TARGET_CD
        breakdown.append((folder_name, file_name, cd, residual))
        total_abs += abs(residual)
        total_signed += residual
    return total_abs, total_signed, breakdown


def main():
    t_start = time.time()
    print("Harvesting default GUI parameters via headless MainWindow...")
    default_params = harvest_default_parameters()
    print("Defaults harvested.")

    entries = discover_images()
    print(f"Discovered {len(entries)} images across "
          f"{len(sorted(set(e[0] for e in entries)))} subfolders.")

    entries_by_folder = {}
    for folder_name, _folder_path, file_name in entries:
        entries_by_folder.setdefault(folder_name, []).append(file_name)

    num_workers = min(mp.cpu_count(), len(entries)) or 1
    # partition entries round-robin across workers
    partitions = [entries[i::num_workers] for i in range(num_workers)]

    print(f"Spawning {num_workers} worker processes, pre-processing all images once...")
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=num_workers, initializer=_worker_init_wrapper,
                  initargs=(partitions, default_params)) as pool:
        print(f"Pool ready after {time.time() - t_start:.1f}s")

        cd_cache = {}  # (folder,file) -> {T: cd}

        def ensure_thresholds(new_thresholds):
            new_thresholds = [T for T in new_thresholds if not any(
                abs(T - t0) < 1e-9 for t0 in next(iter(cd_cache.values()), {}).keys()
            )] if cd_cache else list(new_thresholds)
            if not new_thresholds:
                return
            t0 = time.time()
            results = pool.map(_worker_evaluate, [new_thresholds] * num_workers)
            for r in results:
                for key, per_t in r.items():
                    cd_cache.setdefault(key, {}).update(per_t)
            print(f"  evaluated {len(new_thresholds)} threshold(s) "
                  f"in {time.time() - t0:.1f}s")

        def f_abs(T):
            total_abs = objective_for_threshold(cd_cache, entries_by_folder, T)[0]
            return total_abs if np.isfinite(total_abs) else float("inf")

        # ---- coarse scan ----
        coarse = list(np.round(np.linspace(T_BOUNDS[0], T_BOUNDS[1], 45), 6))
        print(f"Coarse scan: {len(coarse)} thresholds over {T_BOUNDS}")
        ensure_thresholds(coarse)

        for T in coarse:
            fT_abs, fT_signed, _ = objective_for_threshold(cd_cache, entries_by_folder, T)
            print(f"  T={T:.4f}  sum_abs={fT_abs:.4f}  sum_signed={fT_signed:+.4f}")

        best_T = min(coarse, key=f_abs)
        print(f"Best coarse T so far: {best_T:.4f}  sum_abs={f_abs(best_T):.4f}")

        # ---- refinement rounds ----
        window_half = (T_BOUNDS[1] - T_BOUNDS[0]) / 44  # coarse spacing
        for round_idx in range(3):
            window_half /= 5
            lo = max(T_BOUNDS[0], best_T - window_half)
            hi = min(T_BOUNDS[1], best_T + window_half)
            fine = list(np.round(np.linspace(lo, hi, 21), 6))
            print(f"Refinement round {round_idx + 1}: {len(fine)} thresholds in [{lo:.5f}, {hi:.5f}]")
            ensure_thresholds(fine)
            best_T = min(fine, key=f_abs)
            print(f"  -> best T = {best_T:.5f}  sum_abs = {f_abs(best_T):.5f}")

        final_abs, final_signed, breakdown = objective_for_threshold(cd_cache, entries_by_folder, best_T)

    print("\n=== RESULT ===")
    print(f"T* = {best_T:.5f}")
    print(f"sum_k(abs(CD_k - {TARGET_CD})) = {final_abs:.5f}")
    print(f"sum_k(CD_k - {TARGET_CD}) (signed, for reference) = {final_signed:+.5f}")
    print(f"{'folder':<10} {'image':<35} {'CD_k':>10} {'residual':>10}")
    for folder_name, file_name, cd, residual in breakdown:
        print(f"{folder_name:<10} {str(file_name):<35} {cd:>10.4f} {residual:>+10.4f}")
    print(f"\nTotal wall time: {time.time() - t_start:.1f}s")


def _worker_init_wrapper(partitions, default_params):
    """Each worker picks its own partition based on process identity via a counter file
    is fragile; instead we rely on Pool assigning initializer args identically to all
    workers and each worker selecting its shard via multiprocessing.current_process()."""
    from multiprocessing import current_process
    # current_process()._identity is a tuple like (n,) with 1-based worker index within the pool
    identity = current_process()._identity
    idx = (identity[0] - 1) if identity else 0
    idx = idx % len(partitions)
    _worker_init(partitions[idx], default_params)


if __name__ == "__main__":
    main()
