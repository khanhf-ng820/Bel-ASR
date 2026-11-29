# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "huggingface-hub==2.2.0",
#     "jiwer==4.0.0",
#     "kaggle==2.2.5",
#     "librosa==1.0.1",
#     "mcp==2.3.0",
#     "peft==0.22.0",
#     "python-dotenv==1.2.4",
#     "soundfile==0.14.0",
#     "tabulate==0.10.0",
#     "torch==2.15.0",
#     "torchaudio==2.11.0",
#     "transformers==5.24.0",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _(mo):
    mo.md(r"""
    # 🎙️ ASR Evaluation on VIVOS Noisy v2

    This notebook benchmarks two **Automatic Speech Recognition (ASR)** models on the **VIVOS Noisy v2** dataset — a Vietnamese speech corpus augmented with additive noise at multiple Signal-to-Noise Ratio (SNR) levels.

    ## Models Evaluated

    | Model | Description |
    |---|---|
    | **Qwen3-ASR-1.7B** | A multimodal LLM-based ASR model from Qwen, used as the **baseline**. |
    | **Mega-ASR** | The same Qwen3-ASR-1.7B base model enhanced with a **LoRA adapter** (from the [Mega-ASR project](https://github.com/xzf-thu/Mega-ASR)) for improved noise robustness. |

    ## Evaluation Metrics

    - **WER (Word Error Rate)** — fraction of words substituted, deleted, or inserted relative to the reference.
    - **CER (Character Error Rate)** — same concept at the character level; particularly informative for Vietnamese due to its tonal and multi-syllabic nature.

    Both metrics are computed using the [`jiwer`](https://github.com/jitsi/jiwer) library, with text normalization (lowercasing, trailing punctuation stripping) applied for fair comparison.

    ## Pipeline Overview

    1. **📥 Data Acquisition** — Download and extract the VIVOS Noisy v2 dataset from Kaggle (test set for evaluation, training set for fine-tuning).
    2. **🎓 Fine-tuning** — Fine-tune both Qwen3-ASR-1.7B and Mega-ASR on the training split (~23,320 utterances) using **LoRA** for parameter-efficient transfer learning.
    3. **🤖 Qwen3-ASR Evaluation** — Load the fine-tuned base model, run inference, compute WER/CER.
    4. **🧠 Mega-ASR Evaluation** — Load the fine-tuned LoRA-enhanced model, run inference, compute WER/CER.
    5. **📦 Export & Packaging** — Save all results to CSV, Excel, and JSON; compress into a zip for download.

    The dataset contains two noise types (**stationary** and **nonstationary**) at three SNR levels (**0 dB**, **5 dB**, **10 dB**) across various noise categories, enabling fine-grained robustness analysis.
    """)
    return


@app.cell
def dotenv_setup():
    import marimo as mo
    from dotenv import load_dotenv
    import os

    # Load environment variables from .env file in the notebook directory
    load_dotenv()

    # Collect loaded variables (those present in .env, not already in os.environ before load)
    _env_keys = [
        k for k, v in os.environ.items()
        if k not in ("PATH", "HOME", "USER", "SHELL", "LANG", "LC_ALL", "PWD")
    ]

    mo.md(
        f"## 🔐 Dotenv Configuration\n\n"
        f"Loaded environment variables from `.env` (if present).\n\n"
        f"**{len(os.environ)} environment variables** are now available via `os.environ`.\n\n"
        f"Create a `.env` file next to this notebook with your secrets, e.g.:\n"
        "```\n"
        "API_KEY=your-api-key-here\n"
        "DATABASE_URL=postgresql://user:pass@host:5432/dbname\n"
        "```\n"
        "\nYour secrets will be automatically loaded on every notebook run."
    )
    # stale
    return mo, os


@app.cell
def _(mo):
    mo.md(r"""
    ## 📥 Part 1: Data Acquisition

    The following cells download and extract the **VIVOS Noisy v2** (`vivos-demand`) dataset from a Kaggle notebook output.

    ### Step 0: Environment Setup

    The first cell loads environment variables from a `.env` file (if present). This is where Kaggle API credentials are configured for downloading the dataset.

    ### Step 1: Download from Kaggle

    Uses the `kaggle` CLI to download the output of the Kaggle notebook (`kevmlfx/vivos-demand-v3-zipping`) into `kaggle_output/`:

    ```
    kaggle_output/
    ├── VIVOS_DEMAND_v3.zip           # single archive holding the whole dataset (~3.3 GB)
    └── vivos-demand-v3-zipping.log   # Kaggle kernel log
    ```

    The download is **idempotent and resumable** — it skips re-downloading only once a *complete* `.zip` is present, and an interrupted transfer (flagged by the CLI's `.kaggle-partial` marker) is resumed on the next run instead of being treated as finished.

    ### Step 2: Extract the Archive

    Extraction is selective (only `.wav`, `prompts.txt`, `genders.txt`, and `mix_metadata.csv`; nested archives and logs are skipped) and split across two idempotent cells:

    1. **Test split + metadata** — the test WAVs, prompts, genders, and `mix_metadata.csv` are extracted first, so evaluation can begin without unpacking the training audio.
    2. **Training WAVs** — the ~23,320 training WAVs are unpacked on demand by the fine-tuning step.

    Each cell counts the WAVs already on disk and skips extraction once the expected totals are reached.

    ### Dataset Layout

    Everything is extracted under `kaggle_output/extracted/vivos-demand/`, with one directory per noise condition. The directory names carry a noise-set version suffix (`_v2`); the notebook refers to them by the shorter labels `vivos_stationary` and `vivos_nonstationary`.

    ```
    kaggle_output/extracted/vivos-demand/
    ├── vivos_stationary_v2/
    │   ├── mix_metadata.csv              # per-utterance noise / SNR / category metadata
    │   ├── test/
    │   │   ├── genders.txt               # speaker id -> gender
    │   │   ├── prompts.txt               # ground-truth transcript per utterance
    │   │   └── waves/<SPEAKER>/*.wav     # 760 evaluation utterances
    │   └── train/
    │       ├── genders.txt
    │       ├── prompts.txt
    │       └── waves/<SPEAKER>/*.wav     # 11,660 fine-tuning utterances
    └── vivos_nonstationary_v2/           # identical layout to vivos_stationary_v2/
    ```

    ### Contents

    | Path | Description |
    |---|---|
    | `mix_metadata.csv` | One row per *mixed* utterance (both test and train). Columns: `utterance`, `noise_category`, `snr_db_300_3400Hz` (0 / 5 / 10 dB), `clip_guard_gain_db`, `noise_type`, `noise_file`, `noise_offset`, `snr_full_db`. |
    | `prompts.txt` | `"<utterance_id> <TRANSCRIPT>"` per line, e.g. `VIVOSDEV02_R106 TRỞ NÊN THỤ ĐỘNG`; the ground truth for WER/CER. |
    | `genders.txt` | `"<SPEAKER> <m|f>"` per line, e.g. `VIVOSDEV01 m`. |
    | `waves/<SPEAKER>/*.wav` | The audio, grouped by speaker. Paths in the `utterance` column are relative to the condition directory (e.g. `test/waves/VIVOSDEV01/VIVOSDEV01_R002.wav`). Test speakers are named `VIVOSDEV*`, training speakers `VIVOSSPK*`. |

    | Split | `vivos_stationary_v2` | `vivos_nonstationary_v2` | Total |
    |---|---|---|---|
    | `test/waves/` | 760 | 760 | 1,520 |
    | `train/waves/` | 11,660 | 11,660 | 23,320 |
    | **Total** | **12,420** | **12,420** | **24,840** |

    The corpus covers two noise types — **stationary** (`DKITCHEN`, `NFIELD`, `NRIVER`, `OHALLWAY`, `PRESTO`, `PSTATION`, `STRAFFIC`, `TCAR`) and **nonstationary** (`DLIVING`, `DWASHING`, `NPARK`, `OMEETING`, `OOFFICE`, `PCAFETER`, `SCAFE`, `SPSQUARE`) — each at three SNR levels (**0, 5, 10 dB**).
    """)
    return


@app.cell
def kaggle_download(os):
    import subprocess

    # KAGGLE_API_TOKEN is already available in os.environ (loaded by the dotenv_setup cell).
    # The kaggle CLI automatically picks it up for authentication.

    _kaggle_kernel = "kevmlfx/vivos-demand-v3-zipping"
    kaggle_output_dir = "kaggle_output"

    os.makedirs(kaggle_output_dir, exist_ok=True)


    def _zip_is_complete(fname):
        """Whether ``fname`` is a fully-downloaded archive in ``kaggle_output_dir``.

        The kaggle CLI streams an output file straight to its final path and keeps a
        ``<name>.kaggle-partial`` sidecar while the transfer is in flight, removing
        it only after every byte has been written and verified. A ``.zip`` that still
        has a live sidecar is therefore an *interrupted* download and must not be
        mistaken for a finished one.
        """
        if not fname.endswith(".zip"):
            return False
        return not os.path.exists(
            os.path.join(kaggle_output_dir, fname + ".kaggle-partial")
        )


    # Idempotent, but skip only when a *complete* archive is already present. An
    # interrupted transfer leaves the destination .zip plus its .kaggle-partial
    # marker behind, and we want the CLI to pick that up and resume it.
    if any(_zip_is_complete(_f) for _f in os.listdir(kaggle_output_dir)):
        print(f"Output already downloaded in {kaggle_output_dir}/, skipping download.")
    else:
        print(f"Downloading output from Kaggle notebook: {_kaggle_kernel}")
        # Deliberately no --force: that flag disables the CLI's resumable-download
        # logic, so re-running an interrupted multi-GB transfer would restart from
        # scratch. Without it the CLI compares sizes and resumes via a range request.
        _result = subprocess.run(
            [
                "kaggle", "kernels", "output", _kaggle_kernel,
                "-p", kaggle_output_dir,
            ],
            capture_output=True,
            text=True,
        )
        print(_result.stdout)
        if _result.stderr:
            print(_result.stderr)

        if _result.returncode != 0:
            raise RuntimeError(
                f"Kaggle download failed with return code {_result.returncode}"
            )

    # Only report success once a complete archive exists. A run that merely left a
    # partial file behind (or was interrupted) surfaces that instead of looking done.
    if not any(_zip_is_complete(_f) for _f in os.listdir(kaggle_output_dir)):
        raise RuntimeError(
            f"No complete .zip archive in {kaggle_output_dir}/ yet — the download is "
            "still in progress or was interrupted. Re-run this cell to resume it."
        )

    downloaded_files = [
        f for f in os.listdir(kaggle_output_dir)
        if not f.endswith(".kaggle-partial")
    ]

    print(f"\nDownloaded {len(downloaded_files)} file(s):")
    for _f in downloaded_files:
        _size = os.path.getsize(os.path.join(kaggle_output_dir, _f))
        print(f"  {_f} ({_size / 1e9:.2f} GB)")
    return kaggle_output_dir, subprocess


@app.cell
def unzip_output(kaggle_output_dir, os):
    import zipfile

    # Tách riêng thư mục giải nén cho VIVOS v3 để không lẫn với VIVOS v2 cũ
    dataset_dir = os.path.join(kaggle_output_dir, "extracted_v3")
    vivos_dataset_root = "vivos-demand"
    vivos_noise_dirs = {
        "vivos_stationary": "vivos_stationary_v2",
        "vivos_nonstationary": "vivos_nonstationary_v2",
    }

    _zip_files = [
        os.path.join(kaggle_output_dir, f)
        for f in os.listdir(kaggle_output_dir)
        if f.endswith(".zip") and not f.endswith(".kaggle-partial")
    ]
    if not _zip_files:
        raise FileNotFoundError(
            f"No .zip files found in {kaggle_output_dir}/. Run the download cell first."
        )

    os.makedirs(dataset_dir, exist_ok=True)

    _existing_test_wavs = sum(
        1
        for _nt in vivos_noise_dirs
        for _r, _d, _fs in os.walk(
            os.path.join(dataset_dir, vivos_dataset_root, vivos_noise_dirs[_nt], "test")
        )
        for _f in _fs
        if _f.endswith(".wav")
    )

    if _existing_test_wavs >= 1520:
        print(f"VIVOS v3 test data already extracted to {dataset_dir}/ ({_existing_test_wavs} wavs), skipping.")
    else:
        for _zip_path in _zip_files:
            print(f"Extracting VIVOS v3 test data from {os.path.basename(_zip_path)} ...")
            with zipfile.ZipFile(_zip_path, "r") as _zf:
                for _name in _zf.namelist():
                    if _name.endswith("/") or _name.endswith((".zip", ".kaggle-partial", ".log")):
                        continue
                    if "/test/" in _name or _name.endswith(("mix_metadata.csv", "prompts.txt", "genders.txt")):
                        _rel = _name.replace("kaggle/input/datasets/iamduckz/", "")
                        _target = os.path.join(dataset_dir, _rel)
                        os.makedirs(os.path.dirname(_target), exist_ok=True)
                        with _zf.open(_name) as _src, open(_target, "wb") as _dst:
                            _dst.write(_src.read())
            print("Extraction complete.")

    for _noise_type in vivos_noise_dirs:
        _test_dir = os.path.join(dataset_dir, vivos_dataset_root, vivos_noise_dirs[_noise_type], "test")
        _wav_count = sum(1 for _r, _d, _fs in os.walk(_test_dir) for _f in _fs if _f.endswith(".wav"))
        print(f"  {_noise_type}/test/: {_wav_count} wav files")
    return dataset_dir, vivos_dataset_root, vivos_noise_dirs, zipfile


@app.cell
def _ft_intro(mo):
    mo.md(r"""
    ## 🎓 Part 1.5: Fine-tuning on the Training Set

    Before evaluation, both ASR models are **fine-tuned** on the VIVOS Noisy v2 **training split** (~23,320 utterances) using **LoRA** (Low-Rank Adaptation) for parameter-efficient transfer learning.

    ### Training Pipeline

    1. **Extract training audio** — Extract the ~23,320 training WAV files from the dataset zip (idempotent; skips if already extracted).
    2. **Prepare training data** — Build a `train_df` DataFrame with audio paths, reference transcripts, SNR, and noise metadata. Also defines the `ASRTrainDataset` and `make_asr_collator` utilities used by both fine-tuning cells.
    3. **Fine-tune Qwen3-ASR-1.7B** — Apply LoRA adapters to the base model and train on noisy Vietnamese speech.
    4. **Fine-tune Mega-ASR** — Apply LoRA adapters on top of the Mega-ASR-enhanced model (base + existing LoRA adapter) and train further.

    ### LoRA Configuration

    | Parameter | Value |
    |---|---|
    | LoRA rank (r) | 16 |
    | LoRA alpha | 32 |
    | Dropout | 0.05 |
    | Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
    | Optimizer | AdamW |
    | Learning rate | 1e-4 |
    | Batch size | 4 (× 4 gradient accumulation = effective 16) |
    | Max steps | 500 |

    ### Training Data Collator

    The collator (adapted from the [Mega-ASR A2S-SFT](https://github.com/xzf-thu/Mega-ASR/blob/main/src/MegaASR/A2S-SFT/dataloader.py) code) constructs training batches as follows:

    1. Build the **chat-template prefix** via `processor.apply_chat_template` + `language Vietnamese<asr_text>` (matching the inference format of `apply_transcription_request`).
    2. Append the **reference transcript** and EOS token to form the full text.
    3. Process **text + audio** through the multimodal processor to get `input_ids`, `attention_mask`, `input_features`, `input_features_mask`.
    4. Compute **prefix lengths** by processing the prefix-only text, then mask the prefix tokens in `labels` with `-100` so the loss is computed only on the transcript tokens.
    """)
    return


@app.cell
def extract_train_wavs(
    dataset_dir,
    kaggle_output_dir,
    os,
    vivos_dataset_root,
    vivos_noise_dirs,
    zipfile,
):
    # Extract training WAV files from the zip (idempotent)
    _zip_files = [
        os.path.join(kaggle_output_dir, f)
        for f in os.listdir(kaggle_output_dir)
        if f.endswith(".zip") and not f.endswith(".kaggle-partial")
    ]

    if not _zip_files:
        raise FileNotFoundError(
            f"No .zip files found in {kaggle_output_dir}/. "
            "Run the download cell first."
        )

    # Check if training WAVs already extracted
    _train_wav_count = 0
    for _noise_type in vivos_noise_dirs:
        _train_wav_dir = os.path.join(
            dataset_dir, vivos_dataset_root, vivos_noise_dirs[_noise_type], "train", "waves"
        )
        if os.path.exists(_train_wav_dir):
            for _r, _d, _fs in os.walk(_train_wav_dir):
                _train_wav_count += sum(1 for _f in _fs if _f.endswith(".wav"))

    if _train_wav_count >= 23200:
        print(f"Training data already extracted ({_train_wav_count} wav files), skipping.")
    else:
        print(f"Extracting training WAV files ({_train_wav_count}/23200 found)...")
        _extracted = 0
        for _zip_path in _zip_files:
            with zipfile.ZipFile(_zip_path, "r") as _zf:
                for _name in _zf.namelist():
                    if _name.endswith("/") or _name.endswith(
                        (".zip", ".kaggle-partial", ".log")
                    ):
                        continue
                    if "/train/" in _name and _name.endswith(".wav"):
                        _rel = _name.replace("kaggle/input/datasets/iamduckz/", "")
                        _target = os.path.join(dataset_dir, _rel)
                        if os.path.exists(_target):
                            continue
                        os.makedirs(os.path.dirname(_target), exist_ok=True)
                        with _zf.open(_name) as _src, open(_target, "wb") as _dst:
                            _dst.write(_src.read())
                        _extracted += 1
                        if _extracted % 2000 == 0:
                            print(f"  Extracted {_extracted} files...")
        print(f"Extraction complete: {_extracted} new files extracted.")

    # Show counts
    for _noise_type in vivos_noise_dirs:
        _train_dir = os.path.join(
            dataset_dir, vivos_dataset_root, vivos_noise_dirs[_noise_type], "train", "waves"
        )
        _count = sum(
            1 for _r, _d, _fs in os.walk(_train_dir)
            for _f in _fs if _f.endswith(".wav")
        )
        print(f"  {_noise_type}/train/waves/: {_count} wav files")
    return


@app.cell
def prepare_train_data(dataset_dir, os, vivos_dataset_root, vivos_noise_dirs):
    import hashlib as _hashlib
    import json as _json
    import random as _random
    import unicodedata as _unicodedata
    import jiwer as _jiwer
    import numpy as _np
    import pandas as _pd
    import soundfile as _sf
    import torch as _torch
    from torch.utils.data import Dataset as _Dataset

    # False -> CER không tính khoảng trắng (khớp 100% với vivos_noisy_v3_Eval.ipynb)
    # True  -> CER có tính khoảng trắng (quy ước mặc định của jiwer.process_characters)
    CER_INCLUDE_SPACES = False
    DATASET_VERSION = "vivos_v3"
    TRAIN_SEED = 42


    def seed_everything(seed=TRAIN_SEED):
        """Cố định seed cho Python, NumPy và PyTorch (CPU + CUDA) để tái lập 100%."""
        os.environ["PYTHONHASHSEED"] = str(seed)
        _random.seed(seed)
        _np.random.seed(seed)
        _torch.manual_seed(seed)
        if _torch.cuda.is_available():
            _torch.cuda.manual_seed_all(seed)
        _torch.backends.cudnn.deterministic = True
        _torch.backends.cudnn.benchmark = False


    def normalize_vi(text):
        """Chuẩn hóa NFC + chữ thường + xóa toàn bộ dấu câu/ký hiệu Unicode (khớp vivos_noisy_v3_Eval)."""
        _s = _unicodedata.normalize("NFC", str(text)).lower()
        _s = "".join(" " if _unicodedata.category(_c)[0] in "PS" else _c for _c in _s)
        return " ".join(_s.split())


    def score_utterances_df(df, predictions, cer_include_spaces=CER_INCLUDE_SPACES):
        """Tính chi tiết S/D/I/H cho từng câu và bảng tổng hợp theo noise_type x SNR."""
        _res = df.copy()
        _res["prediction"] = predictions
        _res["ref_norm"] = _res["reference"].apply(normalize_vi)
        _res["hyp_norm"] = _res["prediction"].apply(normalize_vi)

        _w_sub, _w_del, _w_ins, _w_hits = [], [], [], []
        _c_sub, _c_del, _c_ins, _c_hits = [], [], [], []

        for _ref, _hyp in zip(_res["ref_norm"], _res["hyp_norm"]):
            _wm = _jiwer.process_words(_ref, _hyp)
            _rc = _ref if cer_include_spaces else _ref.replace(" ", "")
            _hc = _hyp if cer_include_spaces else _hyp.replace(" ", "")
            _cm = _jiwer.process_characters(_rc, _hc)
            _w_sub.append(_wm.substitutions)
            _w_del.append(_wm.deletions)
            _w_ins.append(_wm.insertions)
            _w_hits.append(_wm.hits)
            _c_sub.append(_cm.substitutions)
            _c_del.append(_cm.deletions)
            _c_ins.append(_cm.insertions)
            _c_hits.append(_cm.hits)

        _res["w_sub"] = _w_sub
        _res["w_del"] = _w_del
        _res["w_ins"] = _w_ins
        _res["w_hits"] = _w_hits
        _res["c_sub"] = _c_sub
        _res["c_del"] = _c_del
        _res["c_ins"] = _c_ins
        _res["c_hits"] = _c_hits

        _rows = []
        for _nt in ("vivos_stationary", "vivos_nonstationary"):
            for _snr in (0.0, 5.0, 10.0):
                _g = _res[(_res["noise_type"] == _nt) & (_res["snr"] == _snr)]
                _tot_w = _g["w_sub"].sum() + _g["w_del"].sum() + _g["w_hits"].sum()
                _tot_c = _g["c_sub"].sum() + _g["c_del"].sum() + _g["c_hits"].sum()
                _wer = (_g["w_sub"].sum() + _g["w_del"].sum() + _g["w_ins"].sum()) / _tot_w if _tot_w else 0.0
                _cer = (_g["c_sub"].sum() + _g["c_del"].sum() + _g["c_ins"].sum()) / _tot_c if _tot_c else 0.0
                _rows.append({
                    "noise_type": _nt,
                    "snr_db": int(_snr),
                    "n_utt": len(_g),
                    "WER": round(_wer, 4),
                    "CER": round(_cer, 4),
                    "w_sub": int(_g["w_sub"].sum()),
                    "w_del": int(_g["w_del"].sum()),
                    "w_ins": int(_g["w_ins"].sum()),
                    "c_sub": int(_g["c_sub"].sum()),
                    "c_del": int(_g["c_del"].sum()),
                    "c_ins": int(_g["c_ins"].sum()),
                })
            _g = _res[_res["noise_type"] == _nt]
            _tot_w = _g["w_sub"].sum() + _g["w_del"].sum() + _g["w_hits"].sum()
            _tot_c = _g["c_sub"].sum() + _g["c_del"].sum() + _g["c_hits"].sum()
            _wer = (_g["w_sub"].sum() + _g["w_del"].sum() + _g["w_ins"].sum()) / _tot_w if _tot_w else 0.0
            _cer = (_g["c_sub"].sum() + _g["c_del"].sum() + _g["c_ins"].sum()) / _tot_c if _tot_c else 0.0
            _rows.append({
                "noise_type": _nt,
                "snr_db": "Overall",
                "n_utt": len(_g),
                "WER": round(_wer, 4),
                "CER": round(_cer, 4),
                "w_sub": int(_g["w_sub"].sum()),
                "w_del": int(_g["w_del"].sum()),
                "w_ins": int(_g["w_ins"].sum()),
                "c_sub": int(_g["c_sub"].sum()),
                "c_del": int(_g["c_del"].sum()),
                "c_ins": int(_g["c_ins"].sum()),
            })
        return _res, _pd.DataFrame(_rows)


    def make_cache_key(eval_df, tag, adapter_dir=None):
        """Hash duy nhất theo dataset + thứ tự (noise_type, utt_id, snr) + chữ ký file adapter."""
        _adapter_sig = "zero_shot"
        if adapter_dir:
            _wfile = os.path.join(adapter_dir, "adapter_model.safetensors")
            if not os.path.exists(_wfile):
                _wfile = os.path.join(adapter_dir, "adapter_model.bin")
            if os.path.exists(_wfile):
                _st = os.stat(_wfile)
                _adapter_sig = f"{os.path.basename(adapter_dir)}:{_st.st_size}:{int(_st.st_mtime)}"
        _payload = {
            "dataset": DATASET_VERSION,
            "tag": tag,
            "adapter": _adapter_sig,
            "rows": [
                (str(_r["noise_type"]), str(_r["utt_id"]), float(_r["snr"]))
                for _, _r in eval_df.iterrows()
            ],
        }
        return _hashlib.sha256(_json.dumps(_payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]


    def split_by_speaker(df, val_ratio=0.1, seed=TRAIN_SEED):
        """Chia train/val tách biệt hoàn toàn người nói (không rò rỉ giữa stationary & nonstationary)."""
        _speakers = sorted(df["speaker_id"].unique().tolist())
        _rng = _random.Random(seed)
        _rng.shuffle(_speakers)
        _n_val = max(1, int(round(len(_speakers) * val_ratio)))
        _val_spk = set(_speakers[:_n_val])
        _val_df = df[df["speaker_id"].isin(_val_spk)].reset_index(drop=True)
        _train_df = df[~df["speaker_id"].isin(_val_spk)].reset_index(drop=True)
        return _train_df, _val_df


    def sample_stratified_val(val_df, max_per_group=100, seed=TRAIN_SEED):
        """Lấy tập con validation phân tầng đều theo (noise_type, snr) để chấm Validation WER."""
        _parts = []
        for (_nt, _snr), _g in val_df.groupby(["noise_type", "snr"]):
            _k = min(len(_g), max_per_group)
            _parts.append(_g.sample(n=_k, random_state=seed))
        return _pd.concat(_parts, ignore_index=True)


    def evaluate_val_wer_breakdown(model_for_gen, wrapper, processor, val_slice, batch_size=16):
        """Hàm chấm Validation WER dùng chung cho cả Qwen3-ASR và Mega-ASR: trả về (overall_wer, snr0_wer)."""
        _was_training = wrapper.training
        wrapper.eval()
        model_for_gen.eval()
        _preds = []
        for _start in range(0, len(val_slice), batch_size):
            _bdf = val_slice.iloc[_start:_start + batch_size]
            _audios = [_sf.read(_r["wav_path"])[0] for _, _r in _bdf.iterrows()]
            _inputs = processor.apply_transcription_request(
                audio=_audios,
                language=["vi"] * len(_audios),
            ).to(model_for_gen.device, _torch.bfloat16)
            with _torch.inference_mode():
                _out_ids = model_for_gen.generate(**_inputs, max_new_tokens=256, do_sample=False)
            _gen_ids = _out_ids[:, _inputs["input_ids"].shape[1]:]
            _preds.extend(processor.decode(_gen_ids, return_format="transcription_only"))

        if _was_training:
            wrapper.train()

        _per_utt, _ = score_utterances_df(val_slice, _preds, cer_include_spaces=False)
        _tot_err = (_per_utt["w_sub"] + _per_utt["w_del"] + _per_utt["w_ins"]).sum()
        _tot_ref = (_per_utt["w_sub"] + _per_utt["w_del"] + _per_utt["w_hits"]).sum()
        _overall_wer = float(_tot_err / _tot_ref) if _tot_ref else 0.0

        _g0 = _per_utt[_per_utt["snr"] == 0.0]
        _err0 = (_g0["w_sub"] + _g0["w_del"] + _g0["w_ins"]).sum()
        _ref0 = (_g0["w_sub"] + _g0["w_del"] + _g0["w_hits"]).sum()
        _snr0_wer = float(_err0 / _ref0) if _ref0 else 0.0
        return _overall_wer, _snr0_wer


    class ASRTrainDataset(_Dataset):
        """Dataset for ASR fine-tuning: returns audio path + normalized lowercase reference."""

        def __init__(self, df):
            self.paths = df["wav_path"].tolist()
            self.texts = df["reference"].tolist()

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, idx):
            return {"audio": self.paths[idx], "text": self.texts[idx]}


    def make_asr_collator(processor):
        def _collate(features):
            _audios = [_sf.read(_f["audio"])[0] for _f in features]
            _targets = [_f["text"] for _f in features]

            _msgs = [{"role": "user", "content": [{"type": "audio", "audio": None}]}]
            _prefixes = [
                processor.apply_chat_template(
                    [_msgs], add_generation_prompt=True, tokenize=False
                )[0] + "language Vietnamese<asr_text>"
                for _ in features
            ]
            _eos = processor.tokenizer.eos_token or ""
            _full_texts = [_p + _t + _eos for _p, _t in zip(_prefixes, _targets)]

            _batch = processor(
                text=_full_texts, audio=_audios, return_tensors="pt", padding=True
            )
            _prefix_batch = processor(
                text=_prefixes, audio=_audios, return_tensors="pt", padding=True
            )

            _labels = _batch["input_ids"].clone()
            _prefix_lens = _prefix_batch["attention_mask"].sum(dim=1)
            _full_lens = _batch["attention_mask"].sum(dim=1)
            _seq_len = _labels.size(1)
            _padding_side = getattr(processor.tokenizer, "padding_side", "right")

            for _i, _plen in enumerate(_prefix_lens):
                _start = (_seq_len - int(_full_lens[_i])) if _padding_side == "left" else 0
                _labels[_i, _start:_start + int(_plen)] = -100

            _pad_id = processor.tokenizer.pad_token_id
            if _pad_id is not None:
                _labels[_labels == _pad_id] = -100

            _batch["labels"] = _labels
            return _batch

        return _collate


    _train_rows = []
    _expected_train = 0
    for _noise_type in vivos_noise_dirs:
        _base = os.path.join(dataset_dir, vivos_dataset_root, vivos_noise_dirs[_noise_type])
        _meta = _pd.read_csv(os.path.join(_base, "mix_metadata.csv"))
        _train_meta = _meta[_meta["utterance"].str.startswith("train/")].copy()
        _expected_train += len(_train_meta)
        with open(os.path.join(_base, "train", "prompts.txt"), "r", encoding="utf-8-sig") as _f:
            _prompts = dict(_line.strip().split(maxsplit=1) for _line in _f if _line.strip())
        for _, _row in _train_meta.iterrows():
            _utt_path = _row["utterance"]
            _utt_id = os.path.splitext(os.path.basename(_utt_path))[0]
            _speaker_id = os.path.basename(os.path.dirname(_utt_path))
            _wav_path = os.path.join(_base, _utt_path)
            _raw_ref = _prompts.get(_utt_id, "")
            if not _raw_ref or not os.path.exists(_wav_path):
                continue
            _train_rows.append({
                "noise_type": _noise_type,
                "speaker_id": _speaker_id,
                "utt_id": _utt_id,
                "wav_path": _wav_path,
                "reference": normalize_vi(_raw_ref),
                "snr": _row["snr_db_300_3400Hz"],
                "noise_category": _row["noise_category"],
            })

    if not _train_rows:
        raise RuntimeError(
            f"No training data could be built from {dataset_dir} — training wavs are missing. "
            "Run extract_train_wavs (or the download cell) first."
        )

    train_df = _pd.DataFrame(_train_rows)
    if len(train_df) < _expected_train:
        print(
            f"WARNING: built {len(train_df)}/{_expected_train} training rows — "
            "some training wavs are missing (run extract_train_wavs to (re)extract)."
        )
    print(f"Training set: {len(train_df)} utterances | {train_df['speaker_id'].nunique()} unique speakers")
    print(train_df.groupby(["noise_type", "snr"]).size().to_string())

    return (
        ASRTrainDataset,
        CER_INCLUDE_SPACES,
        TRAIN_SEED,
        evaluate_val_wer_breakdown,
        make_asr_collator,
        make_cache_key,
        sample_stratified_val,
        score_utterances_df,
        seed_everything,
        split_by_speaker,
        train_df,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 🤖 Part 2: Qwen3-ASR-1.7B — Baseline Model

    This section evaluates the **Qwen3-ASR-1.7B** model — a multimodal LLM designed for speech recognition — as the baseline.

    ### Step 3: Load the ASR Model

    The model `Qwen/Qwen3-ASR-1.7B-hf` is loaded from Hugging Face with the following configuration:
    - **Precision:** `bfloat16` for memory efficiency on GPU
    - **Device:** CUDA GPU
    - **Mode:** Evaluation (`.eval()`)

    Both the processor (`AutoProcessor`) and the model (`AutoModelForMultimodalLM`) are loaded.

    ### Step 4: Prepare Evaluation Data

    Builds an `eval_df` DataFrame by:
    1. Reading `mix_metadata.csv` for each noise type (stationary & nonstationary).
    2. Filtering to test-split utterances only.
    3. Joining with `prompts.txt` to get ground-truth transcripts.
    4. Collecting: audio file path, utterance ID, reference text, SNR level, and noise category.

    The resulting DataFrame is grouped by noise type × SNR to show the evaluation distribution.
    """)
    return


@app.cell
def load_asr_model():
    import torch
    from transformers import AutoProcessor, AutoModelForMultimodalLM

    _asr_model_id = "Qwen/Qwen3-ASR-1.7B-hf"

    asr_processor = AutoProcessor.from_pretrained(_asr_model_id)
    asr_model = AutoModelForMultimodalLM.from_pretrained(_asr_model_id, dtype=torch.bfloat16).to("cuda")
    asr_model.eval()

    print(f"Loaded {_asr_model_id}")
    print(f"Device: {asr_model.device} | dtype: {asr_model.dtype}")
    return AutoModelForMultimodalLM, asr_model, asr_processor, torch


@app.cell
def _qwen3_ft_md(mo):
    mo.md(r"""
    ### Step 2.5: Fine-tuning Qwen3-ASR-1.7B with LoRA

    This cell fine-tunes the **Qwen3-ASR-1.7B** baseline model on the VIVOS Noisy v2 training set (~23,320 utterances) using **PEFT LoRA** (Low-Rank Adaptation) for parameter-efficient transfer learning.

    #### LoRA Configuration

    | Parameter | Value |
    |---|---|
    | LoRA rank (r) | 16 |
    | LoRA alpha | 32 |
    | Scaling factor (alpha / r) | 2 |
    | LoRA dropout | 0.05 |
    | Bias | `"none"` (no bias trained) |
    | Task type | `CAUSAL_LM` |
    | Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |

    #### Training Hyperparameters

    | Hyperparameter | Value |
    |---|---|
    | Optimizer | AdamW |
    | Learning rate | 1e-4 |
    | Per-device batch size | 4 |
    | Gradient accumulation steps | 4 |
    | Effective batch size | 16 |
    | Max training steps | 500 |
    | Max epochs | 5 (early-stopped by max_steps or early stopping) |
    | Precision | `bfloat16` |
    | Data loader workers | 0 (collator closure not picklable) |
    | Pin memory | `True` |

    #### Early Stopping Configuration

    | Parameter | Value |
    |---|---|
    | Validation split | 10% of training set (random, seed=42) |
    | Evaluation frequency | Every 50 optimizer steps |
    | Patience | 3 (consecutive evaluations without improvement) |
    | Min delta | 1e-4 (minimum loss decrease to count as improvement) |
    | Best model saving | Only LoRA adapter weights (`lora_*` keys) saved at best validation loss |
    | Restore on stop | Best adapter weights restored before final `save_pretrained` |

    #### Training Process

    1. If a previous LoRA run left a stale `peft_config` on the base model, it is cleaned up before re-applying.
    2. LoRA adapters are injected into the model's attention and MLP projection layers via `get_peft_model`.
    3. All base model parameters are frozen; only LoRA adapter weights (19.8M / 2.06B = 0.96%) are trainable.
    4. Training data is split 90/10 into train and validation sets for early stopping.
    5. Training uses a custom data collator (`make_asr_collator`) that:
       - Builds the chat-template prompt prefix via `processor.apply_chat_template` + `language Vietnamese<asr_text>`.
       - Appends the reference transcript + EOS token.
       - Masks the prefix tokens in `labels` with `-100` so the loss is computed only on the transcript tokens.
    6. Loss is averaged over gradient accumulation steps before each optimizer step.
    7. Every 50 steps, the model is evaluated on the validation set under `torch.inference_mode()`:
       - If validation loss improves by more than `min_delta`, the LoRA adapter state is saved as the best checkpoint.
       - If no improvement for `patience` consecutive evaluations, training stops early.
    8. After training (or early stop), the best LoRA adapter weights are restored before saving to `kaggle_output/qwen3_asr_lora/`.

    #### Caching & Idempotency

    - If `adapter_config.json` already exists at the output path, training is **skipped** and the adapter is loaded via `PeftModel.from_pretrained` instead.

    After fine-tuning, `asr_model` has the LoRA adapters applied — subsequent evaluation cells will use the fine-tuned model.
    """)
    return


@app.cell
def train_qwen3_asr(
    ASRTrainDataset,
    TRAIN_SEED,
    asr_model,
    asr_processor,
    evaluate_val_wer_breakdown,
    kaggle_output_dir,
    make_asr_collator,
    os,
    sample_stratified_val,
    seed_everything,
    split_by_speaker,
    torch,
    train_df,
):
    from peft import LoraConfig as _LoraConfig, get_peft_model as _get_peft_model, TaskType as _TaskType, PeftModel as _PeftModel
    from torch.utils.data import DataLoader as _DataLoader
    from transformers import get_cosine_schedule_with_warmup as _get_cosine_schedule

    # Hậu tố _s42 để chạy tái lập hoàn toàn với seed cố định
    qwen3_ft_adapter_dir = os.path.join(kaggle_output_dir, f"qwen3_asr_lora_v3_r8_lr1e5_s{TRAIN_SEED}")

    if os.path.exists(os.path.join(qwen3_ft_adapter_dir, "adapter_config.json")):
        print(f"LoRA adapter already exists at {qwen3_ft_adapter_dir}, loading.")
        _ft_model = _PeftModel.from_pretrained(asr_model, qwen3_ft_adapter_dir)
        _ft_model.eval()
        asr_model.eval()
    else:
        seed_everything(TRAIN_SEED)

        _base = asr_model
        if isinstance(_base, _PeftModel):
            _base = _base.unload()
        elif hasattr(_base, "peft_config"):
            delattr(_base, "peft_config")

        _lora_config = _LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type=_TaskType.CAUSAL_LM,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        _ft_model = _get_peft_model(_base, _lora_config)
        _ft_model.print_trainable_parameters()

        _batch_size = 4
        _grad_accum = 4
        _max_steps = 500
        _warmup_steps = 50
        _lr = 1e-5
        _weight_decay = 0.01
        _max_grad_norm = 1.0

        _eval_steps = 50
        _patience = 3
        _min_delta = 0.002
        _max_snr0_regress = 0.005

        _train_split, _val_df = split_by_speaker(train_df, val_ratio=0.1, seed=TRAIN_SEED)
        _val_eval_df = sample_stratified_val(_val_df, max_per_group=100, seed=TRAIN_SEED)
        print(
            f"[Qwen3-ASR | seed={TRAIN_SEED}] Train: {len(_train_split)} utts ({_train_split['speaker_id'].nunique()} spk) | "
            f"Val WER subset: {len(_val_eval_df)} utts (0 dB: {(_val_eval_df['snr'] == 0.0).sum()})"
        )

        _best_val_wer, _base_snr0_wer = evaluate_val_wer_breakdown(
            _base, _ft_model, asr_processor, _val_eval_df, batch_size=16
        )
        _best_state = {k: v.cpu().clone() for k, v in _ft_model.state_dict().items() if "lora_" in k}
        _patience_counter = 0
        print(
            f"  [val] step 0 (zero-shot) | val_WER: {_best_val_wer * 100:.2f}% | "
            f"val_WER@0dB: {_base_snr0_wer * 100:.2f}% ★"
        )

        _collate_fn = make_asr_collator(asr_processor)
        _loader_gen = torch.Generator().manual_seed(TRAIN_SEED)
        _train_loader = _DataLoader(
            ASRTrainDataset(_train_split),
            batch_size=_batch_size,
            shuffle=True,
            generator=_loader_gen,
            collate_fn=_collate_fn,
            num_workers=0,
            pin_memory=True,
        )

        _trainable_params = [p for p in _ft_model.parameters() if p.requires_grad]
        _optimizer = torch.optim.AdamW(_trainable_params, lr=_lr, weight_decay=_weight_decay)
        _scheduler = _get_cosine_schedule(
            _optimizer, num_warmup_steps=_warmup_steps, num_training_steps=_max_steps
        )

        _ft_model.train()
        _step = 0
        _accum_count = 0
        _running_loss = 0.0
        _stop = False

        for _epoch in range(5):
            for _batch in _train_loader:
                _batch = {
                    k: (v.to("cuda", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda"))
                    if isinstance(v, torch.Tensor) else v
                    for k, v in _batch.items()
                }
                _loss = _ft_model(**_batch).loss / _grad_accum
                _loss.backward()
                _running_loss += _loss.item()
                _accum_count += 1

                if _accum_count >= _grad_accum:
                    torch.nn.utils.clip_grad_norm_(_trainable_params, _max_grad_norm)
                    _optimizer.step()
                    _scheduler.step()
                    _optimizer.zero_grad()
                    _accum_count = 0
                    _step += 1

                    if _step % 10 == 0:
                        _avg_loss = _running_loss / 10.0
                        _cur_lr = _scheduler.get_last_lr()[0]
                        print(f"  Epoch {_epoch} Step {_step}/{_max_steps} | loss: {_avg_loss:.4f} | lr: {_cur_lr:.2e}")
                        _running_loss = 0.0

                    if _step % _eval_steps == 0:
                        _val_wer, _val_snr0_wer = evaluate_val_wer_breakdown(
                            _base, _ft_model, asr_processor, _val_eval_df, batch_size=16
                        )
                        _snr0_ok = (_val_snr0_wer <= _base_snr0_wer + _max_snr0_regress)
                        if (_val_wer < _best_val_wer - _min_delta) and _snr0_ok:
                            _best_val_wer = _val_wer
                            _patience_counter = 0
                            _best_state = {k: v.cpu().clone() for k, v in _ft_model.state_dict().items() if "lora_" in k}
                            print(
                                f"  [val] step {_step} | val_WER: {_val_wer * 100:.2f}% | "
                                f"val_WER@0dB: {_val_snr0_wer * 100:.2f}% | best: {_best_val_wer * 100:.2f}% ★"
                            )
                        else:
                            _patience_counter += 1
                            _reason = " [rejected: 0dB regressed]" if not _snr0_ok else ""
                            print(
                                f"  [val] step {_step} | val_WER: {_val_wer * 100:.2f}% | "
                                f"val_WER@0dB: {_val_snr0_wer * 100:.2f}% | "
                                f"best: {_best_val_wer * 100:.2f}% (patience {_patience_counter}/{_patience}){_reason}"
                            )
                        if _patience_counter >= _patience:
                            print(f"  Early stopping at step {_step} (best val_WER: {_best_val_wer * 100:.2f}%)")
                            _stop = True
                            break

                    if _step >= _max_steps:
                        break
            if _stop or _step >= _max_steps:
                break

        _ft_model.load_state_dict(
            {k: v.to(_ft_model.device) for k, v in _best_state.items()},
            strict=False,
        )
        os.makedirs(qwen3_ft_adapter_dir, exist_ok=True)
        _ft_model.save_pretrained(qwen3_ft_adapter_dir)
        _ft_model.eval()
        asr_model.eval()
        print(f"Saved best Qwen3-ASR adapter (val_WER={_best_val_wer * 100:.2f}%) to {qwen3_ft_adapter_dir}")

    return (qwen3_ft_adapter_dir,)


@app.cell
def prepare_eval_data(dataset_dir, os, vivos_dataset_root, vivos_noise_dirs):
    import pandas as pd

    _eval_rows = []

    for _noise_type in vivos_noise_dirs:
        _base = os.path.join(dataset_dir, vivos_dataset_root, vivos_noise_dirs[_noise_type])
        # Load metadata (only test rows)
        _meta = pd.read_csv(os.path.join(_base, "mix_metadata.csv"))
        _test_meta = _meta[_meta["utterance"].str.startswith("test/")].copy()
        # Load ground-truth prompts
        with open(os.path.join(_base, "test", "prompts.txt"), "r", encoding="utf-8") as _f:
            _prompts = dict(_line.strip().split(" ", 1) for _line in _f if _line.strip())
        # Build evaluation rows
        for _, _row in _test_meta.iterrows():
            _utt_path = _row["utterance"]  # e.g. test/waves/VIVOSDEV01/VIVOSDEV01_R002.wav
            _utt_id = os.path.splitext(os.path.basename(_utt_path))[0]
            _wav_path = os.path.join(_base, _utt_path)
            _ref = _prompts.get(_utt_id, "")
            if not _ref or not os.path.exists(_wav_path):
                continue
            _eval_rows.append({
                "noise_type": _noise_type,
                "utt_id": _utt_id,
                "wav_path": _wav_path,
                "reference": _ref,
                "snr": _row["snr_db_300_3400Hz"],
                "noise_category": _row["noise_category"],
            })

    eval_df = pd.DataFrame(_eval_rows)
    print(f"Evaluation set: {len(eval_df)} utterances")
    print(f"\nBreakdown by noise type x SNR:")
    print(eval_df.groupby(["noise_type", "snr"]).size().to_string())
    print(f"\nNoise categories:")
    for _nt in eval_df["noise_type"].unique():
        _cats = sorted(eval_df[eval_df["noise_type"] == _nt]["noise_category"].unique())
        print(f"  {_nt}: {_cats}")
    return eval_df, pd


@app.cell
def _(mo):
    mo.md(r"""
    ### Step 5: Running Qwen3-ASR Inference

    The cell below runs Qwen3-ASR inference on all evaluation utterances in **batches of 16**.

    **Inference flow per batch:**
    1. Load audio arrays with `soundfile`.
    2. Process via `asr_processor.apply_transcription_request()` with a Vietnamese language tag (`"vi"`).
    3. Generate transcriptions with `asr_model.generate()` under `torch.inference_mode()` (no gradient tracking).
    4. Decode the generated token IDs back to text strings.

    **Caching:** Predictions are saved to `asr_predictions.json`. On re-runs, the cache is checked first — if it contains the correct number of predictions, inference is skipped entirely. The prediction computation is also wrapped in `mo.persistent_cache` for marimo-level caching.

    A sample of 5 predictions vs. references is printed for quick sanity-checking.
    """)
    return


@app.cell
def run_asr_inference(
    asr_model,
    asr_processor,
    eval_df,
    kaggle_output_dir,
    make_cache_key,
    os,
    qwen3_ft_adapter_dir,
    torch,
):
    import json
    import soundfile as sf

    assert os.path.exists(
        os.path.join(qwen3_ft_adapter_dir, "adapter_config.json")
    ), "Qwen3-ASR LoRA adapter not found — run train_qwen3_asr first"

    _cache_key = make_cache_key(eval_df, tag="qwen3_ft", adapter_dir=qwen3_ft_adapter_dir)
    _pred_cache = os.path.join(kaggle_output_dir, f"qwen3_asr_predictions_{_cache_key}.json")
    _expected_keys = [
        (str(_r["noise_type"]), str(_r["utt_id"]), float(_r["snr"]))
        for _, _r in eval_df.iterrows()
    ]

    asr_predictions = None
    if os.path.exists(_pred_cache):
        with open(_pred_cache, "r", encoding="utf-8") as _f:
            _records = json.load(_f)
        _cached_keys = [(str(_x["noise_type"]), str(_x["utt_id"]), float(_x["snr"])) for _x in _records]
        if _cached_keys == _expected_keys:
            asr_predictions = [_x["prediction"] for _x in _records]
            print(f"Loaded {len(asr_predictions)} verified predictions from {_pred_cache}")

    if asr_predictions is None:
        _batch_size = 16
        _total = len(eval_df)
        asr_model.eval()
        asr_predictions = []
        for _start in range(0, _total, _batch_size):
            _batch_df = eval_df.iloc[_start:_start + _batch_size]
            _audios = [sf.read(_row["wav_path"])[0] for _, _row in _batch_df.iterrows()]
            _inputs = asr_processor.apply_transcription_request(
                audio=_audios,
                language=["vi"] * len(_audios),
            ).to(asr_model.device, torch.bfloat16)
            with torch.inference_mode():
                _output_ids = asr_model.generate(**_inputs, max_new_tokens=256, do_sample=False)
            _gen_ids = _output_ids[:, _inputs["input_ids"].shape[1]:]
            asr_predictions.extend(
                asr_processor.decode(_gen_ids, return_format="transcription_only")
            )
            _done = min(_start + _batch_size, _total)
            if (_start // _batch_size) % 10 == 0 or _done == _total:
                print(f"  Qwen3-ASR processed {_done}/{_total} ...")

        _records = [
            {
                "noise_type": str(_r["noise_type"]),
                "utt_id": str(_r["utt_id"]),
                "snr": float(_r["snr"]),
                "prediction": _p,
            }
            for (_, _r), _p in zip(eval_df.iterrows(), asr_predictions)
        ]
        with open(_pred_cache, "w", encoding="utf-8") as _f:
            json.dump(_records, _f, ensure_ascii=False)
        print(f"Saved {len(asr_predictions)} predictions to {_pred_cache}")
    return asr_predictions, json, sf


@app.cell
def _(mo):
    mo.md(r"""
    ### Step 6: Computing WER & CER for Qwen3-ASR

    The cell below computes **Word Error Rate (WER)** and **Character Error Rate (CER)** for the Qwen3-ASR baseline using the `jiwer` library.

    **Process:**
    1. Text normalization: lowercase + strip trailing punctuation (`.,!?;:`).
    2. Per-utterance error decomposition: counts of substitutions, deletions, and insertions at both word and character levels via `jiwer.process_words()` and `jiwer.process_characters()`.
    3. Aggregation: sums error counts across groups to compute group-level WER/CER.

    Results are broken down by:
    - **Noise type** (stationary vs. nonstationary)
    - **SNR level** (0 dB, 5 dB, 10 dB)
    - Plus an **Overall** row per noise type.

    The detailed per-noise-category breakdown follows in the next cell.
    """)
    return


@app.cell
def compute_wer_cer(
    CER_INCLUDE_SPACES,
    asr_predictions,
    eval_df,
    mo,
    score_utterances_df,
):
    import jiwer

    eval_results, asr_results = score_utterances_df(
        eval_df, asr_predictions, cer_include_spaces=CER_INCLUDE_SPACES
    )

    mo.md(
        f"## ASR Evaluation Results — Qwen3-ASR-1.7B on VIVOS v3 (CER include spaces = `{CER_INCLUDE_SPACES}`)\n\n"
        + asr_results.to_markdown(index=False)
    )
    return asr_results, eval_results


@app.cell
def category_breakdown(eval_results, mo, pd):
    _cat_rows = []
    for _nt in ("vivos_stationary", "vivos_nonstationary"):
        for _snr in (0.0, 5.0, 10.0):
            for _cat in sorted(eval_results[eval_results["noise_type"] == _nt]["noise_category"].unique()):
                _g = eval_results[
                    (eval_results["noise_type"] == _nt)
                    & (eval_results["snr"] == _snr)
                    & (eval_results["noise_category"] == _cat)
                ]
                if len(_g) == 0:
                    continue
                _tot_ref_w = _g["w_sub"].sum() + _g["w_del"].sum() + _g["w_hits"].sum()
                _tot_ref_c = _g["c_sub"].sum() + _g["c_del"].sum() + _g["c_hits"].sum()
                _wer = (_g["w_sub"].sum() + _g["w_del"].sum() + _g["w_ins"].sum()) / _tot_ref_w if _tot_ref_w else 0.0
                _cer = (_g["c_sub"].sum() + _g["c_del"].sum() + _g["c_ins"].sum()) / _tot_ref_c if _tot_ref_c else 0.0
                _cat_rows.append({
                    "noise_type": _nt,
                    "noise_category": _cat,
                    "snr_db": int(_snr),
                    "n_utt": len(_g),
                    "WER": round(_wer, 4),
                    "CER": round(_cer, 4),
                    "w_sub": int(_g["w_sub"].sum()),
                    "w_del": int(_g["w_del"].sum()),
                    "w_ins": int(_g["w_ins"].sum()),
                    "c_sub": int(_g["c_sub"].sum()),
                    "c_del": int(_g["c_del"].sum()),
                    "c_ins": int(_g["c_ins"].sum()),
                })

    category_results = pd.DataFrame(_cat_rows)
    mo.md(
        "## Detailed Breakdown by Noise Category — Qwen3-ASR\n\n"
        + category_results.to_markdown(index=False)
    )
    return (category_results,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 🧠 Part 3: Mega-ASR — LoRA-Enhanced Model

    **Mega-ASR** enhances the Qwen3-ASR-1.7B base model with a **LoRA (Low-Rank Adaptation) adapter** trained for improved robustness to noisy speech. The adapter is applied via the `LoRADeltaSwitch` mechanism from the [Mega-ASR GitHub repository](https://github.com/xzf-thu/Mega-ASR).

    ### Step 7: Mega-ASR Setup

    1. **Clone the repository** — `git clone` the Mega-ASR repo to obtain the `LoRADeltaSwitch` source code.
    2. **Install `peft`** — The Hugging Face PEFT library is required for adapter loading.
    3. **Download adapter weights** — Fetch from Hugging Face (`zhifeixie/Mega-ASR`), including `mega-asr-merged/` and `audio_quality_router/` directories.

    ### Step 8: Load Mega-ASR Model

    A **fresh copy** of Qwen3-ASR-1.7B is loaded (separate from the baseline `asr_model`), and the LoRA adapter is applied using a custom `HFLoRADeltaSwitch` class.

    **Key adaptation — `HFLoRADeltaSwitch`:**
    The original `LoRADeltaSwitch` from Mega-ASR expects `qwen_asr` module names (e.g., `thinker.*`). The `HFLoRADeltaSwitch` subclass remaps these to Hugging Face model module names:
    - `thinker.audio_tower.*` → `model.audio_tower.*`
    - `thinker.model.layers.*` → `model.language_model.layers.*`
    - `thinker.layers.*` → `model.language_model.layers.*`

    A monkey-patch is also applied to `torch.utils._pytree.register_pytree_node` to suppress duplicate registration errors caused by version differences between `qwen_asr` and `transformers`.
    """)
    return


@app.cell
def mega_asr_setup(os, subprocess):
    # Setup Mega-ASR: clone repo, install peft, download adapter weights
    import sys as _sys
    import importlib.util as _iu

    _mega_repo = "Mega-ASR"
    mega_ckpt_dir = os.path.join(_mega_repo, "ckpt", "Mega-ASR")
    os.makedirs(mega_ckpt_dir, exist_ok=True)

    # Clone the Mega-ASR GitHub repository (for LoRADeltaSwitch source code)
    if not os.path.exists(_mega_repo):
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/xzf-thu/Mega-ASR.git", _mega_repo],
            check=True,
        )
        print(f"Cloned Mega-ASR repo to {_mega_repo}/")
    else:
        print(f"Mega-ASR repo already exists at {_mega_repo}/")

    # peft (used by LoRADeltaSwitch for adapter loading) is declared in the
    # notebook dependencies, so it is already importable. Never pip-install into the
    # live environment from a cell: rewriting site-packages mid-session can leave
    # already-imported modules (sympy/torch) in a corrupt, un-importable state.
    if _iu.find_spec("peft") is None:
        raise ModuleNotFoundError(
            "peft is not installed. Add it to the notebook's declared dependencies "
            "and restart, rather than installing it at runtime."
        )
    print("peft already installed")

    # Download Mega-ASR adapter weights (skip if already present)
    _adapter_file = os.path.join(mega_ckpt_dir, "mega-asr-merged", "adapter_model.safetensors")
    if os.path.exists(_adapter_file):
        print(f"Adapter weights already present at {mega_ckpt_dir}/, skipping download.")
    else:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id="zhifeixie/Mega-ASR",
            local_dir=mega_ckpt_dir,
            allow_patterns=["mega-asr-merged/*", "audio_quality_router/*"],
        )
        print(f"Downloaded Mega-ASR adapter weights to {mega_ckpt_dir}/")

    # Show downloaded files
    for _root, _dirs, _files in os.walk(os.path.join(mega_ckpt_dir, "mega-asr-merged")):
        for _f in _files:
            if not _f.startswith("."):
                _path = os.path.join(_root, _f)
                _size = os.path.getsize(_path)
                print(f"  mega-asr-merged/{_f}: {_size / 1024:.1f} KB")
    for _root, _dirs, _files in os.walk(os.path.join(mega_ckpt_dir, "audio_quality_router")):
        for _f in _files:
            if not _f.startswith("."):
                _path = os.path.join(_root, _f)
                _size = os.path.getsize(_path)
                print(f"  audio_quality_router/{_f}: {_size / 1024:.1f} KB")
    return (mega_ckpt_dir,)


@app.cell
def load_mega_asr(AutoModelForMultimodalLM, mega_ckpt_dir, os, torch):
    import importlib.util as _iu
    import torch.utils._pytree as _pytree

    _orig_pytree_reg = _pytree.register_pytree_node
    def _safe_pytree_reg(cls, flatten_fn, unflatten_fn, *, flatten_with_keys_fn=None, **kwargs):
        try:
            if flatten_with_keys_fn is not None:
                return _orig_pytree_reg(cls, flatten_fn, unflatten_fn, flatten_with_keys_fn=flatten_with_keys_fn, **kwargs)
            return _orig_pytree_reg(cls, flatten_fn, unflatten_fn, **kwargs)
        except ValueError:
            pass
    _pytree.register_pytree_node = _safe_pytree_reg

    _lora_path = os.path.join("Mega-ASR", "src", "MegaASR", "model", "utils", "lora_switch.py")
    _spec = _iu.spec_from_file_location("lora_switch_mod", _lora_path)
    _lora_mod = _iu.module_from_spec(_spec)
    _spec.loader.exec_module(_lora_mod)
    _LoRADeltaSwitch = _lora_mod.LoRADeltaSwitch


    # qwen_asr names the two AudioTower output projections "proj1"/"proj2"; the HF
    # transformers Qwen3-ASR implementation calls the same Linears
    # "multi_modal_projector.linear_1"/"linear_2". The prefix heuristics below cannot
    # derive that rename, so map it explicitly (checked against weight shapes).
    _HF_MODULE_ALIASES = {
        "thinker.audio_tower.proj1": "model.multi_modal_projector.linear_1",
        "thinker.audio_tower.proj2": "model.multi_modal_projector.linear_2",
    }


    class HFLoRADeltaSwitch(_LoRADeltaSwitch):
        @staticmethod
        def _module_name_candidates(name):
            candidates = _LoRADeltaSwitch._module_name_candidates(name)
            _hf_name = name
            for _prefix in ("base_model.model.", "base_model.", "model."):
                if _hf_name.startswith(_prefix):
                    _hf_name = _hf_name[len(_prefix):]
                    break
            if _hf_name.startswith("thinker.audio_tower."):
                candidates.append("model." + _hf_name[len("thinker."):])
            if _hf_name.startswith("thinker.model."):
                candidates.append("model.language_model." + _hf_name[len("thinker.model."):])
            if _hf_name.startswith("thinker.layers."):
                candidates.append("model.language_model." + _hf_name[len("thinker."):])
            if _hf_name in _HF_MODULE_ALIASES:
                candidates.append(_HF_MODULE_ALIASES[_hf_name])
            for _c in list(candidates):
                if _c.startswith("model."):
                    candidates.append(_c[len("model."):])
            return list(dict.fromkeys(candidates))


    mega_model = AutoModelForMultimodalLM.from_pretrained(
        "Qwen/Qwen3-ASR-1.7B-hf", dtype=torch.bfloat16
    ).to("cuda")
    mega_model.eval()

    mega_lora_switch = HFLoRADeltaSwitch(keep_delta_on_gpu=True)
    mega_lora_switch.add_adapter(
        parent_module=mega_model,
        adapter_dir=os.path.join(mega_ckpt_dir, "mega-asr-merged"),
        name="mega_asr",
    )
    # Xác nhận đã ánh xạ và gắn đủ 655 delta như trong vivos_noisy_v3_Eval.ipynb
    assert len(mega_lora_switch.items) == 655, (
        f"Expected 655 Mega-ASR LoRA deltas, got {len(mega_lora_switch.items)} — "
        "check HFLoRADeltaSwitch module name mapping!"
    )
    mega_lora_switch.set_active(True)
    print(f"Mega-ASR LoRA verified: {len(mega_lora_switch.items)}/655 deltas active.")
    return (mega_model,)


@app.cell
def _mega_ft_md(mo):
    mo.md(r"""
    ### Step 8.5: Fine-tuning Mega-ASR with LoRA

    This cell fine-tunes the **Mega-ASR** model (Qwen3-ASR-1.7B + existing Mega-ASR LoRA adapter applied via `LoRADeltaSwitch`) on the VIVOS Noisy v2 training set (~23,320 utterances) using an **additional** PEFT LoRA adapter for task-specific adaptation to noisy Vietnamese speech.

    #### LoRA Configuration

    | Parameter | Value |
    |---|---|
    | LoRA rank (r) | 16 |
    | LoRA alpha | 32 |
    | Scaling factor (alpha / r) | 2 |
    | LoRA dropout | 0.05 |
    | Bias | `"none"` (no bias trained) |
    | Task type | `CAUSAL_LM` |
    | Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |

    #### Training Hyperparameters

    | Hyperparameter | Value |
    |---|---|
    | Optimizer | AdamW |
    | Learning rate | 1e-4 |
    | Per-device batch size | 4 |
    | Gradient accumulation steps | 4 |
    | Effective batch size | 16 |
    | Max training steps | 500 |
    | Max epochs | 5 (early-stopped by max_steps or early stopping) |
    | Precision | `bfloat16` |
    | Data loader workers | 0 (collator closure not picklable) |
    | Pin memory | `True` |

    #### Early Stopping Configuration

    | Parameter | Value |
    |---|---|
    | Validation split | 10% of training set (random, seed=42) |
    | Evaluation frequency | Every 50 optimizer steps |
    | Patience | 3 (consecutive evaluations without improvement) |
    | Min delta | 1e-4 (minimum loss decrease to count as improvement) |
    | Best model saving | Only LoRA adapter weights (`lora_*` keys) saved at best validation loss |
    | Restore on stop | Best adapter weights restored before final `save_pretrained` |

    #### Training Process

    1. The `mega_model` already has the Mega-ASR LoRA adapter applied via `LoRADeltaSwitch` (from the `load_mega_asr` cell), which merges delta weights directly into the base model parameters.
    2. If a previous fine-tuning run left a stale `peft_config`, it is cleaned up (via `unload` for `PeftModel` wrappers, or `delattr` for in-place `peft_config` attributes).
    3. A **new** PEFT LoRA adapter is injected on top of the enhanced model via `get_peft_model`.
    4. All existing parameters (base + Mega-ASR deltas) are frozen; only the new LoRA adapter weights are trainable.
    5. Training data is split 90/10 into train and validation sets for early stopping.
    6. Training uses the same custom data collator (`make_asr_collator`) and training loop as the Qwen3-ASR fine-tuning cell.
    7. Loss is averaged over gradient accumulation steps before each optimizer step.
    8. Every 50 steps, the model is evaluated on the validation set under `torch.inference_mode()`:
       - If validation loss improves by more than `min_delta`, the LoRA adapter state is saved as the best checkpoint.
       - If no improvement for `patience` consecutive evaluations, training stops early.
    9. After training (or early stop), the best LoRA adapter weights are restored before saving to `kaggle_output/mega_asr_ft_lora/`.

    #### Caching & Idempotency

    - If `adapter_config.json` already exists at the output path, training is **skipped** and the adapter is loaded via `PeftModel.from_pretrained` instead.

    After fine-tuning, `mega_model` has both the original Mega-ASR delta weights and the new fine-tuning adapter applied — subsequent evaluation cells will use the fine-tuned model.
    """)
    return


@app.cell
def train_mega_asr(
    ASRTrainDataset,
    TRAIN_SEED,
    asr_processor,
    evaluate_val_wer_breakdown,
    kaggle_output_dir,
    make_asr_collator,
    mega_model,
    os,
    sample_stratified_val,
    seed_everything,
    split_by_speaker,
    torch,
    train_df,
):
    from peft import LoraConfig as _LoraConfig, get_peft_model as _get_peft_model, TaskType as _TaskType, PeftModel as _PeftModel
    from torch.utils.data import DataLoader as _DataLoader
    from transformers import get_cosine_schedule_with_warmup as _get_cosine_schedule

    # Đồng bộ hoàn toàn siêu tham số, tiêu chí dừng và seed với train_qwen3_asr
    mega_ft_lora_adapter_dir = os.path.join(kaggle_output_dir, f"mega_asr_ft_lora_v3_r8_lr1e5_s{TRAIN_SEED}")

    if os.path.exists(os.path.join(mega_ft_lora_adapter_dir, "adapter_config.json")):
        print(f"LoRA adapter already exists at {mega_ft_lora_adapter_dir}, loading.")
        _ft_model = _PeftModel.from_pretrained(mega_model, mega_ft_lora_adapter_dir)
        _ft_model.eval()
        mega_model.eval()
    else:
        seed_everything(TRAIN_SEED)

        _base = mega_model
        if isinstance(_base, _PeftModel):
            _base = _base.unload()
        elif hasattr(_base, "peft_config"):
            delattr(_base, "peft_config")

        _lora_config = _LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type=_TaskType.CAUSAL_LM,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        _ft_model = _get_peft_model(_base, _lora_config)
        _ft_model.print_trainable_parameters()

        _batch_size = 4
        _grad_accum = 4
        _max_steps = 500
        _warmup_steps = 50
        _lr = 1e-5
        _weight_decay = 0.01
        _max_grad_norm = 1.0

        _eval_steps = 50
        _patience = 3
        _min_delta = 0.002
        _max_snr0_regress = 0.005

        _train_split, _val_df = split_by_speaker(train_df, val_ratio=0.1, seed=TRAIN_SEED)
        _val_eval_df = sample_stratified_val(_val_df, max_per_group=100, seed=TRAIN_SEED)
        print(
            f"[Mega-ASR | seed={TRAIN_SEED}] Train: {len(_train_split)} utts ({_train_split['speaker_id'].nunique()} spk) | "
            f"Val WER subset: {len(_val_eval_df)} utts (0 dB: {(_val_eval_df['snr'] == 0.0).sum()})"
        )

        _best_val_wer, _base_snr0_wer = evaluate_val_wer_breakdown(
            _base, _ft_model, asr_processor, _val_eval_df, batch_size=16
        )
        _best_state = {k: v.cpu().clone() for k, v in _ft_model.state_dict().items() if "lora_" in k}
        _patience_counter = 0
        print(
            f"  [val] step 0 (Mega-ASR zero-shot) | val_WER: {_best_val_wer * 100:.2f}% | "
            f"val_WER@0dB: {_base_snr0_wer * 100:.2f}% ★"
        )

        _collate_fn = make_asr_collator(asr_processor)
        _loader_gen = torch.Generator().manual_seed(TRAIN_SEED)
        _train_loader = _DataLoader(
            ASRTrainDataset(_train_split),
            batch_size=_batch_size,
            shuffle=True,
            generator=_loader_gen,
            collate_fn=_collate_fn,
            num_workers=0,
            pin_memory=True,
        )

        _trainable_params = [p for p in _ft_model.parameters() if p.requires_grad]
        _optimizer = torch.optim.AdamW(_trainable_params, lr=_lr, weight_decay=_weight_decay)
        _scheduler = _get_cosine_schedule(
            _optimizer, num_warmup_steps=_warmup_steps, num_training_steps=_max_steps
        )

        _ft_model.train()
        _step = 0
        _accum_count = 0
        _running_loss = 0.0
        _stop = False

        for _epoch in range(5):
            for _batch in _train_loader:
                _batch = {
                    k: (v.to("cuda", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda"))
                    if isinstance(v, torch.Tensor) else v
                    for k, v in _batch.items()
                }
                _loss = _ft_model(**_batch).loss / _grad_accum
                _loss.backward()
                _running_loss += _loss.item()
                _accum_count += 1

                if _accum_count >= _grad_accum:
                    torch.nn.utils.clip_grad_norm_(_trainable_params, _max_grad_norm)
                    _optimizer.step()
                    _scheduler.step()
                    _optimizer.zero_grad()
                    _accum_count = 0
                    _step += 1

                    if _step % 10 == 0:
                        _avg_loss = _running_loss / 10.0
                        _cur_lr = _scheduler.get_last_lr()[0]
                        print(f"  Epoch {_epoch} Step {_step}/{_max_steps} | loss: {_avg_loss:.4f} | lr: {_cur_lr:.2e}")
                        _running_loss = 0.0

                    if _step % _eval_steps == 0:
                        _val_wer, _val_snr0_wer = evaluate_val_wer_breakdown(
                            _base, _ft_model, asr_processor, _val_eval_df, batch_size=16
                        )
                        _snr0_ok = (_val_snr0_wer <= _base_snr0_wer + _max_snr0_regress)
                        if (_val_wer < _best_val_wer - _min_delta) and _snr0_ok:
                            _best_val_wer = _val_wer
                            _patience_counter = 0
                            _best_state = {k: v.cpu().clone() for k, v in _ft_model.state_dict().items() if "lora_" in k}
                            print(
                                f"  [val] step {_step} | val_WER: {_val_wer * 100:.2f}% | "
                                f"val_WER@0dB: {_val_snr0_wer * 100:.2f}% | best: {_best_val_wer * 100:.2f}% ★"
                            )
                        else:
                            _patience_counter += 1
                            _reason = " [rejected: 0dB regressed]" if not _snr0_ok else ""
                            print(
                                f"  [val] step {_step} | val_WER: {_val_wer * 100:.2f}% | "
                                f"val_WER@0dB: {_val_snr0_wer * 100:.2f}% | "
                                f"best: {_best_val_wer * 100:.2f}% (patience {_patience_counter}/{_patience}){_reason}"
                            )
                        if _patience_counter >= _patience:
                            print(f"  Early stopping at step {_step} (best val_WER: {_best_val_wer * 100:.2f}%)")
                            _stop = True
                            break

                    if _step >= _max_steps:
                        break
            if _stop or _step >= _max_steps:
                break

        _ft_model.load_state_dict(
            {k: v.to(_ft_model.device) for k, v in _best_state.items()},
            strict=False,
        )
        os.makedirs(mega_ft_lora_adapter_dir, exist_ok=True)
        _ft_model.save_pretrained(mega_ft_lora_adapter_dir)
        _ft_model.eval()
        mega_model.eval()
        print(f"Saved best Mega-ASR adapter (val_WER={_best_val_wer * 100:.2f}%) to {mega_ft_lora_adapter_dir}")

    return (mega_ft_lora_adapter_dir,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Step 9: Mega-ASR Inference & Evaluation

    The cells below follow the **same evaluation pipeline** as Qwen3-ASR, but using the LoRA-enhanced `mega_model`:

    1. **Inference** — Batched inference (batch size 16) with caching to `mega_asr_predictions.json`.
    2. **WER/CER computation** — Same normalization and error decomposition as the baseline, producing `mega_asr_results` (noise type × SNR summary) and `mega_category_results` (per-category breakdown).

    This parallel structure enables a **direct head-to-head comparison** between the base Qwen3-ASR and the LoRA-enhanced Mega-ASR under identical noise conditions.
    """)
    return


@app.cell
def run_mega_asr_inference(
    asr_processor,
    eval_df,
    json,
    kaggle_output_dir,
    make_cache_key,
    mega_ft_lora_adapter_dir,
    mega_model,
    os,
    sf,
    torch,
):
    assert os.path.exists(
        os.path.join(mega_ft_lora_adapter_dir, "adapter_config.json")
    ), "Mega-ASR LoRA adapter not found — run train_mega_asr first"

    _cache_key = make_cache_key(eval_df, tag="mega_ft", adapter_dir=mega_ft_lora_adapter_dir)
    _pred_cache = os.path.join(kaggle_output_dir, f"mega_asr_predictions_{_cache_key}.json")
    _expected_keys = [
        (str(_r["noise_type"]), str(_r["utt_id"]), float(_r["snr"]))
        for _, _r in eval_df.iterrows()
    ]

    mega_asr_predictions = None
    if os.path.exists(_pred_cache):
        with open(_pred_cache, "r", encoding="utf-8") as _f:
            _records = json.load(_f)
        _cached_keys = [(str(_x["noise_type"]), str(_x["utt_id"]), float(_x["snr"])) for _x in _records]
        if _cached_keys == _expected_keys:
            mega_asr_predictions = [_x["prediction"] for _x in _records]
            print(f"Loaded {len(mega_asr_predictions)} verified Mega-ASR predictions from {_pred_cache}")

    if mega_asr_predictions is None:
        _batch_size = 16
        _total = len(eval_df)
        mega_model.eval()
        mega_asr_predictions = []
        for _start in range(0, _total, _batch_size):
            _batch_df = eval_df.iloc[_start:_start + _batch_size]
            _audios = [sf.read(_row["wav_path"])[0] for _, _row in _batch_df.iterrows()]
            _inputs = asr_processor.apply_transcription_request(
                audio=_audios,
                language=["vi"] * len(_audios),
            ).to(mega_model.device, torch.bfloat16)
            with torch.inference_mode():
                _output_ids = mega_model.generate(**_inputs, max_new_tokens=256, do_sample=False)
            _gen_ids = _output_ids[:, _inputs["input_ids"].shape[1]:]
            mega_asr_predictions.extend(
                asr_processor.decode(_gen_ids, return_format="transcription_only")
            )
            _done = min(_start + _batch_size, _total)
            if (_start // _batch_size) % 10 == 0 or _done == _total:
                print(f"  Mega-ASR processed {_done}/{_total} ...")

        _records = [
            {
                "noise_type": str(_r["noise_type"]),
                "utt_id": str(_r["utt_id"]),
                "snr": float(_r["snr"]),
                "prediction": _p,
            }
            for (_, _r), _p in zip(eval_df.iterrows(), mega_asr_predictions)
        ]
        with open(_pred_cache, "w", encoding="utf-8") as _f:
            json.dump(_records, _f, ensure_ascii=False)
        print(f"Saved {len(mega_asr_predictions)} Mega-ASR predictions to {_pred_cache}")
    return (mega_asr_predictions,)


@app.cell
def mega_asr_wer_cer(
    CER_INCLUDE_SPACES,
    eval_df,
    mega_asr_predictions,
    mo,
    score_utterances_df,
):
    mega_eval_results, mega_asr_results = score_utterances_df(
        eval_df, mega_asr_predictions, cer_include_spaces=CER_INCLUDE_SPACES
    )

    mo.md(
        f"## Mega-ASR Evaluation Results — VIVOS v3 (CER include spaces = `{CER_INCLUDE_SPACES}`)\n\n"
        + mega_asr_results.to_markdown(index=False)
    )
    return mega_asr_results, mega_eval_results


@app.cell
def mega_asr_category_breakdown(mega_eval_results, mo, pd):
    _cat_rows = []
    for _nt in ("vivos_stationary", "vivos_nonstationary"):
        for _snr in (0.0, 5.0, 10.0):
            for _cat in sorted(mega_eval_results[mega_eval_results["noise_type"] == _nt]["noise_category"].unique()):
                _g = mega_eval_results[
                    (mega_eval_results["noise_type"] == _nt)
                    & (mega_eval_results["snr"] == _snr)
                    & (mega_eval_results["noise_category"] == _cat)
                ]
                if len(_g) == 0:
                    continue
                _tot_ref_w = _g["w_sub"].sum() + _g["w_del"].sum() + _g["w_hits"].sum()
                _tot_ref_c = _g["c_sub"].sum() + _g["c_del"].sum() + _g["c_hits"].sum()
                _wer = (_g["w_sub"].sum() + _g["w_del"].sum() + _g["w_ins"].sum()) / _tot_ref_w if _tot_ref_w else 0.0
                _cer = (_g["c_sub"].sum() + _g["c_del"].sum() + _g["c_ins"].sum()) / _tot_ref_c if _tot_ref_c else 0.0
                _cat_rows.append({
                    "noise_type": _nt,
                    "noise_category": _cat,
                    "snr_db": int(_snr),
                    "n_utt": len(_g),
                    "WER": round(_wer, 4),
                    "CER": round(_cer, 4),
                    "w_sub": int(_g["w_sub"].sum()),
                    "w_del": int(_g["w_del"].sum()),
                    "w_ins": int(_g["w_ins"].sum()),
                    "c_sub": int(_g["c_sub"].sum()),
                    "c_del": int(_g["c_del"].sum()),
                    "c_ins": int(_g["c_ins"].sum()),
                })

    mega_category_results = pd.DataFrame(_cat_rows)
    mo.md(
        "## Detailed Breakdown by Noise Category — Mega-ASR\n\n"
        + mega_category_results.to_markdown(index=False)
    )
    return (mega_category_results,)


@app.cell
def eval_mega_asr_router(
    CER_INCLUDE_SPACES,
    asr_predictions,
    eval_df,
    eval_results,
    json,
    kaggle_output_dir,
    make_cache_key,
    mega_asr_predictions,
    mega_ckpt_dir,
    mega_eval_results,
    mo,
    os,
    pd,
    score_utterances_df,
):
    import importlib as _importlib
    import sys as _sys
    import types as _types
    from pathlib import Path as _Path

    ROUTER_THRESHOLD = 0.5


    def _load_router_class(repo_dir="Mega-ASR"):
        """Nạp AudioQualityRouter từ repo Mega-ASR, tự tránh lỗi thiếu qwen_asr nếu không cài."""
        _src_dir = os.path.abspath(os.path.join(repo_dir, "src"))
        if _src_dir not in _sys.path:
            _sys.path.insert(0, _src_dir)
        try:
            from MegaASR.model.router import AudioQualityRouter as _RouterCls
            return _RouterCls
        except ModuleNotFoundError as _err:
            if "qwen_asr" not in str(_err):
                raise
            for _pkg, _rel in (
                ("MegaASR", "MegaASR"),
                ("MegaASR.model", os.path.join("MegaASR", "model")),
                ("MegaASR.model.utils", os.path.join("MegaASR", "model", "utils")),
            ):
                _stub = _types.ModuleType(_pkg)
                _stub.__path__ = [os.path.join(_src_dir, _rel)]
                _sys.modules[_pkg] = _stub
            return _importlib.import_module("MegaASR.model.router").AudioQualityRouter


    _router_dir = _Path(mega_ckpt_dir) / "audio_quality_router"
    _router_ckpt = (
        _router_dir / "best_acc_model.safetensors"
        if (_router_dir / "best_acc_model.safetensors").exists()
        else _router_dir / "best_acc_model.pt"
    )
    assert _router_ckpt.exists(), f"Router checkpoint not found under {_router_dir}"

    _cache_key = make_cache_key(eval_df, tag=f"router_probs_t{ROUTER_THRESHOLD}")
    _prob_cache = os.path.join(kaggle_output_dir, f"router_probs_{_cache_key}.json")
    _expected_keys = [
        (str(_r["noise_type"]), str(_r["utt_id"]), float(_r["snr"]))
        for _, _r in eval_df.iterrows()
    ]

    _probs = None
    if os.path.exists(_prob_cache):
        with open(_prob_cache, "r", encoding="utf-8") as _f:
            _recs = json.load(_f)
        _cached_keys = [(str(_x["noise_type"]), str(_x["utt_id"]), float(_x["snr"])) for _x in _recs]
        if _cached_keys == _expected_keys:
            _probs = [float(_x["degraded_prob"]) for _x in _recs]
            print(f"Loaded {len(_probs)} verified router probabilities from {_prob_cache}")

    if _probs is None:
        _AudioQualityRouter = _load_router_class("Mega-ASR")
        _router = _AudioQualityRouter(checkpoint_path=_router_ckpt, threshold=ROUTER_THRESHOLD)
        _probs = [float(_router.predict(str(_p))[1]) for _p in eval_df["wav_path"]]
        _recs = [
            {
                "noise_type": str(_r["noise_type"]),
                "utt_id": str(_r["utt_id"]),
                "snr": float(_r["snr"]),
                "degraded_prob": _pr,
            }
            for (_, _r), _pr in zip(eval_df.iterrows(), _probs)
        ]
        with open(_prob_cache, "w", encoding="utf-8") as _f:
            json.dump(_recs, _f, ensure_ascii=False)
        print(f"Computed and cached {len(_probs)} router probabilities to {_prob_cache}")

    _use_lora = [_p >= ROUTER_THRESHOLD for _p in _probs]
    router_predictions = [
        _m_pred if _flag else _q_pred
        for _flag, _m_pred, _q_pred in zip(_use_lora, mega_asr_predictions, asr_predictions)
    ]

    router_eval_results, router_asr_results = score_utterances_df(
        eval_df, router_predictions, cer_include_spaces=CER_INCLUDE_SPACES
    )
    router_eval_results["degraded_prob"] = _probs
    router_eval_results["use_lora"] = _use_lora

    # Thống kê tỷ lệ kích hoạt LoRA theo noise_type và SNR (đối chiếu với 81.4% / 69.5% của ASR Data)
    print(f"\nRouter activation rate (threshold={ROUTER_THRESHOLD}):")
    for _nt in ("vivos_stationary", "vivos_nonstationary"):
        _sub = router_eval_results[router_eval_results["noise_type"] == _nt]
        _by_snr = {
            int(_s): f"{100 * _g['use_lora'].mean():.1f}%"
            for _s, _g in _sub.groupby("snr")
        }
        print(f"  {_nt}: overall={100 * _sub['use_lora'].mean():.1f}% | by SNR={_by_snr}")

    _cat_rows = []
    for _nt in ("vivos_stationary", "vivos_nonstationary"):
        for _snr in (0.0, 5.0, 10.0):
            for _cat in sorted(router_eval_results[router_eval_results["noise_type"] == _nt]["noise_category"].unique()):
                _g = router_eval_results[
                    (router_eval_results["noise_type"] == _nt)
                    & (router_eval_results["snr"] == _snr)
                    & (router_eval_results["noise_category"] == _cat)
                ]
                if len(_g) == 0:
                    continue
                _tot_ref_w = _g["w_sub"].sum() + _g["w_del"].sum() + _g["w_hits"].sum()
                _tot_ref_c = _g["c_sub"].sum() + _g["c_del"].sum() + _g["c_hits"].sum()
                _wer = (_g["w_sub"].sum() + _g["w_del"].sum() + _g["w_ins"].sum()) / _tot_ref_w if _tot_ref_w else 0.0
                _cer = (_g["c_sub"].sum() + _g["c_del"].sum() + _g["c_ins"].sum()) / _tot_ref_c if _tot_ref_c else 0.0
                _cat_rows.append({
                    "noise_type": _nt,
                    "noise_category": _cat,
                    "snr_db": int(_snr),
                    "n_utt": len(_g),
                    "lora_rate%": round(100 * _g["use_lora"].mean(), 1),
                    "WER": round(_wer, 4),
                    "CER": round(_cer, 4),
                    "w_sub": int(_g["w_sub"].sum()),
                    "w_del": int(_g["w_del"].sum()),
                    "w_ins": int(_g["w_ins"].sum()),
                    "c_sub": int(_g["c_sub"].sum()),
                    "c_del": int(_g["c_del"].sum()),
                    "c_ins": int(_g["c_ins"].sum()),
                })
    router_category_results = pd.DataFrame(_cat_rows)

    # Bảng đối chiếu 3 cấu hình giống tab VIVOS v3 (stationary / nonstationary / ALL)
    _cmp_rows = []
    for _model_label, _df in (
        ("qwen3_asr", eval_results),
        ("mega_asr_lora", mega_eval_results),
        ("mega_asr_router", router_eval_results),
    ):
        for _subset_label, _sub in (
            ("vivos_stationary", _df[_df["noise_type"] == "vivos_stationary"]),
            ("vivos_nonstationary", _df[_df["noise_type"] == "vivos_nonstationary"]),
            ("ALL", _df),
        ):
            _nw = _sub["w_sub"].sum() + _sub["w_del"].sum() + _sub["w_hits"].sum()
            _nc = _sub["c_sub"].sum() + _sub["c_del"].sum() + _sub["c_hits"].sum()
            _cmp_rows.append({
                "subset": _subset_label,
                "model": _model_label,
                "WER%": round(100 * (_sub["w_sub"].sum() + _sub["w_del"].sum() + _sub["w_ins"].sum()) / _nw, 2),
                "CER%": round(100 * (_sub["c_sub"].sum() + _sub["c_del"].sum() + _sub["c_ins"].sum()) / _nc, 2),
                "Sub%": round(100 * _sub["w_sub"].sum() / _nw, 2),
                "Del%": round(100 * _sub["w_del"].sum() / _nw, 2),
                "Ins%": round(100 * _sub["w_ins"].sum() / _nw, 2),
                "n_utt": len(_sub),
            })
    comparison_3way = pd.DataFrame(_cmp_rows)

    mo.md(
        f"## 🔀 Mega-ASR with AudioQualityRouter (τ = {ROUTER_THRESHOLD}) — VIVOS v3\n\n"
        "### Summary by Noise Type × SNR\n\n"
        + router_asr_results.to_markdown(index=False)
        + "\n\n### 3-Way Comparison (Matches `VIVOS v3` Tab Structure)\n\n"
        + comparison_3way.to_markdown(index=False)
    )

    return (
        comparison_3way,
        router_asr_results,
        router_category_results,
        router_eval_results,
        router_predictions,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 📦 Part 4: Export & Packaging

    The final cells consolidate all evaluation results — from both Qwen3-ASR and Mega-ASR — into multiple formats and compress them into a downloadable archive.

    ### Step 10: Export All Results

    Exports the following files to `kaggle_output/evaluation_results/`:

    | File | Content |
    |---|---|
    | `qwen3_asr_per_utterance.csv` | Per-utterance predictions + WER/CER components (Qwen3-ASR) |
    | `qwen3_asr_summary.csv` | WER/CER by noise type × SNR (Qwen3-ASR) |
    | `qwen3_asr_category_breakdown.csv` | WER/CER by noise type × category × SNR (Qwen3-ASR) |
    | `mega_asr_per_utterance.csv` | Per-utterance predictions + WER/CER components (Mega-ASR) |
    | `mega_asr_summary.csv` | WER/CER by noise type × SNR (Mega-ASR) |
    | `mega_asr_category_breakdown.csv` | WER/CER by noise type × category × SNR (Mega-ASR) |
    | `asr_evaluation_all_results.xlsx` | Combined Excel workbook with all six tables as sheets |
    | `all_predictions.json` | Raw transcriptions from both models |

    ### Step 11: Zip for Download

    All exported files are compressed into `evaluation_results.zip` for convenient single-file download.
    """)
    return


@app.cell
def export_results(
    asr_predictions,
    asr_results,
    category_results,
    comparison_3way,
    eval_results,
    json,
    kaggle_output_dir,
    mega_asr_predictions,
    mega_asr_results,
    mega_category_results,
    mega_eval_results,
    mo,
    os,
    pd,
    router_asr_results,
    router_category_results,
    router_eval_results,
    router_predictions,
):
    def _export_all():
        _export_dir = os.path.join(kaggle_output_dir, "evaluation_results")
        os.makedirs(_export_dir, exist_ok=True)

        # 1-3. Qwen3-ASR
        eval_results.to_csv(os.path.join(_export_dir, "qwen3_asr_per_utterance.csv"), index=False, encoding="utf-8")
        asr_results.to_csv(os.path.join(_export_dir, "qwen3_asr_summary.csv"), index=False, encoding="utf-8")
        category_results.to_csv(os.path.join(_export_dir, "qwen3_asr_category_breakdown.csv"), index=False, encoding="utf-8")

        # 4-6. Mega-ASR (LoRA)
        mega_eval_results.to_csv(os.path.join(_export_dir, "mega_asr_per_utterance.csv"), index=False, encoding="utf-8")
        mega_asr_results.to_csv(os.path.join(_export_dir, "mega_asr_summary.csv"), index=False, encoding="utf-8")
        mega_category_results.to_csv(os.path.join(_export_dir, "mega_asr_category_breakdown.csv"), index=False, encoding="utf-8")

        # 7-10. Mega-ASR (Router) + bảng đối chiếu 3 cấu hình
        router_eval_results.to_csv(os.path.join(_export_dir, "mega_asr_router_per_utterance.csv"), index=False, encoding="utf-8")
        router_asr_results.to_csv(os.path.join(_export_dir, "mega_asr_router_summary.csv"), index=False, encoding="utf-8")
        router_category_results.to_csv(os.path.join(_export_dir, "mega_asr_router_category_breakdown.csv"), index=False, encoding="utf-8")
        comparison_3way.to_csv(os.path.join(_export_dir, "comparison_3way_summary.csv"), index=False, encoding="utf-8")

        # 11. Combined Excel workbook (10 sheets)
        _excel_path = os.path.join(_export_dir, "asr_evaluation_all_results.xlsx")
        with pd.ExcelWriter(_excel_path, engine="openpyxl") as _writer:
            comparison_3way.to_excel(_writer, sheet_name="3-Way Comparison", index=False)
            eval_results.to_excel(_writer, sheet_name="Qwen3-ASR Per-Utt", index=False)
            asr_results.to_excel(_writer, sheet_name="Qwen3-ASR Summary", index=False)
            category_results.to_excel(_writer, sheet_name="Qwen3-ASR Category", index=False)
            mega_eval_results.to_excel(_writer, sheet_name="Mega-ASR Per-Utt", index=False)
            mega_asr_results.to_excel(_writer, sheet_name="Mega-ASR Summary", index=False)
            mega_category_results.to_excel(_writer, sheet_name="Mega-ASR Category", index=False)
            router_eval_results.to_excel(_writer, sheet_name="Mega-Router Per-Utt", index=False)
            router_asr_results.to_excel(_writer, sheet_name="Mega-Router Summary", index=False)
            router_category_results.to_excel(_writer, sheet_name="Mega-Router Category", index=False)

        # 12. Raw predictions JSON (đủ 3 cấu hình)
        _pred_path = os.path.join(_export_dir, "all_predictions.json")
        with open(_pred_path, "w", encoding="utf-8") as _f:
            json.dump(
                {
                    "qwen3_asr": asr_predictions,
                    "mega_asr_lora": mega_asr_predictions,
                    "mega_asr_router": router_predictions,
                },
                _f, ensure_ascii=False, indent=2,
            )

        return _export_dir


    export_dir = _export_all()

    _exported_files = sorted(
        f for f in os.listdir(export_dir)
        if not f.startswith(".") and os.path.isfile(os.path.join(export_dir, f))
    )
    _export_summary_lines = [
        f"| {_name} | {os.path.getsize(os.path.join(export_dir, _name)) / 1024:.1f} KB |"
        for _name in _exported_files
    ]

    _export_md = mo.md(
        "## 📦 Export Complete — Qwen3-ASR + Mega-ASR (LoRA & Router)\n\n"
        f"All evaluation results exported to `{export_dir}/`\n\n"
        "| File | Size |\n"
        "|---|---|\n"
        + "\n".join(_export_summary_lines)
    )
    _export_md

    return (export_dir,)


@app.cell
def zip_results(export_dir, kaggle_output_dir, mo, os, zipfile):
    # Zip all evaluation results for easy download
    _zip_path = os.path.join(kaggle_output_dir, "evaluation_results.zip")

    with zipfile.ZipFile(_zip_path, "w", zipfile.ZIP_DEFLATED) as _zf:
        for _f in sorted(os.listdir(export_dir)):
            if _f.startswith("."):
                continue
            _file_path = os.path.join(export_dir, _f)
            if os.path.isfile(_file_path):
                _zf.write(_file_path, _f)

    _zip_size = os.path.getsize(_zip_path)
    print(f"Created {_zip_path} ({_zip_size / 1024:.1f} KB)")

    # List contents
    with zipfile.ZipFile(_zip_path, "r") as _zf:
        print(f"\nContents ({len(_zf.namelist())} files):")
        for _info in _zf.infolist():
            print(f"  {_info.filename}: {_info.file_size / 1024:.1f} KB -> {_info.compress_size / 1024:.1f} KB")

    mo.md(
        "## 📁 Download\n\n"
        f"All evaluation results zipped to `{_zip_path}` "
        f"({_zip_size / 1024:.1f} KB).\n\n"
        "Contains all Qwen3-ASR and Mega-ASR evaluation files:\n"
        "- Per-utterance CSVs (predictions + WER/CER components)\n"
        "- Summary CSVs (WER/CER by noise type × SNR)\n"
        "- Category breakdown CSVs\n"
        "- Combined Excel workbook (6 sheets)\n"
        "- Raw predictions JSON (both models)\n"
    )
    return


if __name__ == "__main__":
    app.run()
