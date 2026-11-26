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

    dataset_dir = os.path.join(kaggle_output_dir, "extracted")

    # vivos-demand layout: the archive nests each noise condition under a root
    # folder whose name carries the noise-set version, and the per-condition
    # directories carry a "_v2" suffix. The results tables report the friendly
    # label (without the suffix), so keep the mapping in one place.
    vivos_dataset_root = "vivos-demand"
    vivos_noise_dirs = {
        "vivos_stationary": "vivos_stationary_v2",
        "vivos_nonstationary": "vivos_nonstationary_v2",
    }

    # Find the main zip file (excluding partial downloads)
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

    os.makedirs(dataset_dir, exist_ok=True)

    # Check if already extracted (need ~1530 files: 760 test wavs x 2 noise types + metadata)
    _existing_wavs = sum(
        1 for _root, _dirs, _files in os.walk(dataset_dir)
        for _f in _files if _f.endswith(".wav")
    )

    if _existing_wavs >= 1520:
        print(f"Test data already extracted to {dataset_dir}/ ({_existing_wavs} wav files), skipping.")
    else:
        for _zip_path in _zip_files:
            _size_gb = os.path.getsize(_zip_path) / 1e9
            print(f"Extracting test data from {os.path.basename(_zip_path)} ({_size_gb:.2f} GB) ...")
            with zipfile.ZipFile(_zip_path, "r") as _zf:
                for _name in _zf.namelist():
                    if _name.endswith("/"):
                        continue
                    if _name.endswith((".zip", ".kaggle-partial", ".log")):
                        continue
                    # Only extract test set audio, prompts, and metadata CSVs
                    if "/test/" in _name or _name.endswith(("mix_metadata.csv", "prompts.txt", "genders.txt")):
                        _rel = _name.replace("kaggle/input/datasets/iamduckz/", "")
                        _target = os.path.join(dataset_dir, _rel)
                        os.makedirs(os.path.dirname(_target), exist_ok=True)
                        with _zf.open(_name) as _src, open(_target, "wb") as _dst:
                            _dst.write(_src.read())
            print("Extraction complete.")

    # Show extracted structure
    print(f"\nExtracted data at: {dataset_dir}/")
    for _noise_type in vivos_noise_dirs:
        _test_dir = os.path.join(dataset_dir, vivos_dataset_root, vivos_noise_dirs[_noise_type], "test")
        _wav_count = sum(
            1 for _r, _d, _fs in os.walk(_test_dir) for _f in _fs if _f.endswith(".wav")
        )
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
    import pandas as _pd
    import soundfile as _sf
    from torch.utils.data import Dataset as _Dataset


    class ASRTrainDataset(_Dataset):
        """Dataset for ASR fine-tuning: returns audio path + reference text."""

        def __init__(self, df):
            self.paths = df["wav_path"].tolist()
            self.texts = df["reference"].tolist()

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, idx):
            return {"audio": self.paths[idx], "text": self.texts[idx]}


    def make_asr_collator(processor):
        """Create a collate function for ASR training batches.

        Adapted from Mega-ASR A2S-SFT dataloader. Builds the prompt via
        apply_chat_template + 'language Vietnamese<asr_text>', appends the
        reference transcript, and masks the prefix in labels with -100.
        """

        def _collate(features):
            _audios = [_sf.read(f["audio"])[0] for f in features]
            _targets = [f["text"] for f in features]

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
                if _padding_side == "left":
                    _start = _seq_len - int(_full_lens[_i])
                else:
                    _start = 0
                _labels[_i, _start:_start + int(_plen)] = -100

            _pad_id = processor.tokenizer.pad_token_id
            if _pad_id is not None:
                _labels[_labels == _pad_id] = -100

            _batch["labels"] = _labels
            return _batch

        return _collate


    # Build training DataFrame
    _train_rows = []
    for _noise_type in vivos_noise_dirs:
        _base = os.path.join(dataset_dir, vivos_dataset_root, vivos_noise_dirs[_noise_type])
        _meta = _pd.read_csv(os.path.join(_base, "mix_metadata.csv"))
        _train_meta = _meta[_meta["utterance"].str.startswith("train/")].copy()
        with open(os.path.join(_base, "train", "prompts.txt"), "r", encoding="utf-8") as _f:
            _prompts = dict(_line.strip().split(" ", 1) for _line in _f if _line.strip())
        for _, _row in _train_meta.iterrows():
            _utt_path = _row["utterance"]
            _utt_id = os.path.splitext(os.path.basename(_utt_path))[0]
            _wav_path = os.path.join(_base, _utt_path)
            _ref = _prompts.get(_utt_id, "")
            if not _ref or not os.path.exists(_wav_path):
                continue
            _train_rows.append({
                "noise_type": _noise_type,
                "utt_id": _utt_id,
                "wav_path": _wav_path,
                "reference": _ref,
                "snr": _row["snr_db_300_3400Hz"],
                "noise_category": _row["noise_category"],
            })

    train_df = _pd.DataFrame(_train_rows)
    print(f"Training set: {len(train_df)} utterances")
    print(f"\nBreakdown by noise type x SNR:")
    print(train_df.groupby(["noise_type", "snr"]).size().to_string())
    return ASRTrainDataset, make_asr_collator, train_df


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
    asr_model,
    asr_processor,
    kaggle_output_dir,
    make_asr_collator,
    os,
    torch,
    train_df,
):
    from peft import LoraConfig as _LoraConfig, get_peft_model as _get_peft_model, TaskType as _TaskType, PeftModel as _PeftModel
    from torch.utils.data import DataLoader as _DataLoader

    qwen3_ft_adapter_dir = os.path.join(kaggle_output_dir, "qwen3_asr_lora")

    if os.path.exists(os.path.join(qwen3_ft_adapter_dir, "adapter_config.json")):
        print(f"LoRA adapter already exists at {qwen3_ft_adapter_dir}, loading.")
        _ft_model = _PeftModel.from_pretrained(asr_model, qwen3_ft_adapter_dir)
        asr_model.eval()
        _tp = sum(p.numel() for p in asr_model.parameters() if p.requires_grad)
        print(f"Loaded adapter ({_tp} trainable params). asr_model is now fine-tuned.")
    else:
        # If model already has PEFT from a partial run, unwrap or reload
        _base = asr_model
        if isinstance(_base, _PeftModel):
            print("Unloading previous PEFT wrapper before re-applying...")
            _base = _base.unload()
        elif hasattr(_base, "peft_config"):
            # get_peft_model sets peft_config in-place; delete it so we can re-wrap cleanly
            delattr(_base, "peft_config")

        # LoRA configuration
        _lora_config = _LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type=_TaskType.CAUSAL_LM,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )

        # Apply LoRA to the model (modifies asr_model in-place)
        _ft_model = _get_peft_model(_base, _lora_config)
        asr_model.train()
        _ft_model.print_trainable_parameters()

        # Training hyperparameters
        _batch_size = 4
        _grad_accum = 4
        _max_steps = 500
        _lr = 1e-4

        # Early stopping parameters
        _eval_steps = 50
        _patience = 3
        _min_delta = 1e-4
        _best_val_loss = None
        _patience_counter = 0
        _best_state = None

        # Split training data: 90% train, 10% validation for early stopping
        _val_size = int(0.1 * len(train_df))
        _val_df = train_df.sample(n=_val_size, random_state=42)
        _train_split = train_df.drop(_val_df.index)

        # Data loaders (num_workers=0 because the collator closure is not picklable)
        _collate_fn = make_asr_collator(asr_processor)
        _train_dataset = ASRTrainDataset(_train_split)
        _val_dataset = ASRTrainDataset(_val_df)
        _train_loader = _DataLoader(
            _train_dataset,
            batch_size=_batch_size,
            shuffle=True,
            collate_fn=_collate_fn,
            num_workers=0,
            pin_memory=True,
        )
        _val_loader = _DataLoader(
            _val_dataset,
            batch_size=_batch_size,
            shuffle=False,
            collate_fn=_collate_fn,
            num_workers=0,
            pin_memory=True,
        )

        # Optimizer (only LoRA params)
        _optimizer = torch.optim.AdamW(
            [p for p in _ft_model.parameters() if p.requires_grad], lr=_lr
        )

        # Training loop
        _step = 0
        _accum_count = 0
        _running_loss = 0.0
        _stop = False

        print(f"Starting LoRA fine-tuning for up to {_max_steps} steps (effective batch size {_batch_size * _grad_accum})...")
        print(f"Train: {len(_train_split)} utterances | Validation: {len(_val_df)} utterances")
        print(f"Early stopping: eval every {_eval_steps} steps, patience {_patience}, min_delta {_min_delta}")

        for _epoch in range(5):
            for _batch in _train_loader:
                # Move to CUDA and cast floats to bfloat16
                _batch = {
                    k: v.to("cuda") if isinstance(v, torch.Tensor) else v
                    for k, v in _batch.items()
                }
                _batch = {
                    k: v.to(torch.bfloat16) if isinstance(v, torch.Tensor) and v.is_floating_point() else v
                    for k, v in _batch.items()
                }

                _outputs = _ft_model(**_batch)
                _loss = _outputs.loss / _grad_accum
                _loss.backward()
                _running_loss += _loss.item()
                _accum_count += 1

                if _accum_count >= _grad_accum:
                    _optimizer.step()
                    _optimizer.zero_grad()
                    _accum_count = 0
                    _step += 1

                    if _step % 10 == 0:
                        _avg = _running_loss / (_grad_accum * 10)
                        print(f"  Epoch {_epoch} Step {_step}/{_max_steps} | loss: {_avg:.4f}")
                        _running_loss = 0.0

                    # Early stopping: evaluate on validation set
                    if _step % _eval_steps == 0:
                        _ft_model.eval()
                        _val_loss = 0.0
                        _val_batches = 0
                        with torch.inference_mode():
                            for _vbatch in _val_loader:
                                _vbatch = {
                                    k: v.to("cuda") if isinstance(v, torch.Tensor) else v
                                    for k, v in _vbatch.items()
                                }
                                _vbatch = {
                                    k: v.to(torch.bfloat16) if isinstance(v, torch.Tensor) and v.is_floating_point() else v
                                    for k, v in _vbatch.items()
                                }
                                _vout = _ft_model(**_vbatch)
                                _val_loss += _vout.loss.item()
                                _val_batches += 1
                        _val_loss /= max(_val_batches, 1)
                        _ft_model.train()

                        if _best_val_loss is None or _val_loss < _best_val_loss - _min_delta:
                            _best_val_loss = _val_loss
                            _patience_counter = 0
                            # Save only LoRA adapter weights (small footprint)
                            _best_state = {k: v.cpu().clone() for k, v in _ft_model.state_dict().items() if "lora_" in k}
                            print(f"  [val] step {_step} | val_loss: {_val_loss:.4f} | best: {_best_val_loss:.4f} ★")
                        else:
                            _patience_counter += 1
                            print(f"  [val] step {_step} | val_loss: {_val_loss:.4f} | best: {_best_val_loss:.4f} (patience {_patience_counter}/{_patience})")

                        if _patience_counter >= _patience:
                            print(f"  Early stopping triggered at step {_step} (best val_loss: {_best_val_loss:.4f})")
                            _stop = True
                            break

                    if _step >= _max_steps:
                        break
            if _stop or _step >= _max_steps:
                break

        # Restore best adapter weights before saving
        if _best_state is not None:
            _ft_model.load_state_dict(
                {k: v.to(_ft_model.device) for k, v in _best_state.items()},
                strict=False,
            )
            print(f"\nRestored best adapter (val_loss={_best_val_loss:.4f})")

        # Save LoRA adapter
        os.makedirs(qwen3_ft_adapter_dir, exist_ok=True)
        _ft_model.save_pretrained(qwen3_ft_adapter_dir)
        asr_model.eval()
        print(f"Fine-tuning complete. Saved LoRA adapter to {qwen3_ft_adapter_dir}")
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
    mo,
    os,
    qwen3_ft_adapter_dir,
    torch,
):
    import soundfile as sf
    import json

    # Ensure Qwen3-ASR fine-tuning has completed before inference.
    # train_qwen3_asr modifies asr_model in-place; referencing
    # qwen3_ft_adapter_dir here creates the dataflow dependency.
    assert os.path.exists(
        os.path.join(qwen3_ft_adapter_dir, "adapter_config.json")
    ), "Qwen3-ASR LoRA adapter not found — run train_qwen3_asr first"


    def _load_or_run_asr():
        """Load cached ASR predictions from JSON, or run inference."""
        _batch_size = 16
        _pred_cache = os.path.join(kaggle_output_dir, "asr_predictions.json")
        _total = len(eval_df)

        if os.path.exists(_pred_cache):
            with open(_pred_cache, "r", encoding="utf-8") as _f:
                _predictions = json.load(_f)
            if len(_predictions) == _total:
                print(f"Loaded {len(_predictions)} cached predictions from {_pred_cache}")
            else:
                print(f"Cache has {len(_predictions)}/{_total}, re-running inference...")
                _predictions = []
        else:
            _predictions = []

        if len(_predictions) < _total:
            _predictions = []
            for _start in range(0, _total, _batch_size):
                _batch_df = eval_df.iloc[_start:_start + _batch_size]
                _audios = [sf.read(_row["wav_path"])[0] for _, _row in _batch_df.iterrows()]
                _inputs = asr_processor.apply_transcription_request(
                    audio=_audios,
                    language=["vi"] * len(_audios),
                ).to(asr_model.device, torch.bfloat16)
                with torch.inference_mode():
                    _output_ids = asr_model.generate(**_inputs, max_new_tokens=256)
                _gen_ids = _output_ids[:, _inputs["input_ids"].shape[1]:]
                _transcriptions = asr_processor.decode(_gen_ids, return_format="transcription_only")
                _predictions.extend(_transcriptions)
                _done = min(_start + _batch_size, _total)
                if (_start // _batch_size) % 10 == 0 or _done == _total:
                    print(f"  Processed {_done}/{_total} ...")
            with open(_pred_cache, "w", encoding="utf-8") as _f:
                json.dump(_predictions, _f, ensure_ascii=False)
            print(f"Inference complete: {len(_predictions)} predictions (cached to {_pred_cache})")

        return _predictions


    with mo.persistent_cache(name="asr_inference"):
        asr_predictions = _load_or_run_asr()

    # Show sample predictions
    print("\nSample predictions vs reference:")
    for _i in range(5):
        _ref = eval_df.iloc[_i]["reference"]
        _hyp = asr_predictions[_i]
        print(f"  Ref: {_ref}")
        print(f"  Hyp: {_hyp}")
        print()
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
def compute_wer_cer(asr_predictions, eval_df, mo, pd):
    import jiwer


    def _normalize(text):
        """Lowercase and strip trailing punctuation for fair comparison."""
        return text.lower().strip().rstrip(".,!?;:")


    with mo.persistent_cache(name="wer_cer_metrics"):
        # Add predictions to a copy of eval_df and compute per-utterance metrics
        eval_results = eval_df.copy()
        eval_results["prediction"] = asr_predictions
        eval_results["ref_norm"] = eval_results["reference"].apply(_normalize)
        eval_results["hyp_norm"] = eval_results["prediction"].apply(_normalize)

        _w_sub, _w_del, _w_ins, _w_hits = [], [], [], []
        _c_sub, _c_del, _c_ins, _c_hits = [], [], [], []

        for _ref, _hyp in zip(eval_results["ref_norm"], eval_results["hyp_norm"]):
            _wm = jiwer.process_words(_ref, _hyp)
            _cm = jiwer.process_characters(_ref, _hyp)
            _w_sub.append(_wm.substitutions)
            _w_del.append(_wm.deletions)
            _w_ins.append(_wm.insertions)
            _w_hits.append(_wm.hits)
            _c_sub.append(_cm.substitutions)
            _c_del.append(_cm.deletions)
            _c_ins.append(_cm.insertions)
            _c_hits.append(_cm.hits)

        eval_results["w_sub"] = _w_sub
        eval_results["w_del"] = _w_del
        eval_results["w_ins"] = _w_ins
        eval_results["w_hits"] = _w_hits
        eval_results["c_sub"] = _c_sub
        eval_results["c_del"] = _c_del
        eval_results["c_ins"] = _c_ins
        eval_results["c_hits"] = _c_hits

        # Aggregate by noise_type x SNR
        _result_rows = []
        for _nt in ("vivos_stationary", "vivos_nonstationary"):
            # Per-SNR rows
            for _snr in (0.0, 5.0, 10.0):
                _g = eval_results[(eval_results["noise_type"] == _nt) & (eval_results["snr"] == _snr)]
                _n = len(_g)
                _tot_ref_w = _g["w_sub"].sum() + _g["w_del"].sum() + _g["w_hits"].sum()
                _tot_ref_c = _g["c_sub"].sum() + _g["c_del"].sum() + _g["c_hits"].sum()
                _wer = (_g["w_sub"].sum() + _g["w_del"].sum() + _g["w_ins"].sum()) / _tot_ref_w if _tot_ref_w else 0.0
                _cer = (_g["c_sub"].sum() + _g["c_del"].sum() + _g["c_ins"].sum()) / _tot_ref_c if _tot_ref_c else 0.0
                _result_rows.append({
                    "noise_type": _nt,
                    "snr_db": int(_snr),
                    "n_utt": _n,
                    "WER": round(_wer, 4),
                    "CER": round(_cer, 4),
                    "w_sub": int(_g["w_sub"].sum()),
                    "w_del": int(_g["w_del"].sum()),
                    "w_ins": int(_g["w_ins"].sum()),
                    "c_sub": int(_g["c_sub"].sum()),
                    "c_del": int(_g["c_del"].sum()),
                    "c_ins": int(_g["c_ins"].sum()),
                })
            # Overall per noise_type
            _g = eval_results[eval_results["noise_type"] == _nt]
            _tot_ref_w = _g["w_sub"].sum() + _g["w_del"].sum() + _g["w_hits"].sum()
            _tot_ref_c = _g["c_sub"].sum() + _g["c_del"].sum() + _g["c_hits"].sum()
            _wer = (_g["w_sub"].sum() + _g["w_del"].sum() + _g["w_ins"].sum()) / _tot_ref_w if _tot_ref_w else 0.0
            _cer = (_g["c_sub"].sum() + _g["c_del"].sum() + _g["c_ins"].sum()) / _tot_ref_c if _tot_ref_c else 0.0
            _result_rows.append({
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

        asr_results = pd.DataFrame(_result_rows)

    # Display main results table
    mo.md(
        "## ASR Evaluation Results — Qwen3-ASR-1.7B on VIVOS Noisy v2\n\n"
        "**Word Error Rate (WER)** and **Character Error Rate (CER)** broken down by "
        "noise type and SNR level.  \n"
        "`w_sub/w_del/w_ins` = word substitutions / deletions / insertions.  \n"
        "`c_sub/c_del/c_ins` = character substitutions / deletions / insertions.\n\n"
        + asr_results.to_markdown(index=False)
    )
    return asr_results, eval_results, jiwer


@app.cell
def category_breakdown(eval_results, mo, pd):
    with mo.persistent_cache(name="category_breakdown"):
        # Per-noise-category breakdown within each noise type x SNR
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
        "## Detailed Breakdown by Noise Category\n\n"
        "WER and CER for each noise category within each noise type and SNR level.\n\n"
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
    # Load Mega-ASR model: separate Qwen3-ASR copy + LoRA adapter
    import importlib.util as _iu

    # Patch pytree registration to avoid duplicate registration errors
    # (caused by qwen_asr/transformers version differences)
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

    # Load LoRADeltaSwitch directly from the cloned repo (avoids qwen_asr dependency)
    _lora_path = os.path.join("Mega-ASR", "src", "MegaASR", "model", "utils", "lora_switch.py")
    _spec = _iu.spec_from_file_location("lora_switch_mod", _lora_path)
    _lora_mod = _iu.module_from_spec(_spec)
    _spec.loader.exec_module(_lora_mod)
    _LoRADeltaSwitch = _lora_mod.LoRADeltaSwitch


    class HFLoRADeltaSwitch(_LoRADeltaSwitch):
        """LoRADeltaSwitch adapted for the HF transformers Qwen3-ASR-1.7B-hf model.

        Maps qwen_asr module names (thinker.*) to HF model names (model.*):
        - thinker.audio_tower.X -> model.audio_tower.X
        - thinker.model.layers.X -> model.language_model.layers.X
        - thinker.layers.X -> model.language_model.layers.X (normalized by parent)
        """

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
            for _c in list(candidates):
                if _c.startswith("model."):
                    candidates.append(_c[len("model."):])
            return list(dict.fromkeys(candidates))


    # Load a fresh model copy for Mega-ASR (separate from the Qwen3-ASR asr_model)
    mega_model = AutoModelForMultimodalLM.from_pretrained(
        "Qwen/Qwen3-ASR-1.7B-hf", dtype=torch.bfloat16
    ).to("cuda")
    mega_model.eval()
    print(f"Loaded base model for Mega-ASR. GPU: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # Apply the Mega-ASR LoRA adapter
    mega_lora_switch = HFLoRADeltaSwitch(keep_delta_on_gpu=True)
    mega_lora_switch.add_adapter(
        parent_module=mega_model,
        adapter_dir=os.path.join(mega_ckpt_dir, "mega-asr-merged"),
        name="mega_asr",
    )
    mega_lora_switch.set_active(True)
    print(
        f"Mega-ASR LoRA applied: {len(mega_lora_switch.items)} deltas, "
        f"active={mega_lora_switch.active}"
    )
    print(f"GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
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
    asr_processor,
    kaggle_output_dir,
    make_asr_collator,
    mega_model,
    os,
    torch,
    train_df,
):
    from peft import LoraConfig as _LoraConfig, get_peft_model as _get_peft_model, TaskType as _TaskType, PeftModel as _PeftModel
    from torch.utils.data import DataLoader as _DataLoader

    mega_ft_lora_adapter_dir = os.path.join(kaggle_output_dir, "mega_asr_ft_lora")

    if os.path.exists(os.path.join(mega_ft_lora_adapter_dir, "adapter_config.json")):
        print(f"LoRA adapter already exists at {mega_ft_lora_adapter_dir}, loading.")
        _ft_model = _PeftModel.from_pretrained(mega_model, mega_ft_lora_adapter_dir)
        mega_model.eval()
        _tp = sum(p.numel() for p in mega_model.parameters() if p.requires_grad)
        print(f"Loaded adapter ({_tp} trainable params). mega_model is now fine-tuned.")
    else:
        # If model already has PEFT from a partial run, unwrap or reload
        _base = mega_model
        if isinstance(_base, _PeftModel):
            print("Unloading previous PEFT wrapper before re-applying...")
            _base = _base.unload()
        elif hasattr(_base, "peft_config"):
            # get_peft_model sets peft_config in-place; delete it so we can re-wrap cleanly
            delattr(_base, "peft_config")

        # LoRA configuration (same as Qwen3-ASR fine-tuning)
        _lora_config = _LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type=_TaskType.CAUSAL_LM,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )

        # Apply LoRA to mega_model (which already has Mega-ASR adapter via LoRADeltaSwitch)
        _ft_model = _get_peft_model(_base, _lora_config)
        mega_model.train()
        _ft_model.print_trainable_parameters()

        # Training hyperparameters
        _batch_size = 4
        _grad_accum = 4
        _max_steps = 500
        _lr = 1e-4

        # Early stopping parameters
        _eval_steps = 50
        _patience = 3
        _min_delta = 1e-4
        _best_val_loss = None
        _patience_counter = 0
        _best_state = None

        # Split training data: 90% train, 10% validation for early stopping
        _val_size = int(0.1 * len(train_df))
        _val_df = train_df.sample(n=_val_size, random_state=42)
        _train_split = train_df.drop(_val_df.index)

        # Data loaders (num_workers=0 because the collator closure is not picklable)
        _collate_fn = make_asr_collator(asr_processor)
        _train_dataset = ASRTrainDataset(_train_split)
        _val_dataset = ASRTrainDataset(_val_df)
        _train_loader = _DataLoader(
            _train_dataset,
            batch_size=_batch_size,
            shuffle=True,
            collate_fn=_collate_fn,
            num_workers=0,
            pin_memory=True,
        )
        _val_loader = _DataLoader(
            _val_dataset,
            batch_size=_batch_size,
            shuffle=False,
            collate_fn=_collate_fn,
            num_workers=0,
            pin_memory=True,
        )

        # Optimizer (only new LoRA params)
        _optimizer = torch.optim.AdamW(
            [p for p in _ft_model.parameters() if p.requires_grad], lr=_lr
        )

        # Training loop
        _step = 0
        _accum_count = 0
        _running_loss = 0.0
        _stop = False

        print(f"Starting LoRA fine-tuning for up to {_max_steps} steps (effective batch size {_batch_size * _grad_accum})...")
        print(f"Train: {len(_train_split)} utterances | Validation: {len(_val_df)} utterances")
        print(f"Early stopping: eval every {_eval_steps} steps, patience {_patience}, min_delta {_min_delta}")

        for _epoch in range(5):
            for _batch in _train_loader:
                # Move to CUDA and cast floats to bfloat16
                _batch = {
                    k: v.to("cuda") if isinstance(v, torch.Tensor) else v
                    for k, v in _batch.items()
                }
                _batch = {
                    k: v.to(torch.bfloat16) if isinstance(v, torch.Tensor) and v.is_floating_point() else v
                    for k, v in _batch.items()
                }

                _outputs = _ft_model(**_batch)
                _loss = _outputs.loss / _grad_accum
                _loss.backward()
                _running_loss += _loss.item()
                _accum_count += 1

                if _accum_count >= _grad_accum:
                    _optimizer.step()
                    _optimizer.zero_grad()
                    _accum_count = 0
                    _step += 1

                    if _step % 10 == 0:
                        _avg = _running_loss / (_grad_accum * 10)
                        print(f"  Epoch {_epoch} Step {_step}/{_max_steps} | loss: {_avg:.4f}")
                        _running_loss = 0.0

                    # Early stopping: evaluate on validation set
                    if _step % _eval_steps == 0:
                        _ft_model.eval()
                        _val_loss = 0.0
                        _val_batches = 0
                        with torch.inference_mode():
                            for _vbatch in _val_loader:
                                _vbatch = {
                                    k: v.to("cuda") if isinstance(v, torch.Tensor) else v
                                    for k, v in _vbatch.items()
                                }
                                _vbatch = {
                                    k: v.to(torch.bfloat16) if isinstance(v, torch.Tensor) and v.is_floating_point() else v
                                    for k, v in _vbatch.items()
                                }
                                _vout = _ft_model(**_vbatch)
                                _val_loss += _vout.loss.item()
                                _val_batches += 1
                        _val_loss /= max(_val_batches, 1)
                        _ft_model.train()

                        if _best_val_loss is None or _val_loss < _best_val_loss - _min_delta:
                            _best_val_loss = _val_loss
                            _patience_counter = 0
                            # Save only LoRA adapter weights (small footprint)
                            _best_state = {k: v.cpu().clone() for k, v in _ft_model.state_dict().items() if "lora_" in k}
                            print(f"  [val] step {_step} | val_loss: {_val_loss:.4f} | best: {_best_val_loss:.4f} ★")
                        else:
                            _patience_counter += 1
                            print(f"  [val] step {_step} | val_loss: {_val_loss:.4f} | best: {_best_val_loss:.4f} (patience {_patience_counter}/{_patience})")

                        if _patience_counter >= _patience:
                            print(f"  Early stopping triggered at step {_step} (best val_loss: {_best_val_loss:.4f})")
                            _stop = True
                            break

                    if _step >= _max_steps:
                        break
            if _stop or _step >= _max_steps:
                break

        # Restore best adapter weights before saving
        if _best_state is not None:
            _ft_model.load_state_dict(
                {k: v.to(_ft_model.device) for k, v in _best_state.items()},
                strict=False,
            )
            print(f"\nRestored best adapter (val_loss={_best_val_loss:.4f})")

        # Save LoRA adapter
        os.makedirs(mega_ft_lora_adapter_dir, exist_ok=True)
        _ft_model.save_pretrained(mega_ft_lora_adapter_dir)
        mega_model.eval()
        print(f"Fine-tuning complete. Saved LoRA adapter to {mega_ft_lora_adapter_dir}")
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
    mega_ft_lora_adapter_dir,
    mega_model,
    mo,
    os,
    sf,
    torch,
):
    # Run Mega-ASR inference on all evaluation utterances

    # Ensure Mega-ASR fine-tuning has completed before inference.
    # train_mega_asr modifies mega_model in-place; referencing
    # mega_ft_lora_adapter_dir here creates the dataflow dependency.
    assert os.path.exists(
        os.path.join(mega_ft_lora_adapter_dir, "adapter_config.json")
    ), "Mega-ASR LoRA adapter not found — run train_mega_asr first"

    with mo.persistent_cache(name="mega_asr_inference"):


        def _run_mega_inference():
            _batch_size = 16
            _total = len(eval_df)
            _pred_cache = os.path.join(kaggle_output_dir, "mega_asr_predictions.json")

            # Load cached predictions if available and complete
            if os.path.exists(_pred_cache):
                with open(_pred_cache, "r", encoding="utf-8") as _f:
                    _predictions = json.load(_f)
                if len(_predictions) == _total:
                    print(f"Loaded {len(_predictions)} cached Mega-ASR predictions from {_pred_cache}")
                    return _predictions
                print(f"Cache has {len(_predictions)}/{_total}, re-running inference...")

            _predictions = []
            for _start in range(0, _total, _batch_size):
                _batch_df = eval_df.iloc[_start:_start + _batch_size]
                _audios = [sf.read(_row["wav_path"])[0] for _, _row in _batch_df.iterrows()]
                _inputs = asr_processor.apply_transcription_request(
                    audio=_audios,
                    language=["vi"] * len(_audios),
                ).to(mega_model.device, torch.bfloat16)
                with torch.inference_mode():
                    _output_ids = mega_model.generate(**_inputs, max_new_tokens=256)
                _gen_ids = _output_ids[:, _inputs["input_ids"].shape[1]:]
                _transcriptions = asr_processor.decode(_gen_ids, return_format="transcription_only")
                _predictions.extend(_transcriptions)
                _done = min(_start + _batch_size, _total)
                if (_start // _batch_size) % 10 == 0 or _done == _total:
                    print(f"  Processed {_done}/{_total} ...")

            # Cache results
            with open(_pred_cache, "w", encoding="utf-8") as _f:
                json.dump(_predictions, _f, ensure_ascii=False)
            print(f"Mega-ASR inference complete: {len(_predictions)} predictions (cached to {_pred_cache})")
            return _predictions


        mega_asr_predictions = _run_mega_inference()

    # Show sample predictions
    print("\nSample Mega-ASR predictions vs reference:")
    for _i in range(5):
        _ref = eval_df.iloc[_i]["reference"]
        _hyp = mega_asr_predictions[_i]
        print(f"  Ref:  {_ref}")
        print(f"  Mega: {_hyp}")
        print()
    return (mega_asr_predictions,)


@app.cell
def mega_asr_wer_cer(eval_df, jiwer, mega_asr_predictions, mo, pd):
    # Compute WER and CER for Mega-ASR (same structure as Qwen3-ASR evaluation)
    with mo.persistent_cache(name="mega_asr_wer_cer"):


        def _normalize(text):
            """Lowercase and strip trailing punctuation for fair comparison."""
            return text.lower().strip().rstrip(".,!?;:")


        # Add predictions to a copy of eval_df and compute per-utterance metrics
        mega_eval_results = eval_df.copy()
        mega_eval_results["prediction"] = mega_asr_predictions
        mega_eval_results["ref_norm"] = mega_eval_results["reference"].apply(_normalize)
        mega_eval_results["hyp_norm"] = mega_eval_results["prediction"].apply(_normalize)

        _w_sub, _w_del, _w_ins, _w_hits = [], [], [], []
        _c_sub, _c_del, _c_ins, _c_hits = [], [], [], []

        for _ref, _hyp in zip(mega_eval_results["ref_norm"], mega_eval_results["hyp_norm"]):
            _wm = jiwer.process_words(_ref, _hyp)
            _cm = jiwer.process_characters(_ref, _hyp)
            _w_sub.append(_wm.substitutions)
            _w_del.append(_wm.deletions)
            _w_ins.append(_wm.insertions)
            _w_hits.append(_wm.hits)
            _c_sub.append(_cm.substitutions)
            _c_del.append(_cm.deletions)
            _c_ins.append(_cm.insertions)
            _c_hits.append(_cm.hits)

        mega_eval_results["w_sub"] = _w_sub
        mega_eval_results["w_del"] = _w_del
        mega_eval_results["w_ins"] = _w_ins
        mega_eval_results["w_hits"] = _w_hits
        mega_eval_results["c_sub"] = _c_sub
        mega_eval_results["c_del"] = _c_del
        mega_eval_results["c_ins"] = _c_ins
        mega_eval_results["c_hits"] = _c_hits

        # Aggregate by noise_type x SNR
        _result_rows = []
        for _nt in ("vivos_stationary", "vivos_nonstationary"):
            for _snr in (0.0, 5.0, 10.0):
                _g = mega_eval_results[(mega_eval_results["noise_type"] == _nt) & (mega_eval_results["snr"] == _snr)]
                _n = len(_g)
                _tot_ref_w = _g["w_sub"].sum() + _g["w_del"].sum() + _g["w_hits"].sum()
                _tot_ref_c = _g["c_sub"].sum() + _g["c_del"].sum() + _g["c_hits"].sum()
                _wer = (_g["w_sub"].sum() + _g["w_del"].sum() + _g["w_ins"].sum()) / _tot_ref_w if _tot_ref_w else 0.0
                _cer = (_g["c_sub"].sum() + _g["c_del"].sum() + _g["c_ins"].sum()) / _tot_ref_c if _tot_ref_c else 0.0
                _result_rows.append({
                    "noise_type": _nt,
                    "snr_db": int(_snr),
                    "n_utt": _n,
                    "WER": round(_wer, 4),
                    "CER": round(_cer, 4),
                    "w_sub": int(_g["w_sub"].sum()),
                    "w_del": int(_g["w_del"].sum()),
                    "w_ins": int(_g["w_ins"].sum()),
                    "c_sub": int(_g["c_sub"].sum()),
                    "c_del": int(_g["c_del"].sum()),
                    "c_ins": int(_g["c_ins"].sum()),
                })
            # Overall per noise_type
            _g = mega_eval_results[mega_eval_results["noise_type"] == _nt]
            _tot_ref_w = _g["w_sub"].sum() + _g["w_del"].sum() + _g["w_hits"].sum()
            _tot_ref_c = _g["c_sub"].sum() + _g["c_del"].sum() + _g["c_hits"].sum()
            _wer = (_g["w_sub"].sum() + _g["w_del"].sum() + _g["w_ins"].sum()) / _tot_ref_w if _tot_ref_w else 0.0
            _cer = (_g["c_sub"].sum() + _g["c_del"].sum() + _g["c_ins"].sum()) / _tot_ref_c if _tot_ref_c else 0.0
            _result_rows.append({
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

        mega_asr_results = pd.DataFrame(_result_rows)

    # Display main results table
    mo.md(
        "## Mega-ASR Evaluation Results — Qwen3-ASR-1.7B + LoRA on VIVOS Noisy v2\n\n"
        "**Word Error Rate (WER)** and **Character Error Rate (CER)** broken down by "
        "noise type and SNR level.  \n"
        "`w_sub/w_del/w_ins` = word substitutions / deletions / insertions.  \n"
        "`c_sub/c_del/c_ins` = character substitutions / deletions / insertions.\n\n"
        + mega_asr_results.to_markdown(index=False)
    )
    return mega_asr_results, mega_eval_results


@app.cell
def mega_asr_category_breakdown(mega_eval_results, mo, pd):
    # Per-noise-category breakdown for Mega-ASR
    with mo.persistent_cache(name="mega_asr_category"):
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
        "## Mega-ASR — Detailed Breakdown by Noise Category\n\n"
        "WER and CER for each noise category within each noise type and SNR level.\n\n"
        + mega_category_results.to_markdown(index=False)
    )
    return (mega_category_results,)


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
):


    def _export_all():
        _export_dir = os.path.join(kaggle_output_dir, "evaluation_results")
        os.makedirs(_export_dir, exist_ok=True)

        # 1. Qwen3-ASR per-utterance results
        _per_utt_path = os.path.join(_export_dir, "qwen3_asr_per_utterance.csv")
        eval_results.to_csv(_per_utt_path, index=False, encoding="utf-8")

        # 2. Qwen3-ASR aggregated by noise_type x SNR
        _agg_path = os.path.join(_export_dir, "qwen3_asr_summary.csv")
        asr_results.to_csv(_agg_path, index=False, encoding="utf-8")

        # 3. Qwen3-ASR category breakdown
        _cat_path = os.path.join(_export_dir, "qwen3_asr_category_breakdown.csv")
        category_results.to_csv(_cat_path, index=False, encoding="utf-8")

        # 4. Mega-ASR per-utterance results
        _mega_utt_path = os.path.join(_export_dir, "mega_asr_per_utterance.csv")
        mega_eval_results.to_csv(_mega_utt_path, index=False, encoding="utf-8")

        # 5. Mega-ASR aggregated by noise_type x SNR
        _mega_agg_path = os.path.join(_export_dir, "mega_asr_summary.csv")
        mega_asr_results.to_csv(_mega_agg_path, index=False, encoding="utf-8")

        # 6. Mega-ASR category breakdown
        _mega_cat_path = os.path.join(_export_dir, "mega_asr_category_breakdown.csv")
        mega_category_results.to_csv(_mega_cat_path, index=False, encoding="utf-8")

        # 7. Combined Excel workbook with all six tables
        _excel_path = os.path.join(_export_dir, "asr_evaluation_all_results.xlsx")
        with pd.ExcelWriter(_excel_path, engine="openpyxl") as _writer:
            eval_results.to_excel(_writer, sheet_name="Qwen3-ASR Per-Utt", index=False)
            asr_results.to_excel(_writer, sheet_name="Qwen3-ASR Summary", index=False)
            category_results.to_excel(_writer, sheet_name="Qwen3-ASR Category", index=False)
            mega_eval_results.to_excel(_writer, sheet_name="Mega-ASR Per-Utt", index=False)
            mega_asr_results.to_excel(_writer, sheet_name="Mega-ASR Summary", index=False)
            mega_category_results.to_excel(_writer, sheet_name="Mega-ASR Category", index=False)

        # 8. Raw predictions JSON for both models
        _pred_path = os.path.join(_export_dir, "all_predictions.json")
        with open(_pred_path, "w", encoding="utf-8") as _f:
            json.dump(
                {"qwen3_asr": asr_predictions, "mega_asr": mega_asr_predictions},
                _f, ensure_ascii=False, indent=2,
            )

        return _export_dir


    export_dir = _export_all()

    # Collect export summary
    _exported_files = [
        ("qwen3_asr_per_utterance.csv", os.path.join(export_dir, "qwen3_asr_per_utterance.csv")),
        ("qwen3_asr_summary.csv", os.path.join(export_dir, "qwen3_asr_summary.csv")),
        ("qwen3_asr_category_breakdown.csv", os.path.join(export_dir, "qwen3_asr_category_breakdown.csv")),
        ("mega_asr_per_utterance.csv", os.path.join(export_dir, "mega_asr_per_utterance.csv")),
        ("mega_asr_summary.csv", os.path.join(export_dir, "mega_asr_summary.csv")),
        ("mega_asr_category_breakdown.csv", os.path.join(export_dir, "mega_asr_category_breakdown.csv")),
        ("asr_evaluation_all_results.xlsx", os.path.join(export_dir, "asr_evaluation_all_results.xlsx")),
        ("all_predictions.json", os.path.join(export_dir, "all_predictions.json")),
    ]

    _export_summary_lines = []
    for _name, _path in _exported_files:
        _size = os.path.getsize(_path)
        _export_summary_lines.append(f"| {_name} | {_size / 1024:.1f} KB |")

    _export_md = mo.md(
        "## 📦 Export Complete — Qwen3-ASR + Mega-ASR\n\n"
        "All evaluation results from both models have been exported to "
        f"`{export_dir}/`\n\n"
        "| File | Size |\n"
        "|---|---|\n"
        + "\n".join(_export_summary_lines)
        + "\n\n"
        "**Qwen3-ASR results:**\n"
        "- **qwen3_asr_per_utterance.csv** — per-utterance predictions and WER/CER components\n"
        "- **qwen3_asr_summary.csv** — WER/CER by noise type × SNR\n"
        "- **qwen3_asr_category_breakdown.csv** — WER/CER by noise type × category × SNR\n\n"
        "**Mega-ASR results:**\n"
        "- **mega_asr_per_utterance.csv** — per-utterance predictions and WER/CER components\n"
        "- **mega_asr_summary.csv** — WER/CER by noise type × SNR\n"
        "- **mega_asr_category_breakdown.csv** — WER/CER by noise type × category × SNR\n\n"
        "**Combined:**\n"
        "- **asr_evaluation_all_results.xlsx** — Excel workbook with all six tables as sheets\n"
        "- **all_predictions.json** — raw transcriptions from both models"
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