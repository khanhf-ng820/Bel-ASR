# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "huggingface-hub==0.36.2",
#     "jiwer==4.0.0",
#     "kaggle==2.2.5",
#     "librosa==1.0.1",
#     "python-dotenv==1.2.4",
#     "soundfile==0.14.0",
#     "tabulate==0.10.0",
#     "torch==2.15.0",
#     "torchaudio==2.11.1",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["html"])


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
def kaggle_download(os):
    import subprocess

    # KAGGLE_API_TOKEN is already available in os.environ (loaded by the dotenv_setup cell).
    # The kaggle CLI automatically picks it up for authentication.

    _kaggle_kernel = "kevmlfx/vivos-noisy-v2-zipping"
    kaggle_output_dir = "kaggle_output"

    os.makedirs(kaggle_output_dir, exist_ok=True)

    # Check if the zip file already exists (idempotent — skip re-download)
    _existing_zips = [
        f for f in os.listdir(kaggle_output_dir)
        if f.endswith(".zip") and not f.endswith(".kaggle-partial")
    ]

    if _existing_zips:
        print(f"Output already downloaded in {kaggle_output_dir}/, skipping download.")
        downloaded_files = [
            f for f in os.listdir(kaggle_output_dir)
            if not f.endswith(".kaggle-partial")
        ]
    else:
        print(f"Downloading output from Kaggle notebook: {_kaggle_kernel}")
        _result = subprocess.run(
            [
                "kaggle", "kernels", "output", _kaggle_kernel,
                "-p", kaggle_output_dir,
                "--force",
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

        downloaded_files = [
            f for f in os.listdir(kaggle_output_dir)
            if not f.endswith(".kaggle-partial")
        ]

    print(f"\nDownloaded {len(downloaded_files)} file(s):")
    for _f in downloaded_files:
        _size = os.path.getsize(os.path.join(kaggle_output_dir, _f))
        print(f"  {_f} ({_size / 1e9:.2f} GB)")
    # stale
    return kaggle_output_dir, subprocess


@app.cell
def unzip_output(kaggle_output_dir, os):
    import zipfile

    dataset_dir = os.path.join(kaggle_output_dir, "extracted")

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
    for _noise_type in ("vivos_stationary", "vivos_nonstationary"):
        _test_dir = os.path.join(dataset_dir, "vivos-noisy-v2", _noise_type, "test")
        _wav_count = sum(
            1 for _r, _d, _fs in os.walk(_test_dir) for _f in _fs if _f.endswith(".wav")
        )
        print(f"  {_noise_type}/test/: {_wav_count} wav files")

    return dataset_dir, zipfile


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
def prepare_eval_data(dataset_dir, os):
    import pandas as pd

    _eval_rows = []

    for _noise_type in ("vivos_stationary", "vivos_nonstationary"):
        _base = os.path.join(dataset_dir, "vivos-noisy-v2", _noise_type)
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
def run_asr_inference(
    asr_model,
    asr_processor,
    eval_df,
    kaggle_output_dir,
    mo,
    os,
    torch,
):
    import soundfile as sf
    import json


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

    # Install peft (used by LoRADeltaSwitch for adapter loading)
    if _iu.find_spec("peft") is None:
        subprocess.run([_sys.executable, "-m", "pip", "install", "peft", "-q"], check=True)
        print("Installed peft")
    else:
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
def run_mega_asr_inference(
    asr_processor,
    eval_df,
    json,
    kaggle_output_dir,
    mega_model,
    mo,
    os,
    sf,
    torch,
):
    # Run Mega-ASR inference on all evaluation utterances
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
    with mo.persistent_cache(name="export_results"):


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

    mo.md(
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