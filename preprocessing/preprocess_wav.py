"""
preprocess_wav.py
-----------------
Runs the full preprocessing pipeline (without segmentation) on a WAV file,
producing a single preprocessed WAV ready for feature extraction.

Pipeline:
  1. Demucs vocal separation — saves stereo PCM_16 at original input SR
  2. Load vocals — keep STEREO, resample to 16 kHz
  3. Peak normalise to [-1, 1] across both channels together
  4. Save preprocessed WAV as <basename>-preprocessed.wav

Usage
-----
  # Full pipeline
  python preprocess_wav.py --input your_file.wav

  # Skip Demucs if _vocals.wav already exists next to the input
  python preprocess_wav.py --input your_file.wav --skip_demucs

  # Custom output directory
  python preprocess_wav.py --input your_file.wav --output_dir ../Data/preprocessed --vocals_dir ../Data/vocal
"""

import os
import argparse
import numpy as np
import soundfile as sf
import torchaudio
import torch

# -----------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------
TARGET_SR = 16000


# -----------------------------------------------------------------------
# Step 1 — Demucs vocal separation
# -----------------------------------------------------------------------
def _patch_torchaudio_save():
    import torchaudio as _ta
    import soundfile as _sf

    def _sf_save(path, wav, sample_rate, encoding=None, bits_per_sample=16, **kwargs):
        np_wav = wav.numpy().T
        subtype = "FLOAT" if bits_per_sample == 32 else "PCM_16"
        _sf.write(str(path), np_wav, sample_rate, subtype=subtype)

    _ta.save = _sf_save
    try:
        import demucs.audio as _da
        _da.ta.save = _sf_save
    except Exception:
        pass


def separate_vocals(input_path: str, vocals_out_path: str) -> None:
    """
    Run Demucs via Python API to extract the vocals stem.
    Saves as stereo PCM_16 at the ORIGINAL input SR.
    """
    print(f"\n[Step 1] Demucs vocal separation ...")
    _patch_torchaudio_save()

    import demucs.pretrained as pretrained
    from demucs.apply import apply_model
    from demucs.audio import convert_audio

    wav_np, input_sr = sf.read(input_path, dtype="float32", always_2d=True)
    wav_tensor = torch.tensor(wav_np.T)  # [C, T]
    print(f"  Input: {input_sr} Hz, {wav_tensor.shape[0]}ch, {wav_tensor.shape[1]/input_sr:.2f}s")

    print("  Loading Demucs htdemucs model ...")
    model = pretrained.get_model("htdemucs")
    model.eval()

    wav_model = convert_audio(wav_tensor, input_sr, model.samplerate, model.audio_channels)
    wav_model = wav_model.unsqueeze(0)  # [1, C, T]

    print("  Separating vocals ...")
    with torch.no_grad():
        sources = apply_model(model, wav_model, shifts=1, progress=True)[0]

    vocals_idx = model.sources.index("vocals")
    vocals = sources[vocals_idx]  # [C, T] at model SR

    if model.samplerate != input_sr:
        print(f"  Resampling {model.samplerate} Hz -> {input_sr} Hz (restoring original SR)")
        resampler = torchaudio.transforms.Resample(model.samplerate, input_sr)
        vocals = resampler(vocals)

    os.makedirs(os.path.dirname(os.path.abspath(vocals_out_path)), exist_ok=True)
    sf.write(vocals_out_path, vocals.numpy().T, input_sr, subtype="PCM_16")
    print(f"  Saved: {input_sr} Hz, stereo, PCM_16 -> {vocals_out_path}")


# -----------------------------------------------------------------------
# Step 2 — Load vocals: keep STEREO, resample to 16 kHz
# -----------------------------------------------------------------------
def load_vocals(path: str) -> np.ndarray:
    """
    Load a vocals WAV file, keep stereo, resample to 16 kHz.
    Returns wav_np [T, 2] float32.
    """
    print(f"\n[Step 2] Loading vocals ...")
    try:
        wav_np, sr = sf.read(path, dtype="float32", always_2d=True)
        print(f"  Loaded: {sr} Hz, {wav_np.shape[1]}ch, {wav_np.shape[0]/sr:.2f}s")

        if sr != TARGET_SR:
            print(f"  Resampling {sr} Hz -> {TARGET_SR} Hz")
            wav_tensor = torch.tensor(wav_np.T)  # [C, T]
            resampler = torchaudio.transforms.Resample(sr, TARGET_SR)
            wav_np = resampler(wav_tensor).numpy().T  # [T, C]

    except Exception as e:
        print(f"  Error loading {path}: {e}")
        wav_np = np.zeros((TARGET_SR, 2), dtype=np.float32)

    wav_np = wav_np.astype(np.float32)
    print(f"  Result: {TARGET_SR} Hz, {wav_np.shape[1]}ch, {wav_np.shape[0]/TARGET_SR:.2f}s")
    return wav_np


# -----------------------------------------------------------------------
# Step 3 — Peak normalise across both channels together
# -----------------------------------------------------------------------
def peak_normalise(wav: np.ndarray) -> np.ndarray:
    """
    Scale so the peak absolute value across ALL channels is exactly 1.0.
    wav shape: [T, C]
    """
    peak = np.max(np.abs(wav))
    if peak < 1e-8:
        print("  Warning: near-silent signal, skipping normalisation")
        return wav
    wav_norm = (wav / peak).astype(np.float32)
    print(f"\n[Step 3] Peak normalisation: {peak:.6f} -> 1.000000")
    return wav_norm


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Demucs vocal separation + peak normalisation (no segmentation)."
    )
    parser.add_argument("--input",       required=True,
                        help="Path to input WAV file")
    parser.add_argument("--output_dir",  default=None,
                        help="Directory to save preprocessed WAV (default: same as input)")
    parser.add_argument("--vocals_dir",  default=None,
                        help="Directory to save _vocals.wav files (default: same as input)")
    parser.add_argument("--skip_demucs", action="store_true",
                        help="Skip Demucs if a _vocals.wav already exists in vocals_dir or next to input")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"Error: File not found -- {args.input}")
        return

    input_dir  = os.path.dirname(os.path.abspath(args.input))
    input_base = os.path.splitext(os.path.basename(args.input))[0]
    output_dir = args.output_dir if args.output_dir else input_dir
    os.makedirs(output_dir, exist_ok=True)

    # ---- Step 1: Demucs ----
    if args.vocals_dir:
        os.makedirs(args.vocals_dir, exist_ok=True)
        vocals_path = os.path.join(args.vocals_dir, input_base + "_vocals.wav")
    else:
        vocals_path = os.path.join(input_dir, input_base + "_vocals.wav")

    if args.skip_demucs and os.path.isfile(vocals_path):
        print(f"\n[Step 1] Skipping Demucs — using existing:\n  {vocals_path}")
    else:
        separate_vocals(args.input, vocals_path)

    # ---- Step 2: Load vocals (stereo, resample to 16kHz) ----
    wav = load_vocals(vocals_path)

    # ---- Step 3: Peak normalise ----
    wav = peak_normalise(wav)

    # ---- Save preprocessed WAV ----
    out_path = os.path.join(output_dir, input_base + "-preprocessed.wav")
    sf.write(out_path, wav, TARGET_SR, subtype="PCM_16")
    print(f"\n[Done] Preprocessed WAV saved: {out_path}")
    print(f"  SR={TARGET_SR} Hz, channels={wav.shape[1]}, "
          f"samples={wav.shape[0]}, duration={wav.shape[0]/TARGET_SR:.2f}s, "
          f"peak={np.max(np.abs(wav)):.6f}")


if __name__ == "__main__":
    main()
