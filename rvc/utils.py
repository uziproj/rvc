import os
import gc
import time
import torch
import librosa
import requests
import numpy as np
import soundfile as sf
import torch.nn.functional as F
from tqdm import tqdm

from rvc.lib.logging import get_logger

logger = get_logger("utils")

from rvc.lib.backend import opencl


def change_rms(source_audio, source_rate, target_audio, target_rate, rate):
    """Change RMS of target audio to match source audio"""
    logger.debug(f"Changing RMS: source_rate={source_rate}, target_rate={target_rate}, rate={rate}")

    try:
        source_rms = librosa.feature.rms(
            y=source_audio,
            frame_length=source_rate // 2 * 2,
            hop_length=source_rate // 2,
        )
        source_rms_tensor = torch.from_numpy(source_rms).float().unsqueeze(0)
        source_rms_interp = F.interpolate(
            source_rms_tensor,
            size=target_audio.shape[0],
            mode="linear",
        ).squeeze()

        target_rms = librosa.feature.rms(
            y=target_audio,
            frame_length=target_rate // 2 * 2,
            hop_length=target_rate // 2,
        )
        target_rms_tensor = torch.from_numpy(target_rms).float().unsqueeze(0)
        target_rms_interp = F.interpolate(
            target_rms_tensor,
            size=target_audio.shape[0],
            mode="linear",
        ).squeeze()

        result = target_audio * (
            torch.pow(source_rms_interp, 1 - rate)
            * torch.pow(
                torch.maximum(
                    target_rms_interp,
                    torch.zeros_like(target_rms_interp) + 1e-6,
                ),
                rate - 1,
            )
        ).numpy()

        logger.debug("RMS adjustment completed successfully")
        return result

    except Exception as e:
        logger.error(f"Failed to change RMS: {e}")
        raise


def clear_gpu_cache():
    """Clear GPU cache and perform garbage collection"""
    logger.debug("Clearing GPU cache and running garbage collection")

    try:
        gc.collect()

        cleared_something = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            cleared_something = True
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()
            cleared_something = True
        elif opencl.is_available():
            opencl.pytorch_ocl.empty_cache()
            cleared_something = True

        if cleared_something:
            logger.debug("GPU cache cleared successfully")
        else:
            logger.debug("No GPU cache to clear (CPU mode)")

    except Exception as e:
        logger.error(f"Failed to clear GPU cache: {e}")
        raise


MODELS_DIR = os.path.join(os.getcwd(), "assets", "models")

# Mirrors are tried in order until one of them works.
MODEL_MIRRORS = (
    "https://huggingface.co/buckets/R-Kentaren/Ultimate-RVC-Models/resolve",
    "https://huggingface.co/R-Kentaren/Ultimate-RVC-Models/resolve/main",
    "https://huggingface.co/NeoPy/Ultimate-Models/resolve/main",
)

PREDICTOR_FILES = {
    "rmvpe": "rmvpe.pt",
    "rmvpe-legacy": "rmvpe.pt",
    "djcm": "djcm.pt",
    "fcpe": "fcpe.pt",
    "fcpe-legacy": "fcpe_legacy.pt",
    **{
        f"{prefix}crepe-{size}": f"crepe_{size}.pth"
        for prefix in ("", "mangio-")
        for size in ("full", "large", "medium", "small", "tiny")
    },
}

EMBEDDERS = {
    "contentvec_base",
    "hubert_base",
    "japanese_hubert_base",
    "korean_hubert_base",
    "chinese_hubert_base",
    "portuguese_hubert_base",
    "spin",
}


def _clean_url(url):
    """Turn a HuggingFace 'blob' page link into a direct download link."""
    url = url.strip().replace("/blob/", "/resolve/")
    return url.split("?")[0]


def _download(url, path, timeout=60):
    """Stream one URL into `path`. Raises on any HTTP or network error."""
    with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))

        with open(path, "wb") as f, tqdm(
            total=total or None,
            unit="B",
            unit_scale=True,
            desc=os.path.basename(path).removesuffix(".part"),
        ) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                bar.update(len(chunk))

        if total and os.path.getsize(path) != total:
            raise IOError(f"Incomplete download: got {os.path.getsize(path)} of {total} bytes")


def HF_download_file(url, output_path=None, retries=3):
    """Download a file and return its path.

    `url` can be a single URL or a list of mirror URLs. Each URL is tried up to
    `retries` times. The file is written to a temporary `.part` file and only
    renamed when complete, so a failed download never leaves a broken file behind.
    """
    urls = [_clean_url(u) for u in ([url] if isinstance(url, str) else url)]

    if output_path is None:
        output_path = os.path.basename(urls[0])
    elif os.path.isdir(output_path):
        output_path = os.path.join(output_path, os.path.basename(urls[0]))

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    part_path = output_path + ".part"
    last_error = None

    for u in urls:
        for attempt in range(1, retries + 1):
            logger.info(f"Downloading {u} (attempt {attempt}/{retries})")
            try:
                _download(u, part_path)
                os.replace(part_path, output_path)
                logger.info(f"Saved to {output_path}")
                return output_path
            except requests.HTTPError as e:
                last_error = e
                logger.warning(f"HTTP error: {e}")
                if e.response is not None and e.response.status_code < 500:
                    break  # 4xx will not fix itself, go to the next mirror
            except (requests.RequestException, IOError) as e:
                last_error = e
                logger.warning(f"Download failed: {e}")
                time.sleep(2 * attempt)
            finally:
                if os.path.exists(part_path):
                    os.remove(part_path)

    raise RuntimeError(f"Could not download {os.path.basename(output_path)}: {last_error}")


def _ensure_model(filename, folder):
    """Download `folder/filename` into the models directory if it is missing."""
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path):
        return path

    logger.info(f"Model not found, downloading: {filename}")
    urls = [f"{mirror}/{folder}/{filename}" for mirror in MODEL_MIRRORS]
    return HF_download_file(urls, path)


def check_predictors(method):
    """Download the pitch predictor models needed by `method`.

    Supports plain names ("rmvpe"), "a+b" and "hybrid[a+b]".
    """
    if method.startswith("hybrid[") and method.endswith("]"):
        method = method[7:-1]

    for name in method.split("+"):
        if name in PREDICTOR_FILES:
            _ensure_model(PREDICTOR_FILES[name], "predictors")
        else:
            logger.warning(f"No predictor model found for: {name}")


def check_embedders(hubert):
    """Download the embedder model if it is a known one."""
    if hubert in EMBEDDERS:
        _ensure_model(hubert + ".pt", "embedders/fairseq")
    else:
        logger.debug(f"Embedder {hubert} does not need a download")


def load_audio(
    file,
    sample_rate=16000,
    formant_shifting=False,
    formant_qfrency=0.8,
    formant_timbre=0.8,
):
    """Load audio file with optional formant shifting"""
    logger.info(f"Loading audio: {file}")

    try:
        file = file.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
        logger.debug(f"Cleaned file path: {file}")

        if not os.path.isfile(file):
            error_msg = f"Audio file not found: {file}"
            logger.error(error_msg)
            raise FileNotFoundError(f"[ERROR] {error_msg}")

        logger.debug(f"File exists, size: {os.path.getsize(file) / 1024:.2f} KB")

        try:
            logger.debug("Attempting to load with soundfile...")
            audio, sr = sf.read(file, dtype=np.float32)
            logger.debug(f"Loaded with soundfile: sr={sr}, shape={audio.shape}")
        except Exception as sf_error:
            logger.warning(f"Soundfile failed, trying librosa: {sf_error}")
            audio, sr = librosa.load(file, sr=None)
            logger.debug(f"Loaded with librosa: sr={sr}, shape={audio.shape}")

        if len(audio.shape) > 1:
            logger.debug(
                f"Converting stereo to mono, original shape: {audio.shape}"
            )
            audio = librosa.to_mono(audio.T)
            logger.debug(f"Converted to mono, new shape: {audio.shape}")

        if sr != sample_rate:
            logger.info(f"Resampling from {sr}Hz to {sample_rate}Hz")
            audio = librosa.resample(
                audio, orig_sr=sr, target_sr=sample_rate, res_type="soxr_vhq"
            )
            logger.debug(f"Resampled audio shape: {audio.shape}")

        if formant_shifting:
            logger.info("Applying formant shifting")
            logger.debug(
                f"Formant parameters: qfrency={formant_qfrency}, timbre={formant_timbre}"
            )

            try:
                from rvc.lib.backend.stftpitchshift import StftPitchShift

                pitchshifter = StftPitchShift(1024, 32, sample_rate)
                audio = pitchshifter.shiftpitch(
                    audio,
                    factors=1,
                    quefrency=formant_qfrency * 1e-3,
                    distortion=formant_timbre,
                )
                logger.debug("Formant shifting applied successfully")
            except Exception as formant_error:
                logger.error(f"Formant shifting failed: {formant_error}")
                raise

        logger.info(
            f"Audio loaded successfully: shape={audio.shape}, dtype={audio.dtype}"
        )
        return audio.flatten()

    except Exception as e:
        logger.error(f"Error loading audio file: {e}", exc_info=True)
        raise RuntimeError(f"[ERROR] Error reading audio file: {e}")


class Autotune:
    def __init__(self, ref_freqs):
        logger.debug(
            f"Initializing Autotune with {len(ref_freqs)} reference frequencies"
        )
        self.ref_freqs = ref_freqs
        self.note_dict = self.ref_freqs
        logger.debug("Autotune initialized")

    def autotune_f0(self, f0, f0_autotune_strength):
        logger.info(f"Applying autotune with strength: {f0_autotune_strength}")
        logger.debug(
            f"Input f0 shape: {f0.shape}, non-zero values: {np.count_nonzero(f0)}"
        )

        if f0_autotune_strength <= 0:
            logger.debug("Autotune strength is 0, returning original f0")
            return f0

        try:
            autotuned_f0 = np.zeros_like(f0)
            total_notes = len(f0)

            for i, freq in enumerate(f0):
                if freq > 0:
                    closest_note = min(self.note_dict, key=lambda x: abs(x - freq))
                    autotuned_f0[i] = freq + (
                        closest_note - freq
                    ) * f0_autotune_strength
                else:
                    autotuned_f0[i] = 0

            non_zero_f0 = f0[f0 > 0]
            non_zero_autotuned = autotuned_f0[autotuned_f0 > 0]

            if len(non_zero_f0) > 0:
                avg_change = np.mean(
                    np.abs(non_zero_autotuned - non_zero_f0)
                )
                max_change = np.max(
                    np.abs(non_zero_autotuned - non_zero_f0)
                )
                logger.debug(
                    f"Autotune statistics: avg_change={avg_change:.2f}, max_change={max_change:.2f}"
                )

            logger.info(
                f"Autotune applied successfully to {len(non_zero_f0)}/{total_notes} non-zero values"
            )
            return autotuned_f0

        except Exception as e:
            logger.error(f"Failed to apply autotune: {e}")
            return f0
