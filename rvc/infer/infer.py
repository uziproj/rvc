import os
import sys
import torch
import librosa
import logging
import warnings

import numpy as np
import soundfile as sf

warnings.filterwarnings("ignore")

# Import RVC modules - these will work when the package is installed via pip
from rvc.lib.embedders import fairseq
from rvc.tools.cut import cut, restore
from rvc.infer.pipeline import Pipeline
from rvc.utils import clear_gpu_cache, check_predictors, check_embedders, load_audio
from rvc.lib.algorithm.synthesizers import Synthesizer
from rvc.lib.config import Config

# Configure logging to silence noisy libraries
for l in ["torch", "faiss", "omegaconf", "httpx", "httpcore", "faiss.loader", "numba.core", "urllib3", "transformers", "matplotlib"]:
    logging.getLogger(l).setLevel(logging.ERROR)


# Supported audio extensions for batch conversion.
_AUDIO_EXTS = ("wav", "mp3", "flac", "ogg", "opus", "m4a", "mp4",
               "aac", "alac", "wma", "aiff", "webm", "ac3")


# Per-conversion options and their defaults. `f0_method` and `embedder_model`
# are not listed: they come from Config unless passed explicitly.
DEFAULT_OPTIONS = dict(
    pitch=0,
    filter_radius=3,
    index_rate=0.5,
    volume_envelope=1,
    protect=0.5,
    hop_length=64,
    index_path=None,
    export_format="wav",
    resample_sr=0,
    f0_autotune=False,
    f0_autotune_strength=1,
    split_audio=False,
    clean_audio=False,
    clean_strength=0.7,
    formant_shifting=False,
    formant_qfrency=0.8,
    formant_timbre=0.8,
    proposal_pitch=False,
    proposal_pitch_threshold=255.0,
)


class RVClass:
    """Simple RVC inference interface. The model is loaded once and reused.

        from rvc import Config, RVClass

        config = Config(embedder_model="contentvec_base", f0_method="rmvpe")

        with RVClass(config, "model.pth") as rvc:
            rvc.run("in.wav", "out.wav", pitch=12)   # one file
            rvc.run("./audio_folder", pitch=12)      # whole folder

    Every option in ``DEFAULT_OPTIONS`` can be passed as a keyword argument.
    ``f0_method`` and ``embedder_model`` are taken from ``config`` unless you
    override them for a single call, e.g. ``rvc.run("in.wav", f0_method="crepe-large")``.
    """

    def __init__(self, config, pth_path, sid=0, log_level=None):
        if not pth_path or not os.path.isfile(pth_path) or not pth_path.endswith(".pth"):
            raise FileNotFoundError(f"Please enter a valid model path (.pth): {pth_path!r}")

        if log_level is not None:
            from rvc.lib.logging import set_log_level
            set_log_level(log_level)

        from rvc.lib.logging import get_logger
        self._logger = get_logger("RVClass")

        self.config = config
        self.pth_path = pth_path
        self.sid = sid

        self._logger.info(f"Loading voice model: {pth_path}")
        self._converter = VoiceConverter(config, pth_path, sid)

    def _options(self, options):
        """Merge user options with the defaults and make sure the models exist."""
        unknown = set(options) - set(DEFAULT_OPTIONS) - {"f0_method", "embedder_model"}
        if unknown:
            raise TypeError(f"Unknown option(s): {', '.join(sorted(unknown))}")

        merged = {**DEFAULT_OPTIONS, **options}
        merged["f0_method"] = options.get("f0_method") or self.config.f0_method
        merged["embedder_model"] = options.get("embedder_model") or self.config.embedder_model

        check_predictors(merged["f0_method"])
        check_embedders(merged["embedder_model"])
        return merged

    def _convert_file(self, input_path, output_path, options):
        self._logger.info(f"Converting '{input_path}' -> '{output_path}'")
        if os.path.exists(output_path):
            os.remove(output_path)
        self._converter.convert_audio(
            audio_input_path=input_path,
            audio_output_path=output_path,
            **options,
        )

    def convert(self, input_path, output_path="./output.wav", **options):
        """Convert one audio file. Returns False if the input file is missing."""
        if not os.path.isfile(input_path):
            self._logger.warning(f"Input file not found: {input_path}")
            return False

        self._convert_file(input_path, output_path, self._options(options))
        return True

    def convert_batch(self, input_dir, **options):
        """Convert every audio file in a folder.

        Results are saved next to the originals as ``<name>_output.<format>``.
        """
        files = sorted(
            f for f in os.listdir(input_dir)
            if f.lower().endswith(_AUDIO_EXTS)
            and not os.path.splitext(f)[0].endswith("_output")  # skip old results
        )
        if not files:
            self._logger.warning("No audio files found.")
            return False

        options = self._options(options)
        self._logger.info(f"Found {len(files)} audio files.")

        for name in files:
            output = os.path.splitext(name)[0] + f"_output.{options['export_format']}"
            self._convert_file(
                os.path.join(input_dir, name), os.path.join(input_dir, output), options
            )

        self._logger.info("Batch conversion complete.")
        return True

    def run(self, input_path, output_path="./output.wav", **options):
        """Convert a file, or a whole folder if ``input_path`` is a directory."""
        if os.path.isdir(input_path):
            return self.convert_batch(input_path, **options)
        return self.convert(input_path, output_path, **options)

    def cleanup(self):
        """Release GPU memory."""
        self._converter.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.cleanup()
        return False


def infer_main(config, pth_path=None, input_path=None, output_path="./output.wav", sid=0, **options):
    """One-shot conversion (loads the model on every call).

    Kept for backwards compatibility. For several files, use :class:`RVClass`.
    """
    with RVClass(config, pth_path, sid) as rvc:
        return rvc.run(input_path, output_path, **options)


# Alias used by the README and older scripts.
run_inference_script = infer_main


class VoiceConverter:
    def __init__(self, config, model_path, sid = 0):
        self.config = config
        self.device = config.device
        self.hubert_model = None
        self.tgt_sr = None
        self.net_g = None
        self.vc = None
        self.cpt = None
        self.version = None
        self.n_spk = None
        self.use_f0 = None
        self.loaded_model = None
        self.vocoder = "Default"
        self.sample_rate = 16000
        self.sid = sid
        self.get_vc(model_path, sid)

    def convert_audio(
        self,
        audio_input_path,
        audio_output_path,
        index_path,
        embedder_model,
        pitch,
        f0_method,
        index_rate,
        volume_envelope,
        protect,
        hop_length,
        filter_radius,
        export_format,
        resample_sr = 0,
        f0_autotune=False,
        f0_autotune_strength=1,
        split_audio=False,
        clean_audio=False,
        clean_strength=0.7,
        formant_shifting=False,
        formant_qfrency=0.8,
        formant_timbre=0.8,
        proposal_pitch=False,
        proposal_pitch_threshold=255.0
    ):
        try:
            audio = load_audio(audio_input_path, self.sample_rate, formant_shifting=formant_shifting, formant_qfrency=formant_qfrency, formant_timbre=formant_timbre)
            audio_max = np.abs(audio).max() / 0.95
            if audio_max > 1: audio /= audio_max

            if not self.hubert_model:
                if self.config.hubert_model is not None:
                    self.hubert_model = self.config.hubert_model
                else:
                    check_embedders(embedder_model)
                    embedder_model_path = os.path.join(os.getcwd(), "assets", "models", embedder_model + ".pt")
                    if not os.path.exists(embedder_model_path): raise FileNotFoundError(f"[ERROR] Not found embedder: {embedder_model}")

                    models = fairseq.load_model(embedder_model_path).to(self.device).eval()
                    self.hubert_model = models.half() if self.config.is_half else models.float()

            if split_audio:
                chunks = cut(
                    audio,
                    self.sample_rate,
                    db_thresh=-60,
                    min_interval=500
                )
                print(f"[INFO] Split Total: {len(chunks)}")
            else: chunks = [(audio, 0, 0)]

            converted_chunks = [
                (
                    start,
                    end,
                    self.vc.pipeline(
                        model=self.hubert_model,
                        net_g=self.net_g,
                        sid=self.sid,
                        audio=waveform,
                        f0_up_key=pitch,
                        f0_method=f0_method,
                        file_index=(
                            (index_path or "").strip().strip('"').strip("\n").strip('"').strip().replace("trained", "added")
                        ),
                        index_rate=index_rate,
                        pitch_guidance=self.use_f0,
                        filter_radius=filter_radius,
                        volume_envelope=volume_envelope,
                        version=self.version,
                        protect=protect,
                        hop_length=hop_length,
                        energy_use=self.energy,
                        f0_autotune=f0_autotune,
                        f0_autotune_strength=f0_autotune_strength,
                        proposal_pitch=proposal_pitch,
                        proposal_pitch_threshold=proposal_pitch_threshold
                    )
                ) for waveform, start, end in chunks
            ]

            audio_output = restore(
                converted_chunks,
                total_len=len(audio),
                dtype=converted_chunks[0][2].dtype
            ) if split_audio else converted_chunks[0][2]

            if self.tgt_sr != resample_sr and resample_sr > 0:
                audio_output = librosa.resample(audio_output, orig_sr=self.tgt_sr, target_sr=resample_sr, res_type="soxr_vhq")
                self.tgt_sr = resample_sr

            if clean_audio:
                from rvc.tools.noisereduce import reduce_noise
                audio_output = reduce_noise(
                    y=audio_output,
                    sr=self.tgt_sr,
                    prop_decrease=clean_strength,
                    device=self.device
                )

            sf.write(audio_output_path, audio_output, self.tgt_sr, format=export_format)
        except Exception as e:
            import traceback
            print(traceback.format_exc())
            print(f"[ERROR] An error has occurred: {e}")

    def get_vc(self, weight_root, sid):
        if sid == "" or sid == []:
            self.cleanup()
            clear_gpu_cache()

        if not self.loaded_model or self.loaded_model != weight_root:
            self.loaded_model = weight_root
            self.load_model()
            if self.cpt is not None: self.setup()

    def cleanup(self):
        if self.hubert_model is not None:
            del self.net_g, self.n_spk, self.vc, self.hubert_model, self.tgt_sr
            self.hubert_model = self.net_g = self.n_spk = self.vc = self.tgt_sr = None
            clear_gpu_cache()
        if hasattr(self, 'cpt'):
            del self.cpt
            self.cpt = None
        clear_gpu_cache()

    def load_model(self):
        if os.path.isfile(self.loaded_model): self.cpt = torch.load(self.loaded_model, map_location="cpu")
        else: self.cpt = None

    def setup(self):
        if self.cpt is not None:
            self.tgt_sr = self.cpt["config"][-1]
            self.cpt["config"][-3] = self.cpt["weight"]["emb_g.weight"].shape[0]

            self.use_f0 = self.cpt.get("f0", 1)
            self.version = self.cpt.get("version", "v1")
            self.vocoder = self.cpt.get("vocoder", "Default")
            self.energy = self.cpt.get("energy", False)

            if self.vocoder != "Default": self.config.is_half = False
            self.net_g = Synthesizer(*self.cpt["config"], use_f0=self.use_f0, text_enc_hidden_dim=768 if self.version == "v2" else 256, vocoder=self.vocoder, energy=self.energy)
            del self.net_g.enc_q

            self.net_g.load_state_dict(self.cpt["weight"], strict=False)
            self.net_g.eval().to(self.device)
            self.net_g = (self.net_g.half() if self.config.is_half else self.net_g.float())
            self.n_spk = self.cpt["config"][-3]

            self.vc = Pipeline(self.tgt_sr, self.config)
