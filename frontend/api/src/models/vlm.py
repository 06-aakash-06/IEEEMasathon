"""
src/models/vlm.py - Moondream2 zero-shot Vision-Language Model damage rating.
Prompts Moondream2 for a 0-10 structural damage rating and normalizes it to [0, 1].
Never fine-tuned -- this is a pure zero-shot signal, and its own free-text answer doubles
as a second, independent explanation trace (surfaced verbatim in Screen 3).

Moondream2 weights are ~3.7GB. Loading is lazy (first call to assess_image) and gated behind
`enabled`, because on a slow/offline connection attempting this download would hang for hours.
Set enabled=True (or env var ENABLE_MOONDREAM=1) once weights are cached or bandwidth allows.
"""
import os
import re
from typing import Dict, Any, Optional, Union
from PIL import Image
import torch
import torch.nn as nn

from src.models.registry import register_model

MOONDREAM_MODEL_ID = "vikhyatk/moondream2"
MOONDREAM_REVISION = "2024-08-26"
DAMAGE_PROMPT = (
    "You are assessing a post-hurricane satellite image tile for structural damage. "
    "On a scale from 0 (no visible damage, intact structures) to 10 (severe structural damage: "
    "missing roofs, blue tarps, standing floodwater, collapsed structures, debris fields), "
    "rate the visible damage. Respond with the number first, then a short justification."
)


@register_model("vlm")
class VLMReasoningSignal(nn.Module):
    """
    Zero-shot Moondream2 VLM damage-rating wrapper. Not a trainable classifier -- forward()/
    get_damage_probability() exist only for ensemble interface compatibility; real inference
    goes through assess_image(), which the pipeline calls directly on the raw PIL image.
    """
    def __init__(
        self,
        model_id: str = MOONDREAM_MODEL_ID,
        enabled: Optional[bool] = None,
        device: str = "cpu",
        **kwargs
    ):
        super().__init__()
        self.model_id = model_id
        self.device = device
        self.enabled = enabled if enabled is not None else (os.environ.get("ENABLE_MOONDREAM", "0") == "1")
        self.is_vlm_loaded = False
        self.load_error: Optional[str] = None
        self.model = None
        self.tokenizer = None
        # Dummy parameter so this nn.Module has a device/dtype and participates in .to() calls cleanly.
        self._device_anchor = nn.Parameter(torch.zeros(1), requires_grad=False)

    def _lazy_load(self) -> bool:
        """Attempts to load Moondream2 on first real use. Returns True if usable."""
        if self.is_vlm_loaded:
            return True
        if not self.enabled:
            return False
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id, trust_remote_code=True, revision=MOONDREAM_REVISION
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=MOONDREAM_REVISION)
            self.model.to(self.device)
            self.model.eval()
            self.is_vlm_loaded = True
            return True
        except Exception as e:
            self.load_error = str(e)
            self.is_vlm_loaded = False
            return False

    @staticmethod
    def _parse_rating(text: str) -> Optional[float]:
        """Extracts the first 0-10 number from Moondream's free-text answer."""
        match = re.search(r"(\d+(\.\d+)?)", text)
        if not match:
            return None
        val = float(match.group(1))
        return max(0.0, min(10.0, val))

    def assess_image(self, image: Image.Image) -> Dict[str, Any]:
        """
        Runs zero-shot damage assessment on a single PIL image.
        Returns damage_score in [0, 1], confidence, raw_answer (verbatim explanation trace).
        """
        if not self._lazy_load():
            reason = self.load_error or "VLM disabled in this environment (set ENABLE_MOONDREAM=1)"
            return {
                'damage_score': 0.5,
                'confidence': 0.0,
                'raw_answer': f"[Moondream2 unavailable: {reason}]",
                'visual_cues': ['VLM offline - auxiliary signal disabled'],
                'is_active': False
            }

        try:
            with torch.no_grad():
                if hasattr(self.model, "query"):
                    answer = self.model.query(image, DAMAGE_PROMPT)["answer"]
                else:
                    enc_image = self.model.encode_image(image)
                    answer = self.model.answer_question(enc_image, DAMAGE_PROMPT, self.tokenizer)

            rating = self._parse_rating(answer)
            if rating is None:
                return {
                    'damage_score': 0.5,
                    'confidence': 0.3,
                    'raw_answer': answer,
                    'visual_cues': ['Could not parse numeric rating from VLM response'],
                    'is_active': True
                }
            return {
                'damage_score': rating / 10.0,
                'confidence': 0.7,
                'raw_answer': answer,
                'visual_cues': [answer],
                'is_active': True
            }
        except Exception as e:
            return {
                'damage_score': 0.5,
                'confidence': 0.0,
                'raw_answer': f"[Moondream2 inference failed: {e}]",
                'visual_cues': ['VLM inference error'],
                'is_active': False
            }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """PyTorch module compatibility only -- real inference uses assess_image()."""
        batch_size = x.shape[0]
        return torch.zeros((batch_size, 2), device=x.device, dtype=torch.float32)

    def get_damage_probability(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full((x.shape[0],), 0.5, device=x.device, dtype=torch.float32)
