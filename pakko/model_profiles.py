import re
from dataclasses import dataclass

from pakko.config import ReasoningEffort

EFFORTS: tuple[ReasoningEffort, ...] = ("none", "low", "medium", "high", "xhigh")


@dataclass(frozen=True, slots=True)
class ModelProfile:
    model: str
    context_window: int
    max_output: int
    input_price: float
    cached_input_price: float
    cache_write_price: float
    output_price: float
    efforts: tuple[ReasoningEffort, ...] = EFFORTS
    tools: tuple[str, ...] = ("function", "web_search", "code_interpreter")
    structured_outputs: bool = True
    streaming: bool = True
    file_input: bool = True
    image_input: bool = True

    def benchmark_settings(self) -> dict[str, str | float]:
        return {
            "openai_model": self.model,
            "openai_input_price_usd_per_million": self.input_price,
            "openai_cached_input_price_usd_per_million": self.cached_input_price,
            "openai_cache_write_price_usd_per_million": self.cache_write_price,
            "openai_output_price_usd_per_million": self.output_price,
        }


MODEL_PROFILES = {
    profile.model: profile
    for profile in (
        ModelProfile("gpt-6-luna", 1_050_000, 128_000, 0.10, 0.01, 0.125, 0.50),
        ModelProfile("gpt-5.4", 1_050_000, 128_000, 2.50, 0.25, 2.50, 15.00),
        ModelProfile("gpt-5.4-mini", 400_000, 128_000, 0.75, 0.075, 0.75, 4.50),
    )
}


def model_profile(model: str) -> ModelProfile | None:
    family = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model)
    return MODEL_PROFILES.get(family)
