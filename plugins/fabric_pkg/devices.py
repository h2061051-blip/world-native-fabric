"""Episode 3 — architecture theory: the device architecture catalogue.

Inside the Minecraft world you declare the *architecture* of any device —
physical, digital, mechanical, or neural — the way a schematic declares a chip.
Once declared, it behaves like that device *inside the world*: ports, declared
world-rate latency, declared cost, and a provider binding that decides which
real backend produces the output (an internal engine, or a real-world LLM API
through the bridge).

The declared frames below mirror what real laboratories ship: their *declared
specs* are part of the architecture; the tokens they emit are real and come
from a real backend bound by the bridge.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DeviceArchitecture:
    name: str
    kind: str                 # "llm" | "physical" | "digital" | "graphics"
    vendor: str
    description: str
    provider: str             # "internal" | "openai-compatible" | "gemini" | ...
    model_id: str = ""        # provider model id (e.g. "gpt-4o-mini")
    world_tokens_per_second: float = 0.0   # declared latency (world rate)
    cost_in_per_mtok: float = 0.0          # declared USD per 1M input tokens
    cost_out_per_mtok: float = 0.0
    context_tokens: int = 128_000
    ports: dict = field(default_factory=lambda: {"in": "text", "out": "text"})
    declared: dict = field(default_factory=dict)   # arbitrary declared specs

    def report(self) -> str:
        lines = [
            f"# Declared device architecture: {self.name}",
            f"  {self.description}",
            f"  kind                   : {self.kind}",
            f"  vendor                 : {self.vendor}",
            f"  provider binding       : {self.provider}"
            + (f" (model {self.model_id})" if self.model_id else ""),
            f"  world latency          : {self.world_tokens_per_second:g} tokens/s "
            f"(declared, world rate)",
            f"  declared cost          : ${self.cost_in_per_mtok:g}/1M in, "
            f"${self.cost_out_per_mtok:g}/1M out",
            f"  context                : {self.context_tokens} tokens",
            f"  ports                  : {self.ports}",
        ]
        for k, v in self.declared.items():
            lines.append(f"  declared {k:<16}: {v}")
        return "\n".join(lines)

    def tokens_to_world_seconds(self, tokens: int) -> float:
        if self.world_tokens_per_second <= 0:
            return 0.0
        return tokens / self.world_tokens_per_second

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens / 1e6 * self.cost_in_per_mtok
                + completion_tokens / 1e6 * self.cost_out_per_mtok)


# ---------------------------------------------------------------------------
# LLM frames — architectures as companies would declare them
# ---------------------------------------------------------------------------
_FRAMES = {}

def _frame(name, vendor, desc, provider, model_id, ctx, wps, cost_in, cost_out,
           **declared):
    d = DeviceArchitecture(
        name=name, kind="llm", vendor=vendor, description=desc,
        provider=provider, model_id=model_id,
        world_tokens_per_second=wps,
        cost_in_per_mtok=cost_in, cost_out_per_mtok=cost_out,
        context_tokens=ctx, declared=declared)
    _FRAMES[d.name] = d
    return d


_frame("gpt-4o-frame", "OpenAI", "flagship multimodal reasoning frame; the "
       "device OpenAI sits behind",
       "openai-compatible", "gpt-4o-mini", 128_000, 420.0, 2.50, 7.50,
       params="1.8T (reported, MoE)", layers=120, vocab=200_000,
       modalities="text,image,audio")
_frame("gemini-2.5-frame", "Google DeepMind", "multimodal thinking frame on TPU "
       "pods; declarable per-request thinking budget",
       "gemini", "gemini-2.5-flash", 1_000_000, 640.0, 0.30, 2.50,
       params="~500B (reported)", tpuv4_budget="8x unit", modalities="text,image,audio,video")
_frame("claude-3.5-frame", "Anthropic", "constitutional reasoning frame with "
       "interpretation layers on declared ASIC fabric",
       "anthropic-compatible", "claude-3-5-sonnet-latest", 200_000, 210.0, 3.00, 15.00,
       params="~300B (reported)", organisation="declared", context="200K")
_frame("grok-3-frame", "xAI", "noisy real-time reasoning frame tuned for speed "
       "on the declared colossus cluster",
       "xai-compatible", "grok-3-mini", 131_072, 900.0, 0.15, 0.60,
       params="~300B (reported)", cluster="declared-colossus")

# ---------------------------------------------------------------------------
# Non-LLM devices — proving "declare any architecture"
# ---------------------------------------------------------------------------
_OTHER = {}

def _other(name, kind, vendor, desc, provider, **declared):
    d = DeviceArchitecture(name=name, kind=kind, vendor=vendor,
                           description=desc, provider=provider,
                           declared=declared)
    _OTHER[d.name] = d
    return d


_other("quarry-engine", "physical", "Netherite Co.", "steam-borer that extracts "
       "a real block from the registry",
       "internal", yield_per_tick=1, durability=1e6)
_other("chunk-renderer", "graphics", "ChunkForge", "real isometric render of a "
       "declared world region",
       "internal", resolution="ansi")
_other("compiler-device", "digital", "Redstone Logic Works", "assembles .rda "
       "redstone assembly into bytecode",
       "internal", word="32-bit", passes=2)

DEVICES: dict[str, DeviceArchitecture] = {**_FRAMES, **_OTHER}


def _merge_fabric_models() -> dict[str, DeviceArchitecture]:
    """Episode 4: the world-native model fabric is a declared cluster
    component.  Its per-model device records join the catalogue so
    `world archs` and `get_device` see them; the functional block is
    fabric.py's OpenAI-compatible fabric server."""
    try:
        from .openhands_models import FABRIC_MODELS
        return dict(FABRIC_MODELS)
    except Exception:
        return {}


def get_device(name: str) -> DeviceArchitecture:
    merged = DEVICES | _merge_fabric_models()
    try:
        return merged[name]
    except KeyError:
        raise KeyError(f"unknown device {name!r}; available: "
                       f"{', '.join(sorted(merged))}") from None


def all_devices() -> list[DeviceArchitecture]:
    order = ["gpt-4o-frame", "gemini-2.5-frame", "claude-3.5-frame",
             "grok-3-frame", "quarry-engine", "chunk-renderer",
             "compiler-device"]
    base = [DEVICES[k] for k in order if k in DEVICES]
    fabric = _merge_fabric_models()

    def _key(name):
        return (0 if name in order else 1, name)
    extras = sorted((fabric[k] for k in fabric), key=lambda d: _key(d.name))
    seen = {d.name for d in base}
    return base + [d for d in extras if d.name not in seen]