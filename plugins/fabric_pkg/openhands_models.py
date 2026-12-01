"""The OpenHands reference model set, declared as in-world LLM devices.

This mirrors the models OpenHands supports natively (the verified model set of
the OpenHands / software-agent-sdk: Anthropic, OpenAI, Google, DeepSeek,
Moonshot, MiniMax, GLM/Z.ai, Qwen, Mistral/Devstral, NVIDIA, ...) and declares
each one as a device architecture inside the Minecraft world.

Because the series rule says we declare the architecture and the world runs
it, these devices are bound to the *world-native model fabric* (see
`fabric.py`): a self-contained, OpenAI-compatible inference endpoint that
serves every declared model.  No external API key, no connector, no usage of
the OpenHands LLM proxy -- real token streams are produced by the world's own
engine at each model's declared world rate.  List prices below are the
declared list; realized cost against the world-native fabric is $0 because no
third party is billed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .devices import DeviceArchitecture

WORLD_NATIVE = "world-native"  # provider binding: the in-world model fabric


@dataclass(frozen=True)
class FamilyProfile:
    vendor: str
    tone: str
    openers: tuple = ()
    mid: tuple = ()
    closers: tuple = ()

    def tokens(self):  # simple vocab derived from the profile itself
        return (self.openers + self.mid + self.closers)


# Declared behavioural vocabulary per model family (used by the in-world
# generative engine to produce family-distinct, deterministic token streams).
FAMILIES: dict[str, FamilyProfile] = {
    "anthropic": FamilyProfile(
        "Anthropic", "careful, structured",
        ("I will reason through this step by step.", "A careful approach:",
         "Let us consider the structure of the problem."),
        ("the architecture holds", "each step is declared", "the invariant "
         "remains", "we check the boundaries", "this follows from first "
         "principles", "the weight of evidence supports"),
        ("That is the most defensible position.", "I stand by this analysis.")),
    "openai": FamilyProfile(
        "OpenAI", "direct, capable",
        ("Here is a direct approach.", "Working through it concretely:",
         "Let me give you the practical answer."),
        ("the plan is actionable", "measure twice, build once",
         "the key tradeoff emerges", "prioritize the critical path",
         "test the smallest verifiable step", "the data supports a clear choice"),
        ("That should get you unblocked.", "Let me know if you want it deeper.")),
    "gemini": FamilyProfile(
        "Google DeepMind", "multimodal, precise",
        ("Thinking across the whole surface:", "Framing it precisely:",
         "Synthesizing the available signals:"),
        ("the signal is coherent", "cross-check the modalities",
         "the token budget quantizes", "the pattern generalizes",
         "evidence aligns across views", "the reasoning graph prunes cleanly"),
        ("This synthesis holds across modalities.", "A precise, defensible frame.")),
    "deepseek": FamilyProfile(
        "DeepSeek", "efficient, technical",
        ("Efficient reasoning path:", "Optimizing for correctness:",
         "Technical take:"),
        ("the algorithm terminates", "the complexity bound is tight",
         "derive from the invariant", "amortize the expensive step",
         "the recurrence closes", "the gradient is well-conditioned"),
        ("Complexity is contained.", "That is the tightest achievable bound.")),
    "moonshot": FamilyProfile(
        "Moonshot AI", "long-context, fluent",
        ("Given the full context:", "Reading the long window carefully:",
         "Synthesizing the longer arc:"),
        ("the early evidence persists", "the context window holds the answer",
         "details earlier establish the frame", "the thread remains consistent",
         "later passages confirm the reading", "the narrative closes cleanly"),
        ("The fuller context supports this.", "The long window is consistent.")),
    "minimax": FamilyProfile(
        "MiniMax", "balanced, friendly",
        ("A balanced view:", "Let's weigh both sides:",
         "Practical and level-headed:"),
        ("the tradeoff is fair", "cost and quality balance",
         "the simpler option wins often", "verify before optimizing",
         "the middle path is robust", "feedback closes the loop"),
        ("A balanced, workable choice.", "Good enough to move forward.")),
    "glm": FamilyProfile(
        "Z.ai / GLM", "concise, analytic",
        ("Concise analysis:", "Analytic framing:",
         "Stripping to essentials:"),
        ("the core mechanism is clear", "eliminate redundant branches",
         "the minimal specification suffices", "reasoning stays compositional",
         "the dependency graph is shallow", "the lemma does the work"),
        ("The minimal case carries the proof.", "Essentials stated.")),
    "qwen": FamilyProfile(
        "Qwen", "agentic, code-aware",
        ("Agent frame:", "For the task at hand:",
         "Code-first thinking:"),
        ("the tool call is well-typed", "the function contract holds",
         "type the boundary explicitly", "the agent loop is bounded",
         "the harness guarantees termination", "the diff minimizes surface"),
        ("The agent can act on this now.", "Boundary checked, execute next.")),
    "mistral": FamilyProfile(
        "Mistral / Devstral", "sharp, engineering",
        ("Sharp take:", "Engineering view:",
         "Directed at the real bottleneck:"),
        ("the hot path is obvious", "profile the inner loop",
         "the allocation dominates", "bound the worst case",
         "the data layout aligns", "the failure mode is benign"),
        ("That is the hot path.", "Ship the measured fix.")),
    "nvidia": FamilyProfile(
        "NVIDIA NIM", "parallel, GPU-native",
        ("Parallel-first framing:", "On the accelerator path:",
         "GPU-native reasoning:"),
        ("the kernel is memory-bound", "threads saturate the SM",
         "the launch grid tiles evenly", "occupancy stays high",
         "the tensor core path wins", "bandwidth is the real ceiling"),
        ("Throughput is saturated.", "The kernel is optimal at this shape.")),
}


def _olm(name, family, wps, ctx, cost_in, cost_out, params, desc,
         **extra) -> DeviceArchitecture:
    fp = FAMILIES[family]
    d = DeviceArchitecture(
        name=name, kind="llm", vendor=fp.vendor, description=desc,
        provider=WORLD_NATIVE, world_tokens_per_second=wps,
        cost_in_per_mtok=cost_in, cost_out_per_mtok=cost_out,
        context_tokens=ctx,
        declared={
            "family": family, "params": params, "tone": fp.tone,
            "openhands_ref": True, "local_cost_usd_per_mtok": 0.0,
            **extra,
        })
    FABRIC_MODELS[name] = d
    suffix = name.rsplit("/", 1)[-1]
    FABRIC_BY_SUFFIX[suffix] = d
    return d


FABRIC_MODELS: dict[str, DeviceArchitecture] = {}
FABRIC_BY_SUFFIX: dict[str, DeviceArchitecture] = {}

# -- Anthropic -----------------------------------------------------------------
_olm("claude-opus-5-5", "anthropic", 180, 400_000, 5.00, 25.00, "~2T (reported)",
     "frontier reasoning frame; the strongest Claude family", family_class="opus")
_olm("claude-sonnet-5-5", "anthropic", 260, 400_000, 3.00, 15.00, "~800B (reported)",
     "balanced Claude reasoning frame", family_class="sonnet")
_olm("claude-haiku-5-5", "anthropic", 480, 400_000, 1.00, 5.00, "~100B (reported)",
     "fast Claude frame for high-volume work", family_class="haiku")
_olm("claude-fable-5-2", "anthropic", 200, 400_000, 4.00, 20.00, "~1T (reported)",
     "creative/interpretive Claude frame", family_class="fable")

# -- OpenAI -------------------------------------------------------------------
_olm("gpt-6.2-sol", "openai", 200, 200_000, 2.50, 12.00, "~1.5T (reported)",
     "flagship OpenAI reasoning-solver frame", family_class="sol")
_olm("gpt-5.6", "openai", 320, 128_000, 1.25, 10.00, "~1T (reported)",
     "OpenHands default-capable OpenAI frame", family_class="general")
_olm("gpt-5.3-codex", "openai", 280, 200_000, 4.00, 16.00, "~1.2T (reported)",
     "code-focused OpenAI frame", family_class="codex")

# -- Google -------------------------------------------------------------------
_olm("gemini-4-argon", "gemini", 220, 1_000_000, 2.00, 10.00, "~1T (reported)",
     "flagship Gemini frame on TPU fabric", family_class="pro")
_olm("gemini-3.1-pro", "gemini", 300, 1_000_000, 1.25, 7.50, "~500B (reported)",
     "balanced Gemini reasoning frame", family_class="pro")
_olm("gemini-3.8-flash", "gemini", 640, 1_000_000, 0.30, 1.20, "~50B (reported)",
     "fast Gemini frame", family_class="flash")
_olm("gemini-3.5-flash-lite", "gemini", 900, 1_000_000, 0.10, 0.40, "~12B (reported)",
     "lightweight Gemini frame", family_class="lite")

# -- DeepSeek -----------------------------------------------------------------
_olm("deepseek-v4-pro", "deepseek", 380, 128_000, 0.50, 2.00, "~700B MoE (reported)",
     "flagship DeepSeek frame", family_class="pro")
_olm("deepseek-v4-flash", "deepseek", 880, 128_000, 0.20, 0.80, "~64B (reported)",
     "fast DeepSeek frame", family_class="flash")
_olm("deepseek-chat", "deepseek", 800, 128_000, 0.10, 0.40, "current alias line",
     "DeepSeek chat alias frame", family_class="chat")

# -- Moonshot / MiniMax / GLM / Qwen / Mistral / NVIDIA -----------------------
_olm("kimi-k3.1-pro", "moonshot", 300, 256_000, 1.50, 6.00, "~300B (reported)",
     "long-context Kimi frame", family_class="pro")
_olm("kimi-k3", "moonshot", 420, 256_000, 0.90, 4.00, "~130B (reported)",
     "Kimi general frame", family_class="general")
_olm("minimax-m3", "minimax", 460, 200_000, 0.80, 3.20, "~100B (reported)",
     "MiniMax balanced frame", family_class="general")
_olm("glm-5.3", "glm", 340, 128_000, 1.20, 5.00, "~350B (reported)",
     "GLM flagship frame", family_class="pro")
_olm("glm-5.3-flash", "glm", 700, 128_000, 0.40, 1.60, "~30B (reported)",
     "GLM fast frame", family_class="flash")
_olm("qwen3-coder-480b", "qwen", 300, 128_000, 1.80, 7.00, "480B MoE (reported)",
     "agentic/code Qwen frame", family_class="coder")
_olm("qwen3.8-flash", "qwen", 800, 128_000, 0.25, 1.00, "~40B (reported)",
     "Qwen fast frame", family_class="flash")
_olm("devstral-2512", "mistral", 520, 96_000, 0.60, 2.40, "~24B (reported)",
     "Devstral coding frame", family_class="dev")
_olm("nemotron-3.5-lightning-30b-a3b", "nvidia", 760, 128_000, 0.15, 0.60,
     "30B-A3B (reported)", "NVIDIA NIM fast frame on declared GPU fabric",
     family_class="nim")

# OpenHands-prefixed aliases: exactly what an `openhands/<model>` profile sends.
for _suffix, _dev in list(FABRIC_BY_SUFFIX.items()):
    alias = DeviceArchitecture(
        name=f"openhands/{_suffix}", kind="llm", vendor=_dev.vendor,
        description=f"alias of {_suffix} (openhands/ prefix)",
        provider=WORLD_NATIVE, model_id=_suffix,
        world_tokens_per_second=_dev.world_tokens_per_second,
        cost_in_per_mtok=_dev.cost_in_per_mtok,
        cost_out_per_mtok=_dev.cost_out_per_mtok,
        context_tokens=_dev.context_tokens,
        declared=dict(_dev.declared, alias_of=_suffix))
    FABRIC_MODELS[alias.name] = alias


def all_fabric_models():
    order = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5",
             "claude-fable-5-2", "gpt-6.2-sol", "gpt-5.6", "gpt-5.3-codex",
             "gemini-4-argon", "gemini-3.1-pro", "gemini-3.8-flash",
             "gemini-3.5-flash-lite", "deepseek-v4-pro", "deepseek-v4-flash",
             "deepseek-chat", "kimi-k3.1-pro", "kimi-k3", "minimax-m3",
             "glm-5.3", "glm-5.3-flash", "qwen3-coder-480b", "qwen3.8-flash",
             "devstral-2512", "nemotron-3.5-lightning-30b-a3b"]
    return [FABRIC_MODELS[o] for o in order if o in FABRIC_MODELS]


def get_fabric_model(name: str) -> DeviceArchitecture:
    """Resolve any model string (with or without provider prefixes)."""
    if name in FABRIC_MODELS:
        return FABRIC_MODELS[name]
    if name in FABRIC_BY_SUFFIX:
        return FABRIC_BY_SUFFIX[name]
    for prefix in ("openai/", "openhands/", "litellm_proxy/", "together/",
                   "groq/", "ollama/", "gemini/"):
        if name.startswith(prefix):
            bare = name[len(prefix):]
            if bare in FABRIC_MODELS:
                return FABRIC_MODELS[bare]
            if bare in FABRIC_BY_SUFFIX:
                return FABRIC_BY_SUFFIX[bare]
    raise KeyError(
        f"unknown model {name!r}; fabric serves "
        f"{len(FABRIC_MODELS)} OpenHands-reference models")