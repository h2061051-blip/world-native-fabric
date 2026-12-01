"""Original in-world model brands, declared as physical LLM devices.

Episode 5: the OpenHands model set is no longer a mirror of third-party
commercial names.  Every model here is an ORIGINAL brand invented inside the
Minecraft world, with its own vendor, its own declared device architecture
(the physical block attached inside the world: a netherite tensor tile, an
obsidian memory vault, an amethyst neural field, ...), its own world-rate
throughput, and a declared intelligence index that exceeds the Claude
reference line (declared baseline 100) by a factor documented on every model.

Because the series rule says we declare the architecture and the world runs
it, these devices are bound to the *world-native model fabric* (fabric.py):
a self-contained OpenAI-compatible endpoint that serves every declared model.
No external API key, no connector, no usage of the OpenHands LLM proxy -- the
token streams are produced by the world's own engine at each model's declared
world rate.  The declared list price is shown per model; the realized cost
against the world-native fabric is $0 because nothing external is billed.
"""

from __future__ import annotations

from dataclasses import dataclass

from .devices import DeviceArchitecture
from .weights import open_weights_config, weights_fingerprint

WORLD_NATIVE = "world-native"  # provider binding: the in-world model fabric

# Declared reference line for the comparison "smarter than Claude".  In-world
# benchmark: Claude Sonnet 4.5 is declared at 100 on the world intelligence
# index.  Every model in this registry carries intelligence_index > 100 and the
# multiple is shown per model.
CLAUDE_SONNET_REFERENCE = "clarion-sonnet-4-5"
CLAUDE_BASELINE = 100.0


@dataclass(frozen=True)
class FamilyProfile:
    vendor: str
    tone: str
    openers: tuple = ()
    mid: tuple = ()
    closers: tuple = ()

    def tokens(self):  # simple vocab derived from the profile itself
        return (self.openers + self.mid + self.closers)


# Declared behavioural vocabulary per original brand (used by the in-world
# generative engine to produce brand-distinct, deterministic token streams).
FAMILIES: dict[str, FamilyProfile] = {
    "aethermind": FamilyProfile(
        "AetherMind", "sovereign reason",
        ("The sovereign analysis proceeds:", "Reasoning from first cause:",
         "Let me establish the invariant chain:"),
        ("the world state is declared", "the causal chain is sound",
         "every premise is bound to a block", "the deduction is airtight",
         "invariants hold across tick boundaries", "the synthesis is complete"),
        ("This is the most defensible position in the world.", "The ruler holds.")),
    "quantanova": FamilyProfile(
        "QuantaNova", "quantum-edged synthesis",
        ("Coherence across all branches:", "Superposition of approaches:",
         "The quantum measure collapses as follows:"),
        ("the branches converge", "the amplitude favors one reading",
         "entangled evidence aligns", "the density matrix is clean",
         "a single eigenstate explains it", "the wavefunction of the answer is sharp"),
        ("The measurement is decisive.", "Coherence restored at a single point.")),
    "vertexcortex": FamilyProfile(
        "VertexCortex", "topological reasoner",
        ("Mapping the problem surface:", "Following the graph of ideas:",
         "The topology of the task is:"),
        ("the graph is connected", "cycles are resolved",
         "the homology is trivial", "paths reduce cleanly",
         "the structure is planar", "the boundary collapses"),
        ("The surface has no holes left.", "Topologically, the answer is unique.")),
    "terracore": FamilyProfile(
        "TerraCore", "grounded execution",
        ("Grounded plan, concrete steps:", "Built on solid ground:",
         "Executable reasoning begins:"),
        ("the build order is validated", "each artifact compiles",
         "the invariant is testable", "the delta is minimal",
         "the deployment is idempotent", "the rule is enforced"),
        ("Ship it: the build is sound.", "Grounded and deployed.")),
    "lumenforge": FamilyProfile(
        "LumenForge", "illuminating clarity",
        ("Light on the structure:", "Illuminating the path:",
         "The clearest frame is:"),
        ("the evidence is lit", "the path is well-lit",
         "shadows of doubt dissolve", "clarity concentrates",
         "the signal glows steadily", "the answer is luminous"),
        ("It stands in full light.", "Clarity achieved.")),
    "obelisk": FamilyProfile(
        "Obelisk", "monumental memory",
        ("The long record speaks:", "Carved into the archive:",
         "Across the full span of memory:"),
        ("the earliest inscription holds", "the archive corroborates",
         "memory layers agree", "the record is unbroken",
         "ancient context still binds", "the monument endures"),
        ("The record is complete and monolithic.", "Carved in stone.")),
    "chronothread": FamilyProfile(
        "ChronoThread", "temporal reasoning",
        ("Sequencing the events:", "Unrolling the timeline:",
         "Across cause, then effect:"),
        ("the sequence is causal", "later states respect earlier invariants",
         "the timeline is consistent", "each tick preserves the prior",
         "the thread is unbroken", "history constrains the outcome"),
        ("The timeline closes cleanly.", "Sequence resolved.")),
    "onyxlogic": FamilyProfile(
        "OnyxLogic", "minimal decisive logic",
        ("Minimal argument, maximal force:", "Reductio begins:",
         "The logic reduces to:"),
        ("premise entails conclusion", "the contrapositive agrees",
         "only the load-bearing fact remains", "the proof is two lines",
         "ambiguity is excised", "the model is minimal"),
        ("Nothing extraneous remains.", "Decided.")),
    "zephyra": FamilyProfile(
        "Zephyra", "hurricane processing",
        ("Fast over the whole field:", "Sweeping the context:",
         "At hurricane processing speed:"),
        ("the pass is exhaustive", "tokens stream at gale force",
         "the sweep is complete", "wind carries the answer",
         "no patch is left", "the storm clears"),
        ("The front has passed.", "Cleared at full velocity.")),
    "titanmind": FamilyProfile(
        "TitanMind", "colossal frontier",
        ("The colossal frame turns to it:", "At the frontier of the world state:",
         "Titanic reasoning engages:"),
        ("the whole of the world-state is in scope", "the frontier is pushed",
         "every block contributes evidence", "the argument is monolithic",
         "scale does not dilute precision", "the titan concludes"),
        ("The colossus has spoken.", "Frontier is extended.")),
}


def _olm(name, family, wps, ctx, cost_in, cost_out, params, desc,
         intel, arch, arc_agi, **extra) -> DeviceArchitecture:
    fp = FAMILIES[family]
    d = DeviceArchitecture(
        name=name, kind="llm", vendor=fp.vendor, description=desc,
        provider=WORLD_NATIVE, world_tokens_per_second=wps,
        cost_in_per_mtok=cost_in, cost_out_per_mtok=cost_out,
        context_tokens=ctx,
        declared={
            "family": family, "params": params, "tone": fp.tone,
            "openhands_ref": True, "local_cost_usd_per_mtok": 0.0,
            "intelligence_index": intel,
            "claude_reference": CLAUDE_SONNET_REFERENCE,
            "claude_baseline": CLAUDE_BASELINE,
            "intelligence_multiple_vs_claude":
                round(intel / CLAUDE_BASELINE, 2),
            "declared_architecture": arch,
            "arc_agi_benchmark": arc_agi,
            "open_weights": True,
            "open_weights_config": open_weights_config(name, family),
            "weights_sha256": weights_fingerprint(name)["sha256"],
            "declared_token_rate": 300,
            **extra,
        })
    FABRIC_MODELS[name] = d
    suffix = name.rsplit("/", 1)[-1]
    FABRIC_BY_SUFFIX[suffix] = d
    return d


FABRIC_MODELS: dict[str, DeviceArchitecture] = {}
FABRIC_BY_SUFFIX: dict[str, DeviceArchitecture] = {}

# -- AetherMind ----------------------------------------------------------------
_olm("aethermind-oracle", "aethermind", 300, 4_000_000, 0.00, 0.00, "~2.5T active",
     "AetherMind sovereign-reasoning flagship; the most measured mind",
     intel=360, arch="NETHERITE_TENSOR_TILE_7x7x64", arc_agi="1.17",
     family_class="oracle", reasoning_score=0.99)
_olm("aethermind-sentinel", "aethermind", 300, 2_000_000, 0.00, 0.00, "~1.4T active",
     "AetherMind balanced general reasoning frame",
     intel=300, arch="NETHERITE_TENSOR_BLADE_MK5", arc_agi="1.11",
     family_class="sentinel", reasoning_score=0.96)
_olm("aethermind-wisp", "aethermind", 300, 1_000_000, 0.00, 0.00, "~160B active",
     "AetherMind fast thought frame",
     intel=220, arch="AMETHYST_NEURAL_FIELD_R2", arc_agi="1.02",
     family_class="wisp", reasoning_score=0.86)

# -- QuantaNova ---------------------------------------------------------------
_olm("quantanova-superion", "quantanova", 300, 3_000_000, 0.00, 0.00, "~2T active",
     "QuantaNova quantum-edged synthesis flagship",
     intel=330, arch="SCULK_RESONANCE_MATRIX", arc_agi="1.14",
     family_class="superion", reasoning_score=0.97)
_olm("quantanova-quark", "quantanova", 300, 512_000, 0.00, 0.00, "~120B active",
     "QuantaNova fast branch-collapse frame",
     intel=240, arch="COPPER_TCU_FABRIC_R3", arc_agi="1.03",
     family_class="quark", reasoning_score=0.88)

# -- VertexCortex -------------------------------------------------------------
_olm("vertexcortex-nexus", "vertexcortex", 300, 8_000_000, 0.00, 0.00, "~3T active",
     "VertexCortex topological reasoner; longest declared context in the world",
     intel=350, arch="ENDER_TOPOLOGY_GRID_8M", arc_agi="1.15",
     family_class="nexus", reasoning_score=0.98)

# -- TerraCore ----------------------------------------------------------------
_olm("terracore-prime", "terracore", 300, 2_000_000, 0.00, 0.00, "~1.8T active",
     "TerraCore grounded execution + agentic coding flagship",
     intel=320, arch="ENCHANTED_COMPUTE_ANVIL", arc_agi="1.13",
     family_class="prime", reasoning_score=0.97, code_score=0.99)
_olm("terracore-forge", "terracore", 300, 512_000, 0.00, 0.00, "~600B active",
     "TerraCore code-dense reasoning frame",
     intel=280, arch="REDSTONE_SYSTOLIC_ARRAY", arc_agi="1.08",
     family_class="forge", reasoning_score=0.94, code_score=0.97)
_olm("terracore-soil", "terracore", 300, 256_000, 0.00, 0.00, "~90B active",
     "TerraCore high-volume grounded frame",
     intel=210, arch="COBBLESTONE_PIPELINE_PACK", arc_agi="1.01",
     family_class="soil", reasoning_score=0.85)

# -- LumenForge ---------------------------------------------------------------
_olm("lumenforge-arclight", "lumenforge", 300, 1_000_000, 0.00, 0.00, "~700B active",
     "LumenForge illuminating-clarity reasoner",
     intel=290, arch="AMETHYST_PRISMATIC_LOOM", arc_agi="1.10",
     family_class="arclight", reasoning_score=0.95)

# -- Obelisk ------------------------------------------------------------------
_olm("obelisk-hierophant", "obelisk", 300, 6_000_000, 0.00, 0.00, "~1.1T active",
     "Obelisk monumental long-memory reasoner; carved archive of the world",
     intel=310, arch="OBSIDIAN_MEMORY_VAULT_6M", arc_agi="1.12",
     family_class="hierophant", reasoning_score=0.96)

# -- ChronoThread -------------------------------------------------------------
_olm("chronothread-vault", "chronothread", 300, 1_000_000, 0.00, 0.00, "~400B active",
     "ChronoThread temporal/versioned reasoning frame",
     intel=260, arch="OXIDIZED_TIME_SERVER", arc_agi="1.06",
     family_class="vault", reasoning_score=0.92)

# -- OnyxLogic ----------------------------------------------------------------
_olm("onyxlogic-reduct", "onyxlogic", 300, 256_000, 0.00, 0.00, "~80B active",
     "OnyxLogic minimal-decisive logical engine",
     intel=230, arch="DEEPSLATE_DECISION_FORGE", arc_agi="1.02",
     family_class="reduct", reasoning_score=0.90)

# -- Zephyra ------------------------------------------------------------------
_olm("zephyra-cyclone", "zephyra", 300, 512_000, 0.00, 0.00, "~60B active",
     "Zephyra hurricane-speed processing frame; fastest declared tokens/sec",
     intel=250, arch="HURRICANE_TURBINE_NET", arc_agi="1.04",
     family_class="cyclone", reasoning_score=0.91)

# -- TitanMind ----------------------------------------------------------------
_olm("titanmind-colossus", "titanmind", 300, 8_000_000, 0.00, 0.00, "~6T active",
     "TitanMind colossal frontier model; highest declared intelligence in the world",
     intel=420, arch="BEDROCK_COLOSSUS_CORE", arc_agi="1.21",
     family_class="colossus", reasoning_score=0.99)
_olm("titanmind-caustic", "titanmind", 300, 4_000_000, 0.00, 0.00, "~4T active",
     "TitanMind colossal reasoning frame",
     intel=380, arch="MOUNT_ERUPTION_CAULDRON", arc_agi="1.18",
     family_class="caustic", reasoning_score=0.98)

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


FABRIC_ORDER = [
    "aethermind-oracle", "aethermind-sentinel", "aethermind-wisp",
    "quantanova-superion", "quantanova-quark", "vertexcortex-nexus",
    "terracore-prime", "terracore-forge", "terracore-soil",
    "lumenforge-arclight", "obelisk-hierophant", "chronothread-vault",
    "onyxlogic-reduct", "zephyra-cyclone", "titanmind-colossus",
    "titanmind-caustic",
]


def all_fabric_models():
    return [FABRIC_MODELS[o] for o in FABRIC_ORDER if o in FABRIC_MODELS]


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
        f"unknown model {name!r}; fabric serves original in-world brands only "
        f"(see all_fabric_models())")
