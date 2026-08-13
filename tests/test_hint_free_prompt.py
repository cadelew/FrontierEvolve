from bench.tasks.circle_packing.task import SPEC
from frontier.approach import ideation_prompt
from frontier.llm.prompt import BLIND_SEARCH_POLICY, DIFF_FORMAT_SPEC, WORKED_CYCLE, WORKING_METHOD, PromptBuilder
from frontier.run import seed_program

_FORBIDDEN = (
    "numpy",
    "scipy",
    "slsqp",
    "hexagonal",
    "random restart",
    "perturb",
    "corner-first",
    "anneal",
    "mixed radii",
    "optimizer",
    "optimization",
    "2.63",
    "2.635",
)


def test_circle_packing_provenance_is_blind_before_search():
    contract = (SPEC.evaluator_path.parent / "contract.md").read_text()
    stable = "\n".join(PromptBuilder(task_name=SPEC.name, contract=contract).stable_prefix())
    ideation = "\n".join(ideation_prompt(contract=contract))
    sources = {
        "contract": contract,
        "static prefix": stable,
        "seed": seed_program(SPEC),
        "initial ideation": ideation,
    }
    for label, text in sources.items():
        lowered = text.lower()
        for forbidden in _FORBIDDEN:
            assert forbidden not in lowered, f"{label} leaked {forbidden!r}"


def test_static_prompt_does_not_enumerate_third_party_packages():
    contract = (SPEC.evaluator_path.parent / "contract.md").read_text()
    stable = "\n".join(PromptBuilder(task_name=SPEC.name, contract=contract).stable_prefix())
    assert "Third-party modules may be present" in stable
    assert "Available to import" not in stable


def test_global_patch_examples_are_domain_neutral():
    examples = f"{DIFF_FORMAT_SPEC}\n{WORKED_CYCLE}\n{WORKING_METHOD}\n{BLIND_SEARCH_POLICY}".lower()
    for target_word in (
        "circle",
        "radius",
        "def pack",
        "hexagonal",
        "grid",
        "scipy",
        "numpy",
        "restart",
        "perturb",
    ):
        assert target_word not in examples
