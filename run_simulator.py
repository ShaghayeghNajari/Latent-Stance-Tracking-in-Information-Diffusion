"""Run the LSD simulator with explicit, auditable runtime configuration.

B0 validation example (from project root):
  python run_simulator.py --scenario-type Generic --agents 50 --periods 1 --seed 2026 --particles 100
"""
import argparse
import os
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the information diffusion simulator.")
    parser.add_argument("--data_title", type=str, default="LocalElections", help="Dataset/scenario data title")
    parser.add_argument("--scenario_type", "--scenario-type", type=str.capitalize,
                        choices=("Generic", "Selective", "Generative"), default="Generic")
    parser.add_argument("--dissent", type=int, choices=(0, 1), default=0,
                        help="Enable (1) or disable (0) rejection expression")
    parser.add_argument("--agents", type=int, default=50)
    parser.add_argument("--periods", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--particles", type=int, default=100)
    parser.add_argument("--seed-agents", type=int, default=5)
    parser.add_argument("--mechanism", choices=("B0","C0","C1"), default="B0")
    parser.add_argument("--action-visibility", choices=("all","none"), default="all")
    parser.add_argument("--output-root", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.agents < 2 or args.periods < 1 or args.particles < 10:
        raise SystemExit("agents must be >=2, periods >=1, particles >=10")
    if args.seed_agents < 1 or args.seed_agents > args.agents:
        raise SystemExit("seed-agents must be >=1 and <= agents")

    if args.mechanism == "B0" and args.action_visibility != "all":
        raise SystemExit("B0 reference requires all actions visible; use C0/C1 for missingness.")
    if args.output_root is None:
        args.output_root = f"data/evaluation_{args.mechanism.lower()}_pilot" if args.mechanism != 'B0' else "data/evaluation_b0_validation"
    # Set these before importing Melodie: Scenario.setup() reads them at construction.
    os.environ["LSD_AGENT_NUM"] = str(args.agents)
    os.environ["LSD_PERIOD_NUM"] = str(args.periods)
    os.environ["LSD_RANDOM_SEED"] = str(args.seed)
    os.environ["LSD_NUM_PARTICLES"] = str(args.particles)
    os.environ["LSD_BEHAVIOR_MECHANISM"] = args.mechanism
    os.environ["LSD_ACTION_VISIBILITY"] = args.action_visibility
    os.environ.setdefault("LSD_OBSERVER", "semantic")
    os.environ["LSD_DATA_TITLE"] = args.data_title
    os.environ["LSD_OUTPUT_ROOT"] = str(Path(args.output_root).resolve())
    os.environ["LSD_CANONICAL_LOGS"] = "1"
    os.environ["LSD_MESSAGE_MODE"] = args.scenario_type
    os.environ["LSD_DISSENT"] = str(args.dissent)
    os.environ["LSD_SEED_SIZE"] = str(args.seed_agents)

    project_root = Path(__file__).resolve().parent
    input_dir = project_root / "data" / "input"
    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Required input directory is missing: {input_dir}. "
            "Restore the original data/input files before running the simulator."
        )
    required_inputs = ("SimulatorScenarios.xlsx", "ID_PreferenceState.xlsx",
                      "user_profile.txt", "user_embedding.pickle")
    missing_inputs = [name for name in required_inputs if not (input_dir / name).is_file()]
    if missing_inputs:
        raise FileNotFoundError(
            "Simulator preflight is blocked because these original input files are missing "
            f"from {input_dir}: {', '.join(missing_inputs)}"
        )
    from Melodie import Simulator
    from source.config import create_config
    from source.data_loader import LLMDataLoader
    from source.model import LLMModel
    from source.scenario import LLMScenario
    config = create_config(project_root=str(project_root), input_folder="data/input",
                           output_folder="data/output")

    class CommandLineSimulator(Simulator):
        def generate_scenarios(self):
            scenarios = super().generate_scenarios()
            if len(scenarios) != 1:
                raise RuntimeError(
                    f"Pilot expects exactly one Scenario row; got {len(scenarios)}. "
                    "Prepare a single-row SimulatorScenarios.xlsx for this validation run."
                )
            for scenario in scenarios:
                scenario.scenario_type = args.scenario_type
                scenario.reject_expression_probability = float(args.dissent)
                # Override spreadsheet/default values at the last point before model creation.
                scenario.agent_num = args.agents
                scenario.period_num = args.periods
                scenario.random_seed = args.seed
                scenario.num_particles = args.particles
                scenario.seed_size = args.seed_agents
                scenario.run_num = 1
                scenario.data_title = args.data_title
                from source.scenario import load_topic, DATA_FILE

                selected = load_topic(DATA_FILE, args.data_title)
                scenario.data_title = args.data_title
                scenario.topic = selected["title"]
                scenario.stance_topic = selected["stance_topic"]
                scenario.general_influence_msg = selected["general_influence_msg"]
                scenario.sub_influence_msgs = list(selected["sub_influence_msgs"])
                scenario.scenario_name = f"{scenario.topic}_{scenario.scenario_type}"

                scenario.behavior_mechanism = args.mechanism
                scenario.recurring_exposure = args.mechanism != "B0"
                scenario.action_visibility = args.action_visibility
                scenario.stance_aware_accept = args.mechanism == "B0"
                scenario.accept_beta = 3.0
                scenario.observation_beta = 3.0
                scenario.text_stance_observer = True
                scenario.use_text_likelihood = True
                scenario.use_behavior_likelihood = args.mechanism == "B0"
                observer_mode = os.environ.get("LSD_OBSERVER", "semantic").strip().lower()

                observer_configs = {
                    "semantic": ["semantic"],
                    "llm": ["llm"],
                    "both": ["llm", "semantic"],
                }

                if observer_mode not in observer_configs:
                    raise ValueError(f"Invalid LSD_OBSERVER value: {observer_mode}")

                scenario.observer_types = observer_configs[observer_mode]
                scenario.observer_type = scenario.observer_types[0]

                expected_observer_config = (
                    True,
                    True,
                    args.mechanism == "B0",
                    scenario.observer_types,
                    scenario.observer_type,
                )
                actual_observer_config = (
                    bool(scenario.text_stance_observer),
                    bool(scenario.use_text_likelihood),
                    bool(scenario.use_behavior_likelihood),
                    list(scenario.observer_types),
                    str(scenario.observer_type),
                )
                if actual_observer_config != expected_observer_config:
                    raise RuntimeError(
                        f"Observer/PF configuration mismatch: expected "
                        f"{expected_observer_config}, got {actual_observer_config}"
                    )
                name = scenario.scenario_name
                prefix, separator, suffix = name.rpartition("_")
                if separator and suffix.lower() in {"generic", "selective", "generative"}:
                    scenario.scenario_name = f"{prefix}_{args.scenario_type}"
                else:
                    scenario.scenario_name = f"{name}_{args.scenario_type}"
                # Fail closed if the framework or spreadsheet overwrote the requested values.
                expected = (args.agents, args.periods, args.seed, args.particles, 1, str(scenario.data_title))
                actual = (int(scenario.agent_num), int(scenario.period_num),
                          int(scenario.random_seed), int(scenario.num_particles),
                          int(scenario.run_num), str(scenario.data_title))
                if actual != expected:
                    raise RuntimeError(f"Scenario configuration mismatch: expected {expected}, got {actual}")
                if (scenario.scenario_type != args.scenario_type or
                        float(scenario.reject_expression_probability) != float(args.dissent)):
                    raise RuntimeError("Factorial configuration mismatch")
                if int(scenario.seed_size) != args.seed_agents:
                    raise RuntimeError(
                        f"Seed count mismatch: expected {args.seed_agents}, got {scenario.seed_size}"
                    )
            return scenarios

    simulator = CommandLineSimulator(config=config, scenario_cls=LLMScenario,
                                     model_cls=LLMModel, data_loader_cls=LLMDataLoader)
    simulator.run()


if __name__ == "__main__":
    main()
