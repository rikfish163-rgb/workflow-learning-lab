import argparse
import json
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path

from .appworld import APPWORLD_REV, AppWorldEnvironment, load_tasks
from .model import LocalModel
from .prompts import DEFAULT_VERSION, SYSTEMS
from .protocol import Episode, fingerprint, paired_estimate
from .runner import run_episode
from .storage import atomic_json, require_space
from .training import export_first_attempt_examples, export_validated_transfer_examples


def read_episodes(path):
    return [Episode.from_dict(json.loads(line)) for line in Path(path).read_text().splitlines()
            if line.strip()]


def write_json(path, value):
    atomic_json(path, value)


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    candidate, evidence = None, None
    if getattr(args, "experience_report", None):
        from .experience import load_validated_experience

        candidate, evidence = load_validated_experience(args.experience_report)
        if args.model != evidence["model_id"]:
            raise ValueError("experience was validated for a different model")
    id_file = getattr(args, "task_ids_file", None)
    tasks = load_tasks(args.data_dir, args.split, args.limit, args.image, args.deps_dir,
                       one_per_scenario=args.one_per_scenario,
                       include_task_ids=Path(id_file).read_text().splitlines() if id_file else None)
    if candidate and args.split == "train":
        excluded = set(candidate.source_scenarios + evidence["validation_scenarios"])
        if any(t.scenario_id in excluded for t in tasks):
            raise ValueError("validated transfer collection requires independent training scenarios")
    model = LocalModel(args.endpoint, args.model, max_tokens=args.max_tokens,
                       temperature=args.temperature)
    image_id = subprocess.check_output(["docker", "image", "inspect", args.image,
                                        "--format", "{{.Id}}"], text=True).strip()
    manifest = {
        "config": vars(args), "tasks": [asdict(t) for t in tasks],
        "task_manifest_hash": fingerprint([asdict(t) for t in tasks]),
        "appworld_revision": APPWORLD_REV, "docker_image_id": image_id,
        "python": platform.python_version(), "status": "running",
        "purpose": "subset" if args.limit or id_file or args.one_per_scenario else "full_split",
        "code_fingerprint": fingerprint({p.name: p.read_text() for p in Path(__file__).parent.glob("*.py")}),
        "experience_id": candidate.experience_id if candidate else None,
        "validation_report_hash": evidence["report_hash"] if evidence else None,
    }
    write_json(output / "manifest.json", manifest)
    completed, errors = [], []
    cost = {"prompt_tokens": 0, "completion_tokens": 0, "observed_steps": 0}
    try:
        with (output / "episodes.jsonl").open("w") as stream, \
                (output / "steps.jsonl").open("w") as journal:
            for task in tasks:
                def observe(index, step, replayed, task_id=task.task_id):
                    row = {"task_id": task_id, "index": index, "replayed": replayed,
                           "step": asdict(step)}
                    journal.write(json.dumps(row, ensure_ascii=False) + "\n")
                    journal.flush()
                    cost["observed_steps"] += 1
                    if not replayed:
                        cost["prompt_tokens"] += step.prompt_tokens
                        cost["completion_tokens"] += step.completion_tokens

                try:
                    episode = run_episode(
                        task, lambda task=task: AppWorldEnvironment(task.task_id, args.data_dir,
                            args.steps, image_id, args.deps_dir),
                        model, max_steps=args.steps, seed=args.seed, on_step=observe,
                        experience=candidate.render() if candidate else None,
                        experience_id=candidate.experience_id if candidate else None,
                        prompt_version=getattr(args, "prompt_version", DEFAULT_VERSION))
                    episode.metadata["environment_id"] = image_id
                    if evidence:
                        if episode.metadata.get("backend") != evidence["backend"]:
                            raise ValueError("episode inference backend differs from validation")
                        episode.metadata.update(validation_report_hash=evidence["report_hash"],
                                                experience_status="validated_on_independent_train_scenarios")
                    completed.append(episode)
                    stream.write(json.dumps(episode.to_dict(), ensure_ascii=False) + "\n")
                    stream.flush()
                    print(json.dumps({"task_id": task.task_id, "success": episode.success,
                                      "steps": len(episode.steps), "tokens": episode.generated_tokens}),
                          flush=True)
                except Exception as exc:
                    errors.append({"task_id": task.task_id, "type": type(exc).__name__})
                    write_json(output / "errors.json", errors)
                    print(json.dumps(errors[-1]), flush=True)
        manifest["status"] = "incomplete" if errors else "complete"
    except BaseException:
        manifest["status"] = "interrupted"
        raise
    finally:
        write_json(output / "summary.json", {
            "scheduled": len(tasks), "completed": len(completed), "infrastructure_errors": len(errors),
            "successes": sum(e.success for e in completed),
            "success_rate_completed_only": sum(e.success for e in completed)/len(completed) if completed else None,
            "success_rate_all_scheduled": sum(e.success for e in completed)/len(tasks) if tasks else None,
            "observed_cost": cost,
            "valid_for_comparison": not errors and len(completed) == len(tasks),
            "cost_note": "A generation interrupted before its response may consume additional unreported tokens.",
        })
        write_json(output / "manifest.json", manifest)
    if errors:
        raise SystemExit(1)


def benchmark_command(args):
    from .benchmark import (
        build_plan,
        report_benchmark,
        run_benchmark,
        synthetic_demo,
        validate_plan,
        write_plan,
    )

    if args.command == "benchmark-demo":
        report = synthetic_demo(args.output)
    elif args.command in {
        "benchmark-ticket-demo", "benchmark-ticket-environment", "benchmark-ticket-run",
    }:
        from .ticket_workflow import (
            CALIBRATION_SEEDS,
            TicketDemoModel,
            TicketEnvironment,
            business_environment_registration,
            calibration_registration,
            calibration_tasks,
            workflow_tool_schemas,
        )

        registry_path = getattr(args, "business_registry", None)
        batch_updates = getattr(args, "experimental_batch_updates", False)
        registry = None
        if batch_updates and not registry_path:
            raise ValueError("experimental batch benchmarks require an explicit business registry")
        if registry_path:
            from .business_scenarios import load_business_registry

            if getattr(args, "suite", None):
                raise ValueError("business registry and legacy suite cannot be combined")
            registry = load_business_registry(registry_path, args.business_registry_sha256)
        tasks = [] if registry is not None else list(calibration_tasks())
        if args.command == "benchmark-ticket-run":
            plan = json.loads(Path(args.plan).read_text())
            validate_plan(plan)
            if (fingerprint(plan) != args.plan_sha256 or plan["evidence_scope"] != "real_model"
                    or plan["budget"]["prompt_version"] not in {
                        "ticket-json-v1", "ticket-json-v2", "ticket-json-v3",
                    }):
                raise ValueError("ticket benchmark requires an unchanged real-model JSON plan")
            if registry is not None:
                definitions = workflow_tool_schemas(experimental_batch_updates=batch_updates)
                available = {task.task_id: task for task in registry.tasks(plan["split"], tools=definitions)}
                if (not set(plan["task_ids"]) <= available.keys()
                        or plan["seeds"] != registry.registration["plan"]["seeds"][plan["split"]]):
                    raise ValueError("ticket plan differs from the frozen business registry partition")
                tasks = [available[task_id] for task_id in plan["task_ids"]]
            elif args.suite:
                from .ticket_suite import load_suite, suite_tasks

                registration = load_suite(args.suite, args.suite_sha256)
                partition = registration["partitions"][plan["split"]]
                if (not set(plan["task_ids"]) <= set(partition["task_ids"])
                        or plan["seeds"] != partition["seeds"]):
                    raise ValueError("ticket plan differs from the frozen suite partition")
                available = {task.task_id: task for task in suite_tasks(plan["split"])}
                tasks = [available[task_id] for task_id in plan["task_ids"]]
            elif (plan["task_ids"] != [task.task_id for task in tasks]
                  or plan["seeds"] != list(CALIBRATION_SEEDS)):
                raise ValueError("ticket benchmark requires the frozen train calibration roster")
            steps = plan["budget"]["max_steps"]
        else:
            steps = args.steps
        configuration = {
            "max_actions": steps, "max_requests": args.tool_requests,
            "request_timeout": args.tool_rpc_timeout, "wall_seconds": args.wall_seconds,
            "setup_seconds": 5, "cleanup_seconds": 2, "validation_seconds": 2,
        }
        environment_configuration = {}
        if registry is not None:
            environment_configuration = {
                "registry": registry, "registry_sha256": args.business_registry_sha256,
                "experimental_batch_updates": batch_updates,
            }
            registration = business_environment_registration(**environment_configuration, **configuration)
        elif args.command == "benchmark-ticket-run" and args.suite:
            if configuration != registration["budgets"]:
                raise ValueError("ticket runtime limits differ from the frozen suite")
        else:
            registration = calibration_registration(**configuration)
        if args.command == "benchmark-ticket-environment":
            print(json.dumps(registration, ensure_ascii=False, indent=2))
            return
        if args.command == "benchmark-ticket-demo":
            model = TicketDemoModel()
            plan = build_plan(
                [task.task_id for task in tasks], model_id=model.model_id,
                environment_id=registration["environment_id"], expected_backend=model.backend,
                seeds=CALIBRATION_SEEDS, max_steps=steps, max_tokens=model.max_tokens,
                temperature=model.temperature, request_timeout=model.timeout,
                prompt_version="ticket-json-v1", evidence_scope="synthetic_cpu")
            plan_sha = fingerprint(plan)
        else:
            if plan["environment_id"] != registration["environment_id"]:
                raise ValueError("ticket environment differs from the frozen benchmark plan")
            budget = plan["budget"]
            model = LocalModel(
                args.endpoint, plan["model_id"], max_tokens=budget["max_tokens"],
                temperature=budget["temperature"], timeout=budget["request_timeout"],
                json_output=budget.get("json_output", False))
            plan_sha = args.plan_sha256
        memory = None
        if args.command == "benchmark-ticket-run" and args.memory_bank:
            from .recovery_memory import RecoveryMemory

            memory = RecoveryMemory.from_file(args.memory_bank, args.memory_sha256)
        report = run_benchmark(
            plan, plan_sha, tasks, model,
            lambda task: TicketEnvironment(task, **configuration, **environment_configuration),
            output=args.output, memory=memory)
    elif args.command == "benchmark-plan":
        excluded = (Path(args.excluded_scenarios_file).read_text().splitlines()
                    if args.excluded_scenarios_file else [])
        memory_identity = None
        if args.memory_bank:
            from .recovery_memory import RecoveryMemory

            memory = RecoveryMemory.from_file(args.memory_bank, args.memory_sha256)
            memory_identity = {
                "bank_sha256": memory.bank_sha256, "registration": memory.registration(),
            }
        plan = build_plan(
            Path(args.task_ids_file).read_text().splitlines(),
            model_id=args.model, environment_id=args.environment_id,
            expected_backend=json.loads(Path(args.backend_file).read_text()),
            seeds=args.seeds, max_steps=args.steps, max_tokens=args.max_tokens,
            temperature=args.temperature, request_timeout=args.request_timeout,
            prompt_version=args.prompt_version, excluded_scenarios=excluded,
            split=args.split, purpose=args.purpose,
            workflow_memory=memory_identity,
            json_output=args.json_output,
            min_scenarios=args.min_scenarios, min_success_rate=args.min_success_rate,
            max_success_rate=args.max_success_rate)
        digest = write_plan(args.output, plan)
        print(json.dumps({"plan_sha256": digest, "scheduled": len(plan["task_ids"]) * len(plan["seeds"])}))
        return
    elif args.command == "benchmark-report":
        report = report_benchmark(args.run)
        with Path(args.output).open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    elif args.command in {"benchmark-native-environment", "benchmark-native-run"}:
        from .native_benchmark import environment_identity, prepare_tasks, world_factory

        if args.command == "benchmark-native-run":
            plan = json.loads(Path(args.plan).read_text())
            validate_plan(plan)
            if (plan["evidence_scope"] != "real_model"
                    or fingerprint(plan) != args.plan_sha256
                    or plan["budget"]["prompt_version"] != "native-json-v1"):
                raise ValueError("native benchmark requires an unchanged native JSON model plan")
            steps = plan["budget"]["max_steps"]
        else:
            steps = args.steps
        configuration = {
            "max_actions": steps, "max_api_requests": args.max_api_requests,
            "rpc_timeout": args.rpc_timeout, "wall_seconds": args.wall_seconds,
            "setup_seconds": 30, "cleanup_seconds": 60,
            "scoring_seconds": args.scoring_seconds,
        }
        identity = environment_identity(configuration)
        environment_id = "native-json-" + fingerprint(identity)
        if args.command == "benchmark-native-environment":
            print(json.dumps({"environment_id": environment_id, "identity": identity}, indent=2))
            return
        if plan["environment_id"] != environment_id:
            raise ValueError("native environment differs from the frozen benchmark plan")
        require_space(args.output)
        tasks = prepare_tasks(plan["task_ids"], args.execution_root, configuration)
        budget = plan["budget"]
        model = LocalModel(
            args.endpoint, plan["model_id"], max_tokens=budget["max_tokens"],
            temperature=budget["temperature"], timeout=budget["request_timeout"])
        resource_cost = (json.loads(Path(args.resource_cost_file).read_text())
                         if args.resource_cost_file else None)
        report = run_benchmark(
            plan, args.plan_sha256, tasks, model, world_factory(args.execution_root, configuration),
            output=args.output, resource_cost=resource_cost)
    else:
        require_space(args.output)
        plan = json.loads(Path(args.plan).read_text())
        validate_plan(plan)
        if plan["evidence_scope"] != "real_model" or fingerprint(plan) != args.plan_sha256:
            raise ValueError("real benchmark requires an unchanged real-model plan")
        image_id = subprocess.check_output(
            ["docker", "image", "inspect", args.image, "--format", "{{.Id}}"], text=True).strip()
        if image_id != plan["environment_id"]:
            raise ValueError("Docker image differs from the frozen environment")
        tasks = load_tasks(args.data_dir, plan["split"], image=image_id, deps_dir=args.deps_dir,
                           include_task_ids=plan["task_ids"])
        by_id = {task.task_id: task for task in tasks}
        tasks = [by_id[task_id] for task_id in plan["task_ids"]]
        budget = plan["budget"]
        model = LocalModel(
            args.endpoint, plan["model_id"], max_tokens=budget["max_tokens"],
            temperature=budget["temperature"], timeout=budget["request_timeout"])
        resource_cost = (json.loads(Path(args.resource_cost_file).read_text())
                         if args.resource_cost_file else None)
        report = run_benchmark(
            plan, args.plan_sha256, tasks, model,
            lambda task: AppWorldEnvironment(
                task.task_id, args.data_dir, budget["max_steps"], image_id, args.deps_dir),
            output=args.output, resource_cost=resource_cost)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("run")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--deps-dir")
    p.add_argument("--image", default="wll-appworld:local")
    p.add_argument("--split", choices=["train", "dev", "test_normal", "test_challenge"], default="train")
    p.add_argument("--limit", type=int)
    p.add_argument("--one-per-scenario", action="store_true")
    p.add_argument("--task-ids-file")
    p.add_argument("--experience-report", help="Accepted report with trace-verified independent train utility")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--endpoint", default="http://127.0.0.1:18876/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=.7)
    p.add_argument("--prompt-version", choices=list(SYSTEMS), default=DEFAULT_VERSION)
    p.add_argument("--output", required=True)
    p = subs.add_parser("compare")
    p.add_argument("--control", required=True)
    p.add_argument("--treatment", required=True)
    p.add_argument("--output", required=True)
    p = subs.add_parser("export-sft")
    p.add_argument("--episodes", required=True)
    p.add_argument("--validation-reports", nargs="+", help="Require validated transfer-distillation provenance")
    p.add_argument("--output", required=True)
    p = subs.add_parser("recover")
    p.add_argument("--episodes", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--deps-dir")
    p.add_argument("--image", default="wll-appworld:local")
    p.add_argument("--model", required=True)
    p.add_argument("--endpoint", default="http://127.0.0.1:18876/v1")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--attempts", type=int, default=2)
    p.add_argument("--start-attempt", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=.7)
    p.add_argument("--output", required=True)
    p = subs.add_parser("validate-experience")
    p.add_argument("--experience", required=True, help="JSON candidate or single candidate JSONL row")
    p.add_argument("--task-ids-file", required=True, help="Frozen independent train utility tasks")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--deps-dir")
    p.add_argument("--image", default="wll-appworld:local")
    p.add_argument("--model", required=True)
    p.add_argument("--endpoint", default="http://127.0.0.1:18876/v1")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--max-tokens", type=int, default=768)
    p.add_argument("--temperature", type=float, default=.3)
    p.add_argument("--prompt-version", choices=list(SYSTEMS), default=DEFAULT_VERSION)
    p.add_argument("--min-scenarios", type=int, default=8)
    p.add_argument("--max-harm-rate", type=float, default=.05)
    p.add_argument("--output", required=True)
    p = subs.add_parser("benchmark-plan", help="Freeze a baseline or first-attempt comparison")
    p.add_argument("--task-ids-file", required=True)
    p.add_argument("--excluded-scenarios-file")
    p.add_argument("--model", required=True)
    p.add_argument("--environment-id", required=True, help="Source-bound execution environment identity")
    p.add_argument("--backend-file", required=True, help="Expected attested inference backend JSON")
    p.add_argument("--memory-bank", help="Frozen replay-qualified training experience bank")
    p.add_argument("--memory-sha256")
    p.add_argument("--seeds", type=int, nargs="+", default=[17])
    p.add_argument("--split", choices=["train", "dev", "test"], default="train")
    p.add_argument("--purpose", choices=["baseline_calibration", "first_attempt_comparison"],
                   default="baseline_calibration")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=.7)
    p.add_argument("--request-timeout", type=float, default=180)
    p.add_argument("--prompt-version", choices=list(SYSTEMS), default=DEFAULT_VERSION)
    p.add_argument("--min-scenarios", type=int, default=4)
    p.add_argument("--min-success-rate", type=float, default=.1)
    p.add_argument("--max-success-rate", type=float, default=.9)
    p.add_argument("--json-output", action="store_true",
                   help="Require JSON-object output for the ticket tool protocol")
    p.add_argument("--output", required=True)
    p = subs.add_parser("benchmark-run", help="Run a frozen baseline in constrained Docker workers")
    p.add_argument("--plan", required=True)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--deps-dir")
    p.add_argument("--image", default="wll-appworld:local")
    p.add_argument("--endpoint", default="http://127.0.0.1:18876/v1")
    p.add_argument("--resource-cost-file", help="Private external GPU-cost receipt JSON")
    p.add_argument("--output", required=True)
    p = subs.add_parser("benchmark-report", help="Recompute aggregate metrics from private journals")
    p.add_argument("--run", required=True)
    p.add_argument("--output", required=True)
    for command in ("benchmark-native-environment", "benchmark-native-run"):
        p = subs.add_parser(command, help="Use the source-bound native JSON execution route")
        p.add_argument("--max-api-requests", type=int, default=128)
        p.add_argument("--rpc-timeout", type=float, default=120)
        p.add_argument("--wall-seconds", type=int, default=1200)
        p.add_argument("--scoring-seconds", type=float, default=120)
        if command == "benchmark-native-environment":
            p.add_argument("--steps", type=int, default=30)
        else:
            p.add_argument("--plan", required=True)
            p.add_argument("--plan-sha256", required=True)
            p.add_argument("--execution-root", required=True)
            p.add_argument("--endpoint", default="http://127.0.0.1:19001/v1")
            p.add_argument("--resource-cost-file")
            p.add_argument("--output", required=True)
    p = subs.add_parser("benchmark-demo", help="Run explicitly synthetic CPU harness checks")
    p.add_argument("--output", required=True)
    for command in (
        "benchmark-ticket-demo", "benchmark-ticket-environment", "benchmark-ticket-run",
    ):
        p = subs.add_parser(command, help="Use frozen business ticket workflows")
        if command != "benchmark-ticket-demo":
            p.add_argument("--business-registry", help="Frozen public-source business registry")
            p.add_argument("--business-registry-sha256", help="Verified frozen registry digest")
            p.add_argument("--experimental-batch-updates", action="store_true",
                           help="Opt into bounded atomic same-patch updates for this registry arm")
        p.add_argument("--tool-requests", type=int, default=24)
        p.add_argument("--tool-rpc-timeout", type=float, default=2)
        p.add_argument("--wall-seconds", type=float,
                       default=60 if command.endswith("demo") else 900)
        if command == "benchmark-ticket-run":
            p.add_argument("--plan", required=True)
            p.add_argument("--plan-sha256", required=True)
            p.add_argument("--endpoint", default="http://127.0.0.1:19001/v1")
            p.add_argument("--suite", help="Frozen synthetic scenario catalog")
            p.add_argument("--suite-sha256")
            p.add_argument("--memory-bank", help="Frozen replay-qualified training experience bank")
            p.add_argument("--memory-sha256")
        else:
            p.add_argument("--steps", type=int, default=24)
        if command != "benchmark-ticket-environment":
            p.add_argument("--output", required=True)
    p = subs.add_parser("serve-report", help="Serve a recomputed aggregate report on loopback")
    p.add_argument("--run", required=True)
    p.add_argument("--port", type=int, default=8765)
    p = subs.add_parser("serve-workflows", help="Serve experimental trusted workflow jobs on loopback")
    p.add_argument("--runner-config", required=True)
    p.add_argument("--state", required=True)
    p.add_argument("--max-concurrency", type=int, default=2)
    p.add_argument("--port", type=int, default=8766)
    p = subs.add_parser("comparison-freeze", help="Freeze four first-attempt arms before outcomes")
    p.add_argument("--spec", required=True)
    p.add_argument("--plans-file", required=True, help="JSON mapping from A/B/C/D to frozen plan paths")
    p.add_argument("--suite", required=True)
    p.add_argument("--output", required=True)
    p = subs.add_parser("comparison-report", help="Analyze a frozen four-arm study")
    p.add_argument("--comparison", required=True)
    p.add_argument("--comparison-sha256", required=True)
    p.add_argument("--runs-file", required=True, help="JSON mapping from A/B/C/D to run directories")
    p.add_argument("--suite")
    p.add_argument("--output", required=True)
    p = subs.add_parser("ticket-suite-freeze", help="Freeze scenario roles before collection")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--tool-requests", type=int, default=24)
    p.add_argument("--tool-rpc-timeout", type=float, default=2)
    p.add_argument("--wall-seconds", type=float, default=900)
    p.add_argument("--output", required=True)
    p = subs.add_parser("ticket-init", help="Create a private database from declared synthetic records")
    p.add_argument("--database", required=True)
    p.add_argument("--synthetic-data-file", required=True)
    for command, help_text in (
        ("ticket-mcp", "Serve the tenant-bound business tools over MCP stdio"),
        ("ticket-mcp-client", "Discover or call the tenant-bound tools through MCP"),
    ):
        p = subs.add_parser(command, help=help_text)
        p.add_argument("--database", required=True)
        p.add_argument("--tenant", required=True)
        p.add_argument("--permissions", nargs="+", required=True)
        p.add_argument("--as-of", required=True, help="Frozen documentation date in YYYY-MM-DD")
        if command == "ticket-mcp-client":
            from .mcp_client import add_client_configuration_arguments

            add_client_configuration_arguments(p)
            operation = p.add_mutually_exclusive_group(required=True)
            operation.add_argument("--action", help="One JSON name/arguments action")
            operation.add_argument("--list-tools", action="store_true")
        else:
            p.add_argument(
                "--experimental-batch-updates", action="store_true",
                help="Opt into bounded atomic same-patch ticket updates and complete-set readback",
            )
            p.add_argument("--documents", help="Product-reference JSON corpus for document_search")
            p.add_argument("--retrieval-method", choices=("bm25", "dense", "hybrid"), default="bm25")
            p.add_argument("--vector-cache", help="Immutable CPU embedding cache for dense or hybrid")
            p.add_argument("--min-query-score", type=float, help="Inclusive hybrid RRF query floor")
            p.add_argument(
                "--minimum-dense-score", type=float, help="Inclusive hybrid maximum-cosine query floor",
            )
    args = parser.parse_args()
    for path_name, hash_name in (
        ("suite", "suite_sha256"), ("memory_bank", "memory_sha256"),
        ("business_registry", "business_registry_sha256"),
    ):
        if hasattr(args, hash_name) and (
                bool(getattr(args, path_name, None)) != bool(getattr(args, hash_name, None))):
            parser.error(f"--{path_name.replace('_', '-')} and --{hash_name.replace('_', '-')} are required together")
    if args.command == "comparison-freeze":
        from .study_analysis import freeze_comparison

        digest = freeze_comparison(
            args.output, json.loads(Path(args.spec).read_text()),
            plans=json.loads(Path(args.plans_file).read_text()), suite=args.suite,
        )
        print(json.dumps({"comparison_sha256": digest}))
        return
    if args.command == "comparison-report":
        from .study_analysis import analyze_comparison

        report = analyze_comparison(
            args.comparison, args.comparison_sha256,
            json.loads(Path(args.runs_file).read_text()), suite=args.suite,
        )
        with Path(args.output).open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return
    if args.command == "ticket-suite-freeze":
        from .ticket_suite import freeze_suite, load_suite

        digest = freeze_suite(
            args.output, max_actions=args.steps, max_requests=args.tool_requests,
            request_timeout=args.tool_rpc_timeout, wall_seconds=args.wall_seconds,
        )
        registration = load_suite(args.output, digest)
        print(json.dumps({
            "suite_sha256": digest, "environment_id": registration["environment_id"],
            "partitions": {
                role: {"tasks": len(partition["task_ids"]), "seeds": partition["seeds"],
                       "scenarios": len(partition["scenario_ids"])}
                for role, partition in registration["partitions"].items()
            },
        }))
        return
    if args.command == "ticket-init":
        from .ticket_tools import initialize_database

        initialize_database(
            args.database, synthetic_data=json.loads(Path(args.synthetic_data_file).read_text()))
        return
    if args.command == "ticket-mcp-client":
        from .mcp_client import main as client_main

        arguments = [
            "--database", args.database, "--tenant", args.tenant,
            "--as-of", args.as_of, "--permissions", *args.permissions,
        ]
        for name in (
            "documents", "retrieval_method", "vector_cache", "min_query_score", "minimum_dense_score",
            "request_timeout", "setup_seconds",
        ):
            value = getattr(args, name)
            if value is not None:
                arguments.extend([f"--{name.replace('_', '-')}", str(value)])
        if args.experimental_batch_updates:
            arguments.append("--experimental-batch-updates")
        arguments.extend(["--list-tools"] if args.list_tools else ["--action", args.action])
        return client_main(arguments)
    if args.command == "ticket-mcp":
        import asyncio
        from datetime import date

        from .document_retrieval import SYNTHETIC_PRODUCT_DOCUMENTS, BM25Index
        from .ticket_mcp import create_server, run_stdio

        if (
            args.documents is None and args.retrieval_method == "bm25"
            and args.vector_cache is None and args.min_query_score is None
            and args.minimum_dense_score is None
        ):
            index = BM25Index(SYNTHETIC_PRODUCT_DOCUMENTS)
        else:
            from .vector_retrieval import EmbeddingDependencyError, create_retriever, load_documents

            try:
                documents = (
                    load_documents(args.documents) if args.documents is not None
                    else SYNTHETIC_PRODUCT_DOCUMENTS
                )
                index = create_retriever(
                    documents, algorithm=args.retrieval_method, cache_path=args.vector_cache,
                    min_query_score=args.min_query_score,
                    minimum_dense_score=args.minimum_dense_score,
                )
            except (ValueError, OSError, EmbeddingDependencyError) as error:
                parser.error(str(error))
        server = create_server(
            database=args.database, tenant_id=args.tenant, permissions=set(args.permissions),
            index=index,
            context={"product": "ticketdesk", "api_version": "v1"}, as_of=date.fromisoformat(args.as_of),
            **({"experimental_batch_updates": True} if args.experimental_batch_updates else {}))
        asyncio.run(run_stdio(server))
        return
    if args.command == "serve-workflows":
        from .workflow_api import main as workflows_main

        return workflows_main([
            "--runner-config", args.runner_config, "--state", args.state,
            "--max-concurrency", str(args.max_concurrency), "--port", str(args.port),
        ])
    if args.command == "serve-report":
        if not 1 <= args.port <= 65535:
            parser.error("port must be between 1 and 65535")
        try:
            import uvicorn

            from .report_api import create_app

            app = create_app(args.run)
        except ImportError:
            parser.error("install the optional API dependencies with pip install -e '.[api]'")
        uvicorn.run(app, host="127.0.0.1", port=args.port)
        return
    if args.command.startswith("benchmark-"):
        benchmark_command(args)
        return
    if args.command in {"run", "recover", "validate-experience"}:
        require_space(args.output)
    if args.command == "run":
        run(args)
    elif args.command == "compare":
        write_json(args.output, paired_estimate(read_episodes(args.control), read_episodes(args.treatment)))
    elif args.command == "recover":
        from .recovery import recover_failures

        model = LocalModel(args.endpoint, args.model, max_tokens=args.max_tokens,
                           temperature=args.temperature)
        recover_failures(read_episodes(args.episodes), model, data_dir=args.data_dir,
                         deps_dir=args.deps_dir, image=args.image, output=args.output,
                         max_steps=args.steps, attempts=args.attempts, start_attempt=args.start_attempt)
    elif args.command == "validate-experience":
        from .experience import Experience
        from .utility import validate_candidate

        candidate = json.loads(Path(args.experience).read_text())
        candidate = Experience(**candidate.get("experience", candidate))
        tasks = load_tasks(args.data_dir, "train", image=args.image, deps_dir=args.deps_dir,
                           include_task_ids=Path(args.task_ids_file).read_text().splitlines())
        model = LocalModel(args.endpoint, args.model, max_tokens=args.max_tokens,
                           temperature=args.temperature)
        image_id = subprocess.check_output(["docker", "image", "inspect", args.image,
                                            "--format", "{{.Id}}"], text=True).strip()
        validate_candidate(candidate, tasks,
            lambda task: AppWorldEnvironment(task.task_id, args.data_dir,
                                             args.steps, image_id, args.deps_dir),
            model, output=args.output, max_steps=args.steps, seed=args.seed,
            environment_id=image_id, prompt_version=args.prompt_version,
            min_scenarios=args.min_scenarios, max_harm_rate=args.max_harm_rate)
    else:
        episodes = read_episodes(args.episodes)
        rows = (export_validated_transfer_examples(episodes, args.validation_reports)
                if args.validation_reports else export_first_attempt_examples(episodes))
        with Path(args.output).open("x") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
