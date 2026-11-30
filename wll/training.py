"""Distillation examples omit the lesson from the student's input."""
import json

from .diagnostics import error_kind
from .prompts import initial_messages
from .protocol import fingerprint


def export_validated_transfer_examples(episodes, report_paths):
    from .experience import load_validated_experience

    reports = {}
    for path in report_paths:
        candidate, evidence = load_validated_experience(path)
        if candidate.experience_id in reports:
            raise ValueError("duplicate experience validation")
        reports[candidate.experience_id] = candidate, evidence
    for episode in episodes:
        if episode.experience_id not in reports:
            raise ValueError("missing experience validation")
        candidate, evidence = reports[episode.experience_id]
        if episode.metadata.get("validation_report_hash") != evidence["report_hash"] or (
                episode.model_id != evidence["model_id"]):
            raise ValueError("episode validation provenance or model differs")
        if episode.metadata.get("backend") != evidence["backend"]:
            raise ValueError("episode inference backend differs from validation")
        if episode.task.scenario_id in set(candidate.source_scenarios + evidence["validation_scenarios"]):
            raise ValueError("distillation must use independent training scenarios")
    return export_first_attempt_examples(episodes)


def encode_target(tokenizer, messages, max_length, *, enable_thinking=None):
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("last message must be assistant target")
    if enable_thinking is not None and type(enable_thinking) is not bool:
        raise ValueError("enable_thinking must be an explicit boolean")
    template_options = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
    prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=True,
                                           add_generation_prompt=True, return_dict=False,
                                           **template_options)
    tokens = tokenizer.apply_chat_template(messages, tokenize=True,
                                           add_generation_prompt=False, return_dict=False,
                                           **template_options)
    if tokens[:len(prefix)] != prefix:
        raise ValueError("chat template prefix mismatch; cannot safely infer label boundary")
    if len(tokens) > max_length or len(tokens) <= len(prefix):
        raise ValueError("invalid sample length; do not silently truncate")
    return {"input_ids": tokens, "attention_mask": [1] * len(tokens),
            "labels": [-100] * len(prefix) + tokens[len(prefix):]}


def _actor_history(episode):
    """Yield ``(index, step, raw history, recorded omissions)`` before each step.

    A context-aware actor saw its unedited responses and request-local
    omissions, so both stay exactly as the rollout recorded them.
    """
    context_policy = episode.metadata.get("context_policy")
    omitted_reads = {}
    if context_policy is not None:
        from .prompt_context import CONTEXT_POLICY

        if context_policy != CONTEXT_POLICY:
            raise ValueError("unknown actor context policy")
        omitted_reads = episode.metadata.get("omitted_read_observations", {})
    history = initial_messages(episode.task, episode.metadata.get("prompt_version", "appworld-v1"))
    for index, step in enumerate(episode.steps):
        yield index, step, history, tuple(omitted_reads.get(str(index), ()))
        response = step.action
        if context_policy is not None:
            response = step.raw_response or step.action
        history = history + [{"role": "assistant", "content": response},
                             {"role": "user", "content": step.observation}]


def verify_captured_requests(episode, receipts, *, context_tokens, max_tokens):
    """Require each rebuilt request of a context-aware episode to equal its receipt.

    ``receipts`` maps a step index to the journal's returned generation for that
    step. Passing this check is what lets an exported row be trusted to carry
    the request the actor actually answered.
    """
    from .prompt_context import CONTEXT_POLICY, compact_observations

    if episode.metadata.get("context_policy") != CONTEXT_POLICY:
        raise ValueError("exact request admission requires the actor context policy")
    recorded = episode.metadata.get("omitted_read_observations", {})
    if type(recorded) is not dict or set(recorded) - {str(index) for index in range(len(episode.steps))}:
        raise ValueError("recorded omissions name steps outside the episode")
    for index, _step, history, omissions in _actor_history(episode):
        event = receipts.get(index)
        context = event.get("context_preparation") if type(event) is dict else None
        prepared, _ = compact_observations(history, omitted_reads=omissions)
        if (type(event) is not dict or event.get("generation_index") != index
                or event.get("event") != "generation_returned"
                or event.get("usage_valid") is not True
                or event.get("backend_matches") is not True
                or type(context) is not dict or context.get("policy") != CONTEXT_POLICY
                or context.get("context_tokens") != context_tokens
                or context.get("reserved_generation_tokens") != max_tokens
                or any(type(context.get(name)) is not int or context[name] < 1
                       for name in ("raw_prompt_tokens", "prepared_prompt_tokens"))
                or context["prepared_prompt_tokens"] != event.get("prompt_tokens")
                or context["prepared_prompt_tokens"] + max_tokens > context_tokens
                or context.get("omitted_read_observations", []) != list(omissions)
                or fingerprint(prepared) != context.get("messages_sha256")):
            raise ValueError(f"captured request evidence differs at step {index}")


def export_first_attempt_examples(episodes):
    rows = []
    for e in episodes:
        if e.task.split != "train":
            raise ValueError("only train split may enter SFT")
        if e.branch != "first" or e.replayed_steps:
            raise ValueError("recovery suffix is not first-attempt supervision; re-solve from reset")
        if not e.success:
            continue
        context_policy = e.metadata.get("context_policy")
        for i, step, history, omissions in _actor_history(e):
            target = {"role": "assistant", "content": step.action}
            # A successful final state does not make an earlier rejected action
            # a positive imitation target. Keep the error in the next history,
            # so the corrected action is still learned in its recovery context.
            observed_error = step.observation.startswith(("Execution failed", "Generation failed:")) or (
                error_kind(step.action, step.observation) is not None)
            if e.metadata.get("prompt_version") in {
                "native-json-v1", "ticket-json-v1", "ticket-json-v2",
            }:
                try:
                    reply = json.loads(step.observation)
                except (ValueError, TypeError):
                    reply = None
                observed_error = observed_error or (
                    type(reply) is dict and reply.get("ok") is False)
            if step.action.strip() and not observed_error:
                actor_history = history
                if context_policy is not None:
                    from .prompt_context import compact_observations

                    actor_history, _ = compact_observations(history, omitted_reads=omissions)
                rows.append({
                    "messages": actor_history + [target], "target_role": "assistant",
                    "task_id": e.task.task_id, "scenario_id": e.task.scenario_id,
                    "split": "train", "source_model": e.model_id,
                    "source_experience_id": e.experience_id,
                    "source_episode_hash": fingerprint(e.to_dict()), "step_index": i,
                    "target_selection": "exclude_observed_errors_v2",
                })
    return rows
