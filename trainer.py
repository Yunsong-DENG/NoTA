import sys
import logging
import copy
import json
import random
import torch
from utils import factory
from utils.data_manager import DataManager
from utils.toolkit import count_parameters
from utils.experiment_utils import (
    accuracy_matrix_to_square,
    atomic_write_json,
    compute_metrics,
    count_parameters_safely,
    normalize_accuracy_matrix,
    validate_output_schema,
    write_accuracy_matrix_csv,
    write_magnitude_csv,
    write_summary_csv,
)
from torch.utils.data import DataLoader
import os
import shutil
import numpy as np


def train(args):
    seed_list = copy.deepcopy(args["seed"])
    if isinstance(seed_list, int):
        seed_list = [seed_list]
    device = copy.deepcopy(args["device"])

    for seed in seed_list:
        run_args = copy.deepcopy(args)
        run_args["seed"] = int(seed)
        run_args["device"] = copy.deepcopy(device)
        _prepare_run_paths(run_args, multiple_seeds=len(seed_list) > 1)
        _train(run_args)


def _prepare_run_paths(args, multiple_seeds=False):
    """Give every method/seed an isolated, resumable artifact directory."""
    method = str(args.get("method", args.get("prefix", args.get("model_name", "run"))))
    safe_method = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in method)
    seed = int(args["seed"])
    if args.get("output_dir"):
        template = str(args["output_dir"])
        run_dir = template.format(seed=seed, method=safe_method)
        if multiple_seeds and "{seed}" not in template:
            run_dir = os.path.join(run_dir, f"seed_{seed}")
    elif args.get("output_root"):
        run_dir = os.path.join(str(args["output_root"]), safe_method, f"seed_{seed}")
    else:
        run_dir = os.path.join("outputs", safe_method, f"seed_{seed}")

    args["managed_run"] = True
    args["run_dir"] = os.path.abspath(run_dir)
    checkpoint_dir = os.path.join(args["run_dir"], "checkpoints")
    args["checkpoint_dir"] = checkpoint_dir
    # Both learners receive the exact same trailing-separator path. H-NoTA
    # recognizes managed_run and must not append prefix again.
    args["filepath"] = checkpoint_dir + os.sep
    args["log_root"] = os.path.join(args["run_dir"], "logs")


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return None


def _safe_torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _save_rng_state(checkpoint_dir, task_id):
    """Atomically save task-boundary RNG state for trajectory-faithful resume."""
    payload = {
        "version": 1,
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    path = os.path.join(checkpoint_dir, f"rng_state_task_{task_id}.pt")
    temporary = path + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)
    return path


def _restore_rng_state(checkpoint_dir, completed_task):
    path = os.path.join(checkpoint_dir, f"rng_state_task_{completed_task}.pt")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Cannot resume task {completed_task}: missing RNG state {path}.")
    payload = _safe_torch_load(path)
    random.setstate(payload["python"])
    np.random.set_state(payload["numpy"])
    torch.set_rng_state(payload["torch_cpu"])
    cuda_states = payload.get("torch_cuda", [])
    if cuda_states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_states)


def _restore_task_boundary(model, data_manager, completed_task, checkpoint_dir):
    """Restore the light task-boundary state needed to continue at t+1.

    Adapter histories are rebuilt by each learner's normal update_network path
    on the next task; here we restore learner counters and the cumulative head.
    """
    known_classes = sum(data_manager.get_task_size(i) for i in range(completed_task + 1))
    model._cur_task = int(completed_task)
    model._known_classes = int(known_classes)
    model._total_classes = int(known_classes)
    model._network.update_fc(int(known_classes))
    weight_path = os.path.join(checkpoint_dir, f"CLs_weight{completed_task}.pt")
    bias_path = os.path.join(checkpoint_dir, f"CLs_bias{completed_task}.pt")
    if not os.path.exists(weight_path) or not os.path.exists(bias_path):
        raise FileNotFoundError(
            f"Cannot resume task {completed_task}: missing classifier checkpoint files."
        )
    weight = _safe_torch_load(weight_path)
    bias = _safe_torch_load(bias_path)
    with torch.no_grad():
        model._network.fc.weight.copy_(weight.to(model._network.fc.weight.device))
        model._network.fc.bias.copy_(bias.to(model._network.fc.bias.device))
    # Restore last: constructing the temporary task-0 learner and classifier
    # above may consume RNG, but the next task must start from the exact state
    # recorded by the uninterrupted run.
    _restore_rng_state(checkpoint_dir, completed_task)
    logging.info(
        "Resumed task boundary %d (%d known classes); next task is %d.",
        completed_task,
        known_classes,
        completed_task + 1,
    )


def _evaluate_seen_tasks(model, data_manager, after_task, args):
    """Evaluate each seen task independently and return A[t, 0..t]."""
    row = []
    offset = 0
    workers = int(args.get("num_workers", 8))
    for eval_task in range(after_task + 1):
        size = int(data_manager.get_task_size(eval_task))
        dataset = data_manager.get_dataset(
            np.arange(offset, offset + size), source="test", mode="test"
        )
        loader = DataLoader(
            dataset,
            batch_size=int(args["batch_size"]),
            shuffle=False,
            num_workers=max(0, workers),
        )
        accuracy = float(model._compute_accuracy(model._network, loader))
        row.append(accuracy)
        offset += size
    return row


def _json_safe(value):
    if isinstance(value, torch.Tensor):
        data = value.detach().cpu()
        return data.item() if data.numel() == 1 else data.tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _backbone(model):
    network = model._network.module if hasattr(model._network, "module") else model._network
    return getattr(network, "backbone", None), network


def _adapter_magnitude_snapshot(model, task_id):
    backbone, _ = _backbone(model)
    stats = {}
    if backbone is not None and hasattr(backbone, "adapter_magnitude_stats"):
        stats = _json_safe(backbone.adapter_magnitude_stats()) or {}

    raw_modules = stats.get("raw_modules", {}) if isinstance(stats, dict) else {}
    normalized_modules = stats.get("normalized_modules", {}) if isinstance(stats, dict) else {}
    if not raw_modules and isinstance(stats, dict) and isinstance(stats.get("modules"), dict):
        for name, item in stats["modules"].items():
            if isinstance(item, dict):
                raw_modules[name] = float(
                    item.get(
                        "raw",
                        item.get("raw_fro", item.get("raw_frobenius_norm", 0.0)),
                    )
                )
                normalized_modules[name] = float(
                    item.get(
                        "normalized",
                        item.get(
                            "normalized_fro",
                            item.get("normalized_frobenius_norm", raw_modules[name]),
                        ),
                    )
                )
    raw_modules = {str(k): float(v) for k, v in raw_modules.items()}
    if not normalized_modules:
        normalized_modules = dict(raw_modules)
    normalized_modules = {str(k): float(v) for k, v in normalized_modules.items()}
    phi_raw = float(
        stats.get("phi_raw", stats.get("Phi_raw", np.sqrt(sum(v * v for v in raw_modules.values()))))
        if isinstance(stats, dict)
        else 0.0
    )
    phi_normalized = float(
        stats.get(
            "phi_normalized",
            stats.get("Phi_norm", np.sqrt(sum(v * v for v in normalized_modules.values()))),
        )
        if isinstance(stats, dict)
        else 0.0
    )
    return (
        {"task": int(task_id), "total": phi_raw, "modules": raw_modules},
        {"task": int(task_id), "total": phi_normalized, "modules": normalized_modules},
    )


def _coefficient_snapshot(model):
    backbone, _ = _backbone(model)
    if backbone is None:
        return [], {}
    state = {}
    if hasattr(backbone, "coefficient_state"):
        state = _json_safe(backbone.coefficient_state()) or {}
    alpha_values = state.get("alpha_values", state.get("alphas", [])) if isinstance(state, dict) else []
    b_stats = state.get("B_statistics", state.get("b_statistics", {})) if isinstance(state, dict) else {}
    if not alpha_values and hasattr(backbone, "task_alpha_prev"):
        previous = getattr(backbone, "task_alpha_prev", None)
        if previous is not None:
            alpha_values = [float(module.param.detach().cpu()) for module in previous]
        current = getattr(backbone, "task_alpha_curr", None)
        if current is not None:
            alpha_values = list(alpha_values) + [float(current.param.detach().cpu())]
    if not b_stats and hasattr(backbone, "beta_stats"):
        b_stats = _json_safe(backbone.beta_stats())
    return _json_safe(alpha_values), _json_safe(b_stats)


def _parameter_counts(model):
    backbone, network = _backbone(model)
    trainable = int(count_parameters_safely(network, trainable_only=True))
    stored_adapter = 0
    if backbone is not None and hasattr(backbone, "stored_adapter_parameter_count"):
        stored_adapter = int(backbone.stored_adapter_parameter_count())
    classifier = int(count_parameters_safely(network.fc)) if getattr(network, "fc", None) is not None else 0
    return trainable, stored_adapter + classifier


def _resume_signature(args):
    """Scientific settings that must not change inside one run directory."""
    # A denylist is safer than enumerating model flags: newly introduced
    # scientific options automatically participate in compatibility checks.
    operational = {
        "device", "output_dir", "output_root", "rebuttal_output", "resume",
        "managed_run", "run_dir", "checkpoint_dir", "filepath", "log_root",
        "tensorboard", "wandb", "max_tasks", "expected_tasks", "class_order",
        "nb_classes", "nb_tasks", "full_output",
    }
    signature = {}
    for key in sorted(args):
        if key in operational or key.startswith("wandb_"):
            continue
        signature[str(key)] = _json_safe(args[key])
    return signature


def _requires_NoTA_birth_anchors(args):
    """Whether this run declares immutable task-birth B as resume state."""
    return (
        str(args.get("model_name", "")).lower() == "nota"
        and str(args.get("NoTA_beta_anchor_reference", "")).lower() == "task_birth"
        and bool(args.get("use_bond_modulation", True))
        and bool(args.get("train_bond_modulation", args.get("NoTA_beta_prev_trainable", False)))
        and bool(args.get("use_coefficient_anchoring", True))
    )


_CHECKPOINT_TRANSACTION_DIR = ".checkpoint_transaction"


def _checkpoint_transaction_path(args):
    # Recover interrupted runs created before transactions moved into checkpoints.
    legacy = os.path.join(str(args["run_dir"]), _CHECKPOINT_TRANSACTION_DIR)
    if os.path.isdir(legacy):
        return legacy
    return os.path.join(str(args["checkpoint_dir"]), _CHECKPOINT_TRANSACTION_DIR)


def _checkpoint_file_inventory(checkpoint_dir):
    """Return stable relative paths for every regular checkpoint file."""
    paths = []
    if not os.path.isdir(checkpoint_dir):
        return paths
    for directory, subdirs, filenames in os.walk(checkpoint_dir):
        subdirs[:] = [name for name in subdirs if name != _CHECKPOINT_TRANSACTION_DIR]
        subdirs.sort()
        filenames.sort()
        for filename in filenames:
            path = os.path.join(directory, filename)
            if not os.path.isfile(path) or os.path.islink(path):
                continue
            paths.append(os.path.relpath(path, checkpoint_dir))
    return paths


def _begin_checkpoint_transaction(args, task_id):
    """Snapshot the last committed boundary before H-NoTA mutates checkpoints.

    H-NoTA intentionally rewrites historical alpha/B state after each task. A
    failure between those writes and progress.json publication must not make a
    resumed run start from an uncommitted, already-adjusted coefficient.
    """
    # _train is the managed-output driver. Protect every H-NoTA variant because
    # alpha-only also rewrites historical alpha checkpoints, while B-only/full
    # rewrite historical B and publish immutable birth anchors.
    if str(args.get("model_name", "")).lower() != "nota":
        return None
    checkpoint_dir = str(args["checkpoint_dir"])
    transaction_dir = _checkpoint_transaction_path(args)
    if os.path.exists(transaction_dir):
        raise RuntimeError(
            "Unrecovered checkpoint transaction exists; recovery must run before training."
        )
    backup_dir = os.path.join(transaction_dir, "backup")
    os.makedirs(backup_dir, exist_ok=False)
    inventory = _checkpoint_file_inventory(checkpoint_dir)
    try:
        for relative in inventory:
            source = os.path.join(checkpoint_dir, relative)
            destination = os.path.join(backup_dir, relative)
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            shutil.copy2(source, destination)
        atomic_write_json(
            os.path.join(transaction_dir, "transaction.json"),
            {
                "version": 1,
                "task_id": int(task_id),
                "checkpoint_dir": os.path.abspath(checkpoint_dir),
                "inventory": inventory,
            },
        )
    except Exception:
        shutil.rmtree(transaction_dir, ignore_errors=True)
        raise
    logging.info(
        "Prepared checkpoint transaction for task %d (%d prior files).",
        int(task_id),
        len(inventory),
    )
    return transaction_dir


def _recover_checkpoint_transaction(args, progress):
    """Rollback an uncommitted task, or clean a transaction committed by progress."""
    transaction_dir = _checkpoint_transaction_path(args)
    if not os.path.isdir(transaction_dir):
        return False
    marker_path = os.path.join(transaction_dir, "transaction.json")
    marker = _read_json(marker_path)
    if not isinstance(marker, dict):
        # A failure while preparing the backup cannot have modified checkpoints.
        shutil.rmtree(transaction_dir, ignore_errors=True)
        logging.warning("Removed incomplete checkpoint transaction preparation.")
        return True
    task_id = int(marker.get("task_id", -1))
    if task_id < 0:
        raise RuntimeError("Checkpoint transaction task id is invalid.")
    checkpoint_dir = str(args["checkpoint_dir"])
    recorded_checkpoint_dir = os.path.abspath(str(marker.get("checkpoint_dir", "")))
    if recorded_checkpoint_dir != os.path.abspath(checkpoint_dir):
        raise RuntimeError("Checkpoint transaction belongs to a different run directory.")
    inventory_raw = marker.get("inventory")
    if not isinstance(inventory_raw, list) or not all(
        isinstance(item, str) for item in inventory_raw
    ):
        raise RuntimeError("Checkpoint transaction inventory is invalid.")
    completed_task = int(progress.get("completed_task", -1)) if isinstance(progress, dict) else -1
    if completed_task >= task_id:
        shutil.rmtree(transaction_dir, ignore_errors=True)
        logging.info("Cleaned committed checkpoint transaction for task %d.", task_id)
        return True

    inventory = set(inventory_raw)
    backup_dir = os.path.join(transaction_dir, "backup")

    # Remove artifacts that did not exist at the last committed boundary.
    for relative in _checkpoint_file_inventory(checkpoint_dir):
        if relative not in inventory:
            os.unlink(os.path.join(checkpoint_dir, relative))

    # Use real copies, not hard links: torch.save calls can truncate
    # their targets in place, which would also mutate a hard-linked backup.
    for relative in sorted(inventory):
        backup = os.path.join(backup_dir, relative)
        if not os.path.isfile(backup):
            raise RuntimeError(
                f"Checkpoint transaction backup is incomplete: missing {relative}"
            )
        target = os.path.join(checkpoint_dir, relative)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        temporary = f"{target}.rollback.{os.getpid()}"
        shutil.copy2(backup, temporary)
        os.replace(temporary, target)

    shutil.rmtree(transaction_dir, ignore_errors=True)
    logging.warning(
        "Rolled back uncommitted checkpoint artifacts for task %d; "
        "the task will restart from boundary %d.",
        task_id,
        completed_task,
    )
    return True


def _finish_checkpoint_transaction(args, transaction_dir):
    if transaction_dir is None:
        return
    expected = os.path.abspath(_checkpoint_transaction_path(args))
    if os.path.abspath(transaction_dir) != expected:
        raise RuntimeError("Refusing to finish an unexpected checkpoint transaction path.")
    shutil.rmtree(transaction_dir, ignore_errors=True)


def _required_component_paths(args, completed_task):
    checkpoint_dir = str(args.get("checkpoint_dir", args.get("filepath", "")))
    model_name = str(args.get("model_name", "")).lower()
    required = []
    for task_id in range(completed_task + 1):
        if model_name == "sdlora":
            names = [
                f"lora_w_a_{task_id}.pt",
                f"lora_w_b_{task_id}.pt",
                f"scaling_factor{task_id}.pt",
                f"CLs_weight{task_id}.pt",
                f"CLs_bias{task_id}.pt",
            ]
        elif model_name == "nota":
            names = [
                f"NoTA_q_task_{task_id}.pt",
                f"NoTA_v_task_{task_id}.pt",
                f"NoTA_beta_task_{task_id}.pt",
                f"CLs_weight{task_id}.pt",
                f"CLs_bias{task_id}.pt",
            ]
            if _requires_NoTA_birth_anchors(args):
                names.append(f"NoTA_beta_birth_task_{task_id}.pt")
            if bool(args.get("use_task_coefficients", args.get("NoTA_task_alpha", False))):
                names.append(f"NoTA_taskalpha_task_{task_id}.pt")
            if bool(args.get("NoTA_rank_gating", False)):
                names.append(f"NoTA_gates_task_{task_id}.pt")
        else:
            names = [f"CLs_weight{task_id}.pt", f"CLs_bias{task_id}.pt"]
        names.append(f"rng_state_task_{task_id}.pt")
        required.extend(os.path.join(checkpoint_dir, name) for name in names)
    missing = [path for path in required if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(
            "Task checkpoint is incomplete; missing: " + ", ".join(missing[:8])
        )
    return required


def _write_checkpoint_manifest(args, task_id, class_order, result):
    paths = _required_component_paths(args, task_id)
    run_dir = args["run_dir"]
    uses_birth_anchors = _requires_NoTA_birth_anchors(args)
    manifest = {
        "version": 2 if uses_birth_anchors else 1,
        "checkpoint_kind": "task_boundary",
        "completed_task": int(task_id),
        "next_task": int(task_id + 1),
        "method": result["method"],
        "dataset": result["dataset"],
        "seed": int(result["seed"]),
        "class_order": list(map(int, class_order)),
        "component_files": [os.path.relpath(path, run_dir) for path in paths],
        "resolved_config_file": os.path.relpath(
            os.path.join(args["checkpoint_dir"], "config.resolved.json"), run_dir
        ),
        "progress_file": os.path.relpath(
            os.path.join(args["checkpoint_dir"], "progress.json"), run_dir
        ),
    }
    if bool(args.get("full_output", False)):
        manifest["result_file"] = "results.json"
    if uses_birth_anchors:
        manifest["beta_anchor_semantics"] = "immutable_task_completion_v1"
    path = os.path.join(args["checkpoint_dir"], f"checkpoint_task_{task_id}.json")
    atomic_write_json(path, manifest)
    return path


def _publish_result(run_dir, result, full_output=False):
    """Publish user-facing outputs atomically, with results.json written last."""
    write_accuracy_matrix_csv(
        os.path.join(run_dir, "accuracy_matrix.csv"), result["accuracy_matrix"]
    )
    if not full_output:
        return
    write_summary_csv(os.path.join(run_dir, "summary.csv"), result)
    write_magnitude_csv(
        os.path.join(run_dir, "adapter_magnitudes.csv"),
        result["raw_magnitude_trajectory"],
        result["normalized_magnitude_trajectory"],
    )
    atomic_write_json(os.path.join(run_dir, "results.json"), result)


def _train(args):
    run_dir = args["run_dir"]
    full_output = bool(args.get("full_output", False))
    if not bool(args.get("resume", True)) and os.path.isdir(run_dir) and os.listdir(run_dir):
        raise FileExistsError(
            "--no-resume requires a new or empty output directory; "
            f"refusing to mix existing checkpoints with a fresh run: {run_dir}"
        )
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(str(args.get("checkpoint_dir", args.get("filepath", run_dir))), exist_ok=True)
    logfilename = os.path.join(run_dir, "train.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(filename)s] => %(message)s",
        handlers=[
            logging.FileHandler(filename=logfilename),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )
    for name in ("models.NoTA", "backbone.NoTA"):
        logging.getLogger(name).setLevel(logging.DEBUG if full_output else logging.INFO)

    progress_path = os.path.join(args["checkpoint_dir"], "progress.json")
    progress_on_disk = _read_json(progress_path)
    if progress_on_disk is None:
        progress_on_disk = _read_json(os.path.join(run_dir, "progress.json"))
    _recover_checkpoint_transaction(args, progress_on_disk)
    progress = progress_on_disk if bool(args.get("resume", True)) else None
    requested_resume_signature = _resume_signature(args)
    if progress is not None:
        if int(progress.get("seed", args["seed"])) != int(args["seed"]):
            raise ValueError("Resume progress seed does not match this run.")
        if progress.get("dataset", args["dataset"]) != args["dataset"]:
            raise ValueError("Resume progress dataset does not match this run.")
        current_method = str(args.get("method", args.get("prefix", args["model_name"])))
        if str(progress.get("method", current_method)) != current_method:
            raise ValueError("Resume progress method does not match this run.")
        recorded_signature = progress.get("resume_signature")
        if recorded_signature is not None and recorded_signature != requested_resume_signature:
            raise ValueError(
                "Resume settings differ from the existing run directory; use a new output directory."
            )
        if progress.get("class_order") is not None:
            args["class_order"] = progress["class_order"]

    # Persist the effective CLI-overridden configuration while device ids are
    # still plain JSON values.  Each isolated run is therefore self-describing.
    resolved_config = _json_safe(args)
    atomic_write_json(
        os.path.join(args["checkpoint_dir"], "config.resolved.json"), resolved_config
    )
    if full_output:
        atomic_write_json(os.path.join(run_dir, "config.resolved.json"), resolved_config)

    _set_device(args)
    _set_random(args["seed"], args.get("device"))
    print_args(args)

    data_manager = DataManager(
        args["dataset"],
        args["shuffle"],
        args["seed"],
        args["init_cls"],
        args["increment"],
        args,
    )
    class_order = list(map(int, data_manager._class_order))
    args["class_order"] = class_order
    args["nb_classes"] = int(data_manager.nb_classes)
    resolved_tasks = int(data_manager.nb_tasks)
    if args.get("expected_tasks") is not None:
        expected_tasks = int(args["expected_tasks"])
        if expected_tasks != resolved_tasks:
            raise ValueError(
                "Resolved task split does not match expected_tasks: "
                f"{resolved_tasks} != {expected_tasks}."
            )
    task_limit = resolved_tasks
    if args.get("max_tasks") is not None:
        requested = int(args["max_tasks"])
        if requested <= 0:
            raise ValueError("max_tasks must be positive.")
        task_limit = min(task_limit, requested)
    args["nb_tasks"] = task_limit

    completed_task = -1
    accuracy_matrix = []
    raw_trajectory = []
    normalized_trajectory = []
    alpha_history = []
    b_history = []
    trainable_history = []
    stored_history = []
    if progress is not None:
        completed_task = int(progress.get("completed_task", -1))
        prior = progress.get("result", {})
        accuracy_matrix = normalize_accuracy_matrix(prior.get("accuracy_matrix", []))
        raw_trajectory = prior.get("raw_magnitude_trajectory", [])
        normalized_trajectory = prior.get("normalized_magnitude_trajectory", [])
        alpha_history = prior.get("alpha_values", [])
        b_history = prior.get("B_statistics", [])
        trainable_history = progress.get("trainable_parameter_trajectory", [])
        stored_history = progress.get("stored_parameter_trajectory", [])
        if len(accuracy_matrix) != completed_task + 1:
            raise ValueError("Resume progress has an inconsistent accuracy matrix length.")

    if completed_task >= task_limit:
        raise ValueError(
            f"Resume checkpoint has {completed_task + 1} tasks, exceeding requested limit {task_limit}."
        )
    if completed_task == task_limit - 1:
        prior = validate_output_schema(progress.get("result", {}))
        if int(prior.get("completed_tasks", 0)) != task_limit:
            raise ValueError("Completed progress contains an inconsistent result payload.")
        prior["accuracy_matrix"] = accuracy_matrix_to_square(prior["accuracy_matrix"])
        _required_component_paths(args, completed_task)
        manifest_rel = progress.get("checkpoint_manifest")
        if not manifest_rel or not os.path.isfile(os.path.join(run_dir, manifest_rel)):
            raise FileNotFoundError("Completed progress is missing its checkpoint manifest.")
        # Repair a possible interruption between progress publication and the
        # final user-facing result publication, then return idempotently.
        atomic_write_json(progress_path, progress)
        if full_output:
            atomic_write_json(os.path.join(run_dir, "progress.json"), progress)
        _publish_result(run_dir, prior, full_output=full_output)
        logging.info("Run already complete through task %d; verified and skipped.", completed_task)
        return

    model = factory.get_model(args["model_name"], args)
    if completed_task >= 0:
        _required_component_paths(args, completed_task)
        _restore_task_boundary(
            model,
            data_manager,
            completed_task,
            str(args.get("checkpoint_dir", args["filepath"])),
        )

    final_result = None
    for task in range(completed_task + 1, task_limit):
        logging.info("Task %d/%d", task + 1, task_limit)
        logging.info("All params before update: %d", count_parameters(model._network))
        logging.info("Trainable params before update: %d", count_parameters(model._network, True))
        checkpoint_transaction = _begin_checkpoint_transaction(args, task)
        model.incremental_train(data_manager)
        if int(model._cur_task) != task:
            raise RuntimeError(f"Learner task index drift: expected {task}, got {model._cur_task}.")

        backbone, _ = _backbone(model)
        component_audit = {}
        if backbone is not None and hasattr(backbone, "assert_component_state"):
            # Includes optimizer exclusion/gradient/value invariants captured by
            # the H-NoTA learner during its most recent optimization step.
            component_audit = _json_safe(backbone.assert_component_state())
        elif backbone is not None and hasattr(backbone, "assert_coefficient_state"):
            component_audit = _json_safe(backbone.assert_coefficient_state())
        classifier_audit = {}
        if hasattr(model, "classifier_state_audit"):
            classifier_audit = _json_safe(model.classifier_state_audit())

        row = _evaluate_seen_tasks(model, data_manager, task, args)
        if len(row) != task + 1:
            raise RuntimeError(
                f"Accuracy row shape mismatch after task {task}: expected {task + 1}, got {len(row)}."
            )
        accuracy_matrix.append(row)
        model.after_task()

        raw_snapshot, normalized_snapshot = _adapter_magnitude_snapshot(model, task)
        raw_trajectory.append(raw_snapshot)
        normalized_trajectory.append(normalized_snapshot)
        alpha_values, b_statistics = _coefficient_snapshot(model)
        alpha_history.append({"task": task, "values": alpha_values})
        b_history.append({"task": task, "statistics": b_statistics})
        trainable_parameters, stored_parameters = _parameter_counts(model)
        trainable_history.append(trainable_parameters)
        stored_history.append(stored_parameters)

        metrics = compute_metrics(accuracy_matrix)
        method = str(args.get("method", args.get("prefix", args["model_name"])))
        rank = int(
            args.get(
                "rank",
                args.get("sdlora_rank", args.get("NoTA_rank", 10 if args["model_name"] == "sdlora" else 1)),
            )
        )
        final_result = {
            "method": method,
            "dataset": str(args["dataset"]),
            "tasks": task_limit,
            "rank": rank,
            "seed": int(args["seed"]),
            "Acc": float(metrics["Acc"]),
            "AAA": float(metrics["AAA"]),
            "flat_AAA": float(metrics["flat_AAA"]),
            "forgetting": float(metrics["forgetting"]),
            "trainable_parameters": int(trainable_parameters),
            "stored_parameters": int(stored_parameters),
            "accuracy_matrix": accuracy_matrix_to_square(accuracy_matrix),
            "raw_magnitude_trajectory": raw_trajectory,
            "normalized_magnitude_trajectory": normalized_trajectory,
            "alpha_values": alpha_history,
            "B_statistics": b_history,
            "completed_tasks": task + 1,
            "status": "complete" if task + 1 == task_limit else "partial",
            "class_order": class_order,
            "global_norm": {
                "enabled": bool(args.get("use_global_norm", False)),
                "tau": float(args.get("global_norm_tau", 1.0)),
                "epsilon": float(args.get("global_norm_epsilon", 1e-4)),
            },
            "checkpoint_kind": "task_boundary",
            "checkpoint_manifest": os.path.relpath(
                os.path.join(args["checkpoint_dir"], f"checkpoint_task_{task}.json"),
                run_dir,
            ),
            "component_state_audit": component_audit,
            "classifier_state_audit": classifier_audit,
        }
        # Validate all required fields and equations before publishing files.
        final_result = validate_output_schema(final_result)
        # Persist a true T x T matrix (undefined future cells are null) while
        # keeping the canonical ragged representation internally for metrics.
        final_result["accuracy_matrix"] = accuracy_matrix_to_square(
            final_result["accuracy_matrix"]
        )
        _save_rng_state(args["checkpoint_dir"], task)
        manifest_path = _write_checkpoint_manifest(args, task, class_order, final_result)
        progress_payload = {
            "version": 1,
            "completed_task": task,
            "seed": int(args["seed"]),
            "dataset": str(args["dataset"]),
            "method": method,
            "class_order": class_order,
            "resume_signature": requested_resume_signature,
            "checkpoint_manifest": os.path.relpath(manifest_path, run_dir),
            "trainable_parameter_trajectory": trainable_history,
            "stored_parameter_trajectory": stored_history,
            "result": final_result,
        }
        atomic_write_json(progress_path, progress_payload)
        # progress.json is the commit record. A failure before this line leaves
        # the rollback snapshot for the next invocation; after it, artifacts are
        # an accepted task boundary and the snapshot can be discarded.
        _finish_checkpoint_transaction(args, checkpoint_transaction)
        if full_output:
            atomic_write_json(os.path.join(run_dir, "progress.json"), progress_payload)
        # Publish results only after all checkpoint metadata is durable.
        _publish_result(run_dir, final_result, full_output=full_output)
        logging.info(
            "Task %d metrics: Acc=%.4f AAA=%.4f flat_AAA=%.4f forgetting=%.4f",
            task,
            metrics["Acc"],
            metrics["AAA"],
            metrics["flat_AAA"],
            metrics["forgetting"],
        )

    if final_result is not None:
        result_name = "results.json" if full_output else "accuracy_matrix.csv"
        logging.info("Result written to %s", os.path.join(run_dir, result_name))
    logger = getattr(model, "_logger", None)
    if logger is not None:
        try:
            logger.flush()
            logger.close()
        except Exception:
            pass


def _set_device(args):
    device_type = args["device"]
    gpus = []
    for device in device_type:
        device_text = str(device).strip().lower()
        if device_text == "cpu" or int(device_text) < 0:
            device = torch.device("cpu")
        else:
            device = torch.device("cuda:{}".format(int(device_text)))

        gpus.append(device)

    args["device"] = gpus
    # Set default CUDA device to the first specified GPU to prevent CUDA context on GPU 0
    try:
        if len(gpus) > 0 and gpus[0].type == 'cuda':
            torch.cuda.set_device(gpus[0])
    except Exception:
        pass


def _set_random(seed=1, devices=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Only initialize CUDA on the selected device to avoid touching GPU 0
    try:
        if devices and len(devices) > 0 and devices[0].type == 'cuda':
            torch.cuda.set_device(devices[0])
            torch.cuda.manual_seed_all(seed)
        elif torch.cuda.is_available():
            # fallback: seed current default device only
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def print_args(args):
    for key, value in args.items():
        logging.info("{}: {}".format(key, value))
