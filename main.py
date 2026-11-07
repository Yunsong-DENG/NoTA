import json
import argparse
from trainer import train

def main():
    cli = vars(setup_parser().parse_args())
    param = load_json(cli.pop("config"))
    method = cli.pop("method")
    # Explicit CLI options override JSON defaults.
    for key, value in cli.items():
        if value is not None:
            param[key] = value

    if method is not None:
        if str(param.get("model_name", "")).lower() != "nota":
            raise ValueError("--method requires a NoTA/H-NoTA configuration.")
        param["method"] = method
        hierarchical = method == "H-NoTA"
        for key in (
            "use_task_coefficients", "train_task_coefficients",
            "use_bond_modulation", "train_bond_modulation",
            "use_coefficient_anchoring",
        ):
            param[key] = hierarchical

    if "seed" not in param:
        raise ValueError("A seed (or seed list) must be provided in JSON or via --seed.")
    if isinstance(param["seed"], int):
        param["seed"] = [param["seed"]]
    if isinstance(param.get("device"), str):
        param["device"] = [item.strip() for item in param["device"].split(",") if item.strip()]

    train(param)

def load_json(setting_path):
    with open(setting_path, encoding="utf-8") as data_file:
        param = json.load(data_file)
    return param

def setup_parser():
    parser = argparse.ArgumentParser(
        description="Train and evaluate NoTA, H-NoTA or SD-LoRA in class-incremental learning."
    )
    parser.add_argument('--config', type=str, required=True,
                        help='Path to a JSON experiment configuration.')
    parser.add_argument('--method', choices=['NoTA', 'H-NoTA'], default=None,
                        help='Select NoTA without coefficients or H-NoTA with trainable coefficients.')
    parser.add_argument('--seed', type=int, action='append', default=None,
                        help='Seed override. Repeat the option to run multiple seeds.')
    parser.add_argument('--device', type=str, default=None,
                        help='Comma-separated logical CUDA ids, or -1 for CPU.')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Exact run directory (supports {seed} placeholder).')
    parser.add_argument('--output-root', type=str, default=None,
                        help='Root for automatically named method/seed directories.')
    output = parser.add_mutually_exclusive_group()
    output.add_argument('--full-output', dest='full_output', action='store_true',
                        help='Also export result summaries and coefficient diagnostics.')
    output.add_argument('--no-full-output', dest='full_output', action='store_false',
                        help='Keep only checkpoints, train.log and accuracy_matrix.csv (default).')
    parser.set_defaults(full_output=None)
    parser.add_argument('--data-root', type=str, default=None,
                        help='Parent directory containing the dataset folders.')
    parser.add_argument('--max-tasks', type=int, default=None,
                        help='Stop after this many tasks; intended for smoke tests only.')
    parser.add_argument('--init-cls', type=int, default=None)
    parser.add_argument('--increment', type=int, default=None)
    parser.add_argument('--init-epoch', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--samples-per-class', type=int, default=None,
                        help='Deterministically cap train and test samples per class.')
    parser.add_argument('--num-workers', type=int, default=None)
    parser.add_argument('--expected-tasks', type=int, default=None,
                        help='Fail if the resolved class split has a different task count.')
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument('--resume', dest='resume', action='store_true')
    resume.add_argument('--no-resume', dest='resume', action='store_false')
    parser.set_defaults(resume=None)
    pretrained = parser.add_mutually_exclusive_group()
    pretrained.add_argument('--pretrained', dest='pretrained', action='store_true')
    pretrained.add_argument('--no-pretrained', dest='pretrained', action='store_false')
    parser.set_defaults(pretrained=None)
    wandb = parser.add_mutually_exclusive_group()
    wandb.add_argument('--wandb', dest='wandb', action='store_true')
    wandb.add_argument('--no-wandb', dest='wandb', action='store_false')
    parser.set_defaults(wandb=None)
    tensorboard = parser.add_mutually_exclusive_group()
    tensorboard.add_argument('--tensorboard', dest='tensorboard', action='store_true')
    tensorboard.add_argument('--no-tensorboard', dest='tensorboard', action='store_false')
    parser.set_defaults(tensorboard=None)
    return parser

if __name__ == '__main__':
    main()
