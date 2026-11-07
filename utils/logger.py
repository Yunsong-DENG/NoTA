import logging
from typing import Optional, Any


try:
    import wandb  # type: ignore
except Exception:
    wandb = None  # lazy optional

try:
    from torch.utils.tensorboard import SummaryWriter  # type: ignore
except Exception:
    SummaryWriter = None  # type: ignore


class Logger:
    """
    Simple adapter that mirrors a subset of TensorBoard SummaryWriter API
    and also logs to Weights & Biases when enabled.
    """

    def __init__(self, tb_writer: Optional[Any] = None, wb_run: Optional[Any] = None):
        self.tb = tb_writer
        self.wb = wb_run

    def add_scalar(self, tag: str, value: float, global_step: Optional[int] = None, walltime: Optional[float] = None):
        if self.tb is not None:
            try:
                self.tb.add_scalar(tag, value, global_step=global_step, walltime=walltime)
            except Exception:
                pass
        if self.wb is not None:
            try:
                # Prefer explicit step to align curves
                self.wb.log({tag: value}, step=global_step)
            except Exception:
                pass

    def add_histogram(self, tag: str, values, global_step: Optional[int] = None, bins: Optional[int] = None):
        if self.tb is not None:
            try:
                if bins is None:
                    self.tb.add_histogram(tag, values, global_step)
                else:
                    self.tb.add_histogram(tag, values, global_step, bins=bins)
            except Exception:
                pass
        if self.wb is not None and wandb is not None:
            try:
                self.wb.log({tag: wandb.Histogram(values)}, step=global_step)
            except Exception:
                pass

    def add_image(self, tag: str, img, global_step: Optional[int] = None):
        if self.tb is not None:
            try:
                self.tb.add_image(tag, img, global_step)
            except Exception:
                pass
        if self.wb is not None and wandb is not None:
            try:
                # Convert CHW tensors to HWC images for W&B.
                img_wb = img
                try:
                    import numpy as _np  # type: ignore
                    if hasattr(img, 'numpy'):
                        arr = img.detach().cpu().numpy() if hasattr(img, 'detach') else img.numpy()
                    else:
                        arr = img
                    if isinstance(arr, _np.ndarray):
                        if arr.ndim == 3 and arr.shape[0] in (1, 3, 4):
                            # CHW -> HWC
                            img_wb = _np.transpose(arr, (1, 2, 0))
                except Exception:
                    img_wb = img
                self.wb.log({tag: wandb.Image(img_wb)}, step=global_step)
            except Exception:
                pass

    def add_text(self, tag: str, text: str, global_step: Optional[int] = None):
        if self.tb is not None:
            try:
                self.tb.add_text(tag, text, global_step)
            except Exception:
                pass
        if self.wb is not None and wandb is not None:
            try:
                # Store text in a W&B log field.
                self.wb.log({tag: text}, step=global_step)
            except Exception:
                pass

    def log(self, data: dict, step: Optional[int] = None):
        # convenience passthrough to wandb only
        if self.wb is not None:
            try:
                self.wb.log(data, step=step)
            except Exception:
                pass

    def flush(self):
        if self.tb is not None:
            try:
                self.tb.flush()
            except Exception:
                pass

    def close(self):
        if self.tb is not None:
            try:
                self.tb.close()
            except Exception:
                pass
        if self.wb is not None:
            try:
                self.wb.finish()
            except Exception:
                pass


def create_logger(args: dict, tb_logdir: Optional[str] = None, enable_tb: bool = True, enable_wandb: bool = False) -> Optional[Logger]:
    """
    Build a Logger that writes to TensorBoard and/or W&B based on flags.
    - args keys (optional):
      wandb_project, wandb_entity, wandb_group, wandb_name, wandb_tags (list), wandb_dir, wandb_resume
    """
    tb_writer = None
    wb_run = None

    # TensorBoard
    if enable_tb and SummaryWriter is not None and tb_logdir:
        try:
            tb_writer = SummaryWriter(tb_logdir)
        except Exception as e:
            logging.warning(f"TensorBoard writer init failed: {e}")
            tb_writer = None

    # Weights & Biases
    if enable_wandb and wandb is not None:
        try:
            project = str(args.get('wandb_project', 'sd-lora-cl'))
            entity = args.get('wandb_entity', None)
            group = args.get('wandb_group', args.get('prefix', 'exp'))
            name = args.get('wandb_name', None)
            if name is None:
                # default run name: {prefix}_seed{seed}
                seed_val = args.get('seed', 0)
                if isinstance(seed_val, (list, tuple)) and len(seed_val) > 0:
                    seed_val = seed_val[0]
                name = f"{args.get('prefix', 'exp')}_seed{seed_val}"
            tags = args.get('wandb_tags', None)
            dir_ = args.get('wandb_dir', None)
            resume = args.get('wandb_resume', None)

            wb_kwargs = dict(project=project, entity=entity, group=group, name=name,
                             tags=tags, dir=dir_, resume=resume, config=args)
            # Use a simple init without deprecated reinit parameter
            wb_run = wandb.init(**wb_kwargs)
        except Exception as e:
            logging.warning(f"wandb init failed or not logged in, skipping W&B: {e}")
            wb_run = None

    # Disable logging when neither backend is available.
    if tb_writer is None and wb_run is None:
        return None
    return Logger(tb_writer=tb_writer, wb_run=wb_run)
