"""Load the final clinical Linear D and its saved evaluation for the main notebook."""

import json
from pathlib import Path

from .config import Config
from .default_model import SemanticRetrievalModel, _bound_path
from .utils import file_hash


FINAL_RUN = "arch_7d140f9ace32/refine_1cb1e9a1bd54/final"
FINAL_DIR = Config().output_dir / "runs" / FINAL_RUN
FINAL_PROTOCOL_SHA256 = "efef481b8e2cbd569e6de4eea20ad49a701e02d39b63d0d79a0a5fb881d64074"


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _verify(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"Missing final model artifact: {path}")
    if file_hash(path) != expected:
        raise ValueError(f"Final model artifact differs from the locked run: {path}")
    return path


def _protocol():
    return _read_json(_verify(FINAL_DIR / "protocol.json", FINAL_PROTOCOL_SHA256))


def _checked_binding(protocol, name):
    binding = protocol["bindings"][name]
    return _verify(_bound_path(binding), binding["sha256"])


def final_model_info():
    """Read the frozen selection and exact trial metadata without loading encoders."""
    protocol = _protocol()
    checkpoint = _checked_binding(protocol, "package")
    trial_checkpoint = _checked_binding(protocol, "selected_checkpoint")
    _checked_binding(protocol, "manifest")
    feature_protocol = _read_json(_checked_binding(protocol, "feature_protocol"))
    selection = _read_json(_checked_binding(protocol, "val_selection"))
    trial = _read_json(trial_checkpoint.with_name("complete.json"))
    if (trial["hashes"]["best.pt"] != protocol["bindings"]["selected_checkpoint"]["sha256"]
            or trial["spec"]["architecture"] != selection["settings"]["head"]
            or trial["score"] != selection["metrics"]["clinical_score"]):
        raise ValueError("Final training metadata disagrees with the locked selection")
    return {
        "method": "Final_D_Linear",
        "display_name": "Final clinical D (Linear)",
        "run_name": FINAL_RUN,
        "checkpoint": checkpoint,
        "checkpoint_sha256": protocol["bindings"]["package"]["sha256"],
        "feature_repo": feature_protocol["repo"],
        "feature_revision": feature_protocol["resolved_revision"],
        "best_step": trial["best_step"],
        "training_spec": trial["spec"],
        "training_history": trial_checkpoint.with_name("history.csv"),
        "training_history_sha256": trial["hashes"]["history.csv"],
        "validation": selection["metrics"],
    }


def load_final_training_history(info):
    """Read the loss and VAL history of the selected trial."""
    import pandas as pd

    return pd.read_csv(_verify(info["training_history"], info["training_history_sha256"]))


def load_final_test_table(filename, **read_csv_options):
    """Read a verified CSV from the frozen TEST bundle without ranking or inference."""
    import pandas as pd

    if Path(filename).name != filename or not filename.endswith(".csv"):
        raise ValueError("Provide the name of a saved TEST CSV")
    _protocol()
    marker = _read_json(FINAL_DIR / "complete.json")
    if (marker["protocol_sha256"] != FINAL_PROTOCOL_SHA256 or marker["split"] != "test"
            or marker["results_used_for_training_or_selection"] is not False):
        raise ValueError("TEST results are not bound to the frozen final protocol")
    return pd.read_csv(_verify(FINAL_DIR / filename, marker["outputs"][filename]), **read_csv_options)


class FinalRetrievalModel(SemanticRetrievalModel):
    """Frozen BiomedCLIP, equal frontal/lateral fusion and the final clinical W."""

    @staticmethod
    def _model_info():
        return final_model_info()

    def _load_adapter(self, _signature):
        import torch

        from .models.biomedclip import ImageAdapter
        from .utils import device

        checkpoint = _verify(self.metadata["checkpoint"], self.metadata["checkpoint_sha256"])
        package = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (package["variant"] != "Linear"
                or package["model_spec"] != {"head": "Linear", "centering": 0.0, "prior_power": 0.0}
                or package["beta"] != 0.0
                or package["step"] != self.metadata["best_step"]
                or package["training_spec"] != self.metadata["training_spec"]
                or package["feature_model_repo"] != self.metadata["feature_repo"]
                or package["feature_revision"] != self.metadata["feature_revision"]):
            raise ValueError("Final checkpoint does not match its linear head or BiomedCLIP features")
        state = {name.removeprefix("adapter."): value for name, value in package["state_dict"].items()}
        adapter = ImageAdapter()
        adapter.load_state_dict(state, strict=True)
        target = self.target_device if self.target_device is not None else device()
        return adapter.requires_grad_(False).eval().to(target)


def load_final_model(*, device=None):
    """Use the main notebook's locked final D for dual-view report retrieval."""
    return FinalRetrievalModel(device=device)
