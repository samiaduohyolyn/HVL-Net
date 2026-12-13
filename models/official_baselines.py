"""Pinned adapters for author-released comparison models.

The project deliberately does not vendor external model sources.  The
corresponding author repositories are fetched at fixed commits by
``scripts/fetch_official_baselines.py`` and cached under
``external/official_models``.  This keeps GPL/unlicensed sources outside the
maintained project modules while ensuring that a method name never falls back
to a local look-alike implementation.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class OfficialSourceSpec:
    key: str
    repository: str
    commit: str
    license: str
    required_paths: tuple[str, ...]
    paper: str
    doi: str
    input_kind: str


OFFICIAL_SOURCE_SPECS: dict[str, OfficialSourceSpec] = {
    "unetformer_full": OfficialSourceSpec(
        key="unetformer",
        repository="https://github.com/WangLibo1995/GeoSeg",
        commit="9453fe48209c4626b29e35e61bab93b61212c4b1",
        license="GPL-3.0",
        required_paths=("geoseg/models/UNetFormer.py", "LICENSE"),
        paper="UNetFormer: A UNet-like transformer for efficient semantic segmentation of remote sensing urban scene imagery",
        doi="10.1016/j.isprsjprs.2022.06.008",
        input_kind="static_2d",
    ),
    "unetmamba_full": OfficialSourceSpec(
        key="unetmamba",
        repository="https://github.com/EnzeZhu2001/UNetMamba",
        commit="b286316d51e37fd2fa681bd09baad9ed3f041489",
        license="Apache-2.0",
        required_paths=("unetmamba_model/models/UNetMamba.py", "LICENSE"),
        paper="UNetMamba: An Efficient UNet-Like Mamba for Semantic Segmentation of High-Resolution Remote Sensing Images",
        doi="10.1109/LGRS.2024.3505193",
        input_kind="static_2d",
    ),
    "vistaformer_full": OfficialSourceSpec(
        key="vistaformer",
        repository="https://github.com/macdonaldezra/VistaFormer",
        commit="54c585fe6cf6c70a46d384a77f3d05684ad2eb18",
        license="NO-LICENSE-FILE",
        required_paths=(
            "vistaformer/models/vistaformer.py",
            "vistaformer/models/layers.py",
            "vistaformer/models/backbone.py",
            "vistaformer/models/head.py",
        ),
        paper="VistaFormer: Scalable Vision Transformers for Satellite Image Time Series Segmentation",
        doi="10.48550/arXiv.2409.08461",
        input_kind="full_temporal",
    ),
    "tsvit_full": OfficialSourceSpec(
        key="tsvit",
        repository="https://github.com/michaeltrs/DeepSatModels",
        commit="53e655936be088522ec419b3ead38684c20ae1ec",
        license="Apache-2.0",
        required_paths=(
            "models/TSViT/TSViTdense.py",
            "models/TSViT/module.py",
            "utils/config_files_utils.py",
            "LICENSE.txt",
        ),
        paper="ViTs for SITS: Vision Transformers for Satellite Image Time Series",
        doi="10.1109/CVPR52729.2023.01004",
        input_kind="full_temporal",
    ),
    "utae_full": OfficialSourceSpec(
        key="utae",
        repository="https://github.com/VSainteuf/utae-paps",
        commit="987874e27a98bb399277f2d55eb010744d26f881",
        license="MIT",
        required_paths=(
            "src/backbones/utae.py",
            "src/backbones/ltae.py",
            "src/backbones/convlstm.py",
            "LICENSE",
        ),
        paper="Panoptic Segmentation of Satellite Image Time Series with Convolutional Temporal Attention Networks",
        doi="10.1109/ICCV48922.2021.00483",
        input_kind="full_temporal",
    ),
}


def default_official_source_root() -> Path:
    configured = os.environ.get("ECOREGION_EXTERNAL_MODELS", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    project_root = Path(__file__).resolve().parents[1]
    preferred = project_root / "external" / "official_models"
    legacy = project_root / "third_party" / "official_baselines"
    # One-release compatibility for already fetched sources. New fetches and
    # documentation always use the clearer external/official_models path.
    if preferred.exists() or not legacy.exists():
        return preferred
    return legacy


def _source_root(value: str | Path | None) -> Path:
    if value is None or not str(value).strip():
        return default_official_source_root()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    return path.resolve()


def resolve_official_source(method: str, source_root: str | Path | None = None) -> tuple[Path, OfficialSourceSpec]:
    if method not in OFFICIAL_SOURCE_SPECS:
        raise ValueError(f"No official source specification for {method!r}.")
    spec = OFFICIAL_SOURCE_SPECS[method]
    path = _source_root(source_root) / spec.key
    marker_path = path / ".official-source.json"
    if not marker_path.exists():
        raise FileNotFoundError(
            f"Pinned official source for {method} is missing at {path}. "
            "Run `python scripts/fetch_official_baselines.py --methods "
            f"{spec.key}` first."
        )
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    actual_commit = str(marker.get("commit", "")).lower()
    if actual_commit != spec.commit.lower():
        raise RuntimeError(
            f"Official source revision mismatch for {method}: expected {spec.commit}, got {actual_commit or '<missing>'}."
        )
    missing = [relative for relative in spec.required_paths if not (path / relative).exists()]
    if missing:
        raise FileNotFoundError(f"Official source for {method} is incomplete; missing {missing} under {path}.")
    return path, spec


def official_source_metadata(method: str, source_root: str | Path | None = None) -> dict[str, str]:
    path, spec = resolve_official_source(method, source_root)
    return {
        "implementation": "author_official",
        "repository": spec.repository,
        "commit": spec.commit,
        "license": spec.license,
        "paper": spec.paper,
        "doi": spec.doi,
        "input_kind": spec.input_kind,
        "local_source": str(path),
    }


def _load_file_module(name: str, path: Path) -> types.ModuleType:
    existing = sys.modules.get(name)
    if existing is not None:
        existing_file = Path(str(getattr(existing, "__file__", ""))).resolve()
        if existing_file == path.resolve():
            return existing
        raise RuntimeError(f"Python module {name!r} is already loaded from {existing_file}, not {path}.")
    module_spec = importlib.util.spec_from_file_location(name, path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"Cannot create a module specification for {path}.")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    try:
        module_spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def _ensure_namespace(name: str, path: Path) -> types.ModuleType:
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        module.__package__ = name
        module.__path__ = [str(path)]  # type: ignore[attr-defined]
        sys.modules[name] = module
        return module
    namespace_paths = list(getattr(module, "__path__", []))
    if str(path) not in namespace_paths:
        namespace_paths.append(str(path))
        module.__path__ = namespace_paths  # type: ignore[attr-defined]
    return module


def _load_unetformer_class(source: Path) -> type[nn.Module]:
    module = _load_file_module(
        "ecoregion_author_unetformer",
        source / "geoseg" / "models" / "UNetFormer.py",
    )

    # GeoSeg used two-value reflect padding, which newer PyTorch releases no
    # longer accept for a 4-D tensor.  Four-value padding is mathematically
    # identical and is the only compatibility adjustment applied here.
    attention_class = getattr(module, "GlobalLocalAttention")

    def compatible_pad(self: nn.Module, x: Tensor, patch_size: int) -> Tensor:
        _batch, _channels, height, width = x.shape
        pad_width = (int(patch_size) - int(width) % int(patch_size)) % int(patch_size)
        pad_height = (int(patch_size) - int(height) % int(patch_size)) % int(patch_size)
        if pad_width:
            if pad_width >= width:
                raise ValueError(
                    f"UNetFormer window_size={patch_size} is too large for decoder width={width}; "
                    "increase the training patch size or reduce --unetformer-window-size."
                )
            x = F.pad(x, (0, pad_width, 0, 0), mode="reflect")
        if pad_height:
            if pad_height >= height:
                raise ValueError(
                    f"UNetFormer window_size={patch_size} is too large for decoder height={height}; "
                    "increase the training patch size or reduce --unetformer-window-size."
                )
            x = F.pad(x, (0, 0, 0, pad_height), mode="reflect")
        return x

    attention_class.pad = compatible_pad
    return getattr(module, "UNetFormer")


def _install_unetmamba_inference_scan_path(vmamba_module: Any) -> None:
    """Avoid retaining backward-only selective-scan state during inference.

    The pinned VMamba implementation routes evaluation through
    ``torch.autograd.Function.apply`` and its forward unconditionally saves the
    large CUDA scan workspace for backward.  Long sliding-window inference can
    therefore grow host-side autograd/CUDA bookkeeping even under
    ``no_grad`` on some PyTorch/extension builds.  Evaluation needs only the
    first result of the *same* author CUDA ``fwd`` kernel, so dispatch to that
    kernel directly whenever gradients are disabled.  Training continues to
    use the untouched autograd path and backward implementation.
    """
    scan_class = getattr(vmamba_module, "SelectiveScanCore", None)
    scan_cuda = getattr(vmamba_module, "selective_scan_cuda_core", None)
    if scan_class is None or scan_cuda is None or not hasattr(scan_cuda, "fwd"):
        raise RuntimeError(
            "UNetMamba VMamba SelectiveScanCore CUDA runtime is unavailable."
        )
    if bool(getattr(scan_class, "_ecoregion_inference_path_installed", False)):
        return

    original_apply = scan_class.apply

    def inference_safe_apply(
        u: Tensor,
        delta: Tensor,
        A: Tensor,
        B: Tensor,
        C: Tensor,
        D: Tensor | None = None,
        delta_bias: Tensor | None = None,
        delta_softplus: bool = False,
        nrows: int = 1,
        backnrows: int = 1,
        oflex: bool = True,
    ) -> Tensor:
        if torch.is_grad_enabled():
            return original_apply(
                u,
                delta,
                A,
                B,
                C,
                D,
                delta_bias,
                delta_softplus,
                nrows,
                backnrows,
                oflex,
            )
        # This is the exact call made by SelectiveScanCore.forward.  The second
        # returned tensor is a backward-only scan workspace; do not attach it
        # to an autograd context during inference.
        result = scan_cuda.fwd(
            u,
            delta,
            A,
            B,
            C,
            D,
            delta_bias,
            delta_softplus,
            1,
        )
        output = result[0]
        del result
        return output

    scan_class._ecoregion_original_apply = original_apply
    scan_class.apply = staticmethod(inference_safe_apply)
    scan_class._ecoregion_inference_path_installed = True


def _load_unetmamba_class(source: Path) -> type[nn.Module]:
    source_strings = (str(source), str(source / "unetmamba_model"))
    for value in reversed(source_strings):
        if value not in sys.path:
            sys.path.insert(0, value)
    try:
        module = importlib.import_module("unetmamba_model.models.UNetMamba")
    except Exception as exc:
        raise RuntimeError(
            "The official UNetMamba source was found but its runtime dependencies are unavailable. "
            "Install the author-recommended fvcore, causal-conv1d and mamba selective-scan CUDA extensions "
            "for the active PyTorch/CUDA build; no simplified fallback is used."
        ) from exc
    module_path = Path(str(getattr(module, "__file__", ""))).resolve()
    if source.resolve() not in module_path.parents:
        raise RuntimeError(f"UNetMamba resolved to unexpected module {module_path}; expected a file under {source}.")
    vmamba_module = importlib.import_module(
        "unetmamba_model.classification.models.vmamba"
    )
    _install_unetmamba_inference_scan_path(vmamba_module)
    return getattr(module, "UNetMamba")


def _load_vistaformer_class(source: Path) -> type[nn.Module]:
    package = source / "vistaformer"
    models_path = package / "models"
    _ensure_namespace("vistaformer", package)
    _ensure_namespace("vistaformer.models", models_path)
    _load_file_module("vistaformer.models.layers", models_path / "layers.py")
    _load_file_module("vistaformer.models.backbone", models_path / "backbone.py")
    _load_file_module("vistaformer.models.head", models_path / "head.py")
    module = _load_file_module("vistaformer.models.vistaformer", models_path / "vistaformer.py")
    return getattr(module, "VistaFormer")


def _load_tsvit_class(source: Path) -> type[nn.Module]:
    import models as project_models

    official_models = source / "models"
    namespace_paths = list(getattr(project_models, "__path__", []))
    if str(official_models) not in namespace_paths:
        namespace_paths.append(str(official_models))
        project_models.__path__ = namespace_paths  # type: ignore[attr-defined]
    tsvit_path = official_models / "TSViT"
    _ensure_namespace("models.TSViT", tsvit_path)
    # TSViTdense imports this one lightweight helper through the top-level
    # ``utils`` package.  Register the author's file explicitly so the import
    # cannot resolve to an unrelated local module.
    _load_file_module("utils.config_files_utils", source / "utils" / "config_files_utils.py")
    _load_file_module("models.TSViT.module", tsvit_path / "module.py")
    module = _load_file_module("models.TSViT.TSViTdense", tsvit_path / "TSViTdense.py")
    return getattr(module, "TSViT")


def _load_utae_class(source: Path) -> type[nn.Module]:
    """Load the author's U-TAE class without copying or rewriting its source."""
    package = source / "src"
    backbones = package / "backbones"
    # The author implementation uses absolute ``src.backbones`` imports.
    # Register exactly that pinned source tree so those imports cannot resolve
    # to a local reimplementation with the same class name.
    _ensure_namespace("src", package)
    _ensure_namespace("src.backbones", backbones)
    _load_file_module("src.backbones.convlstm", backbones / "convlstm.py")
    _load_file_module("src.backbones.ltae", backbones / "ltae.py")
    module = _load_file_module("src.backbones.utae", backbones / "utae.py")
    return getattr(module, "UTAE")


class OfficialStatic2DAdapter(nn.Module):
    """Learned project-feature projection followed by an unchanged official 2-D core."""

    def __init__(self, core: nn.Module, in_channels: int, metadata: dict[str, str]) -> None:
        super().__init__()
        self.input_adapter = nn.Conv2d(int(in_channels), 3, kernel_size=1, bias=False)
        self.core = core
        self.official_source_metadata = dict(metadata)
        self.auxiliary_logits: Tensor | None = None

    def forward(self, x: Tensor) -> Tensor:
        output_size = x.shape[-2:]
        output: Any = self.core(self.input_adapter(x))
        if isinstance(output, (tuple, list)):
            auxiliary = output[1] if len(output) > 1 else None
            self.auxiliary_logits = auxiliary if isinstance(auxiliary, Tensor) else None
            output = output[0]
        else:
            self.auxiliary_logits = None
        if not isinstance(output, Tensor) or output.dim() != 4:
            raise RuntimeError(f"Official 2-D model returned unsupported output type/shape: {type(output).__name__}.")
        if output.shape[-2:] != output_size:
            output = F.interpolate(output, size=output_size, mode="bilinear", align_corners=False)
        if self.auxiliary_logits is not None and self.auxiliary_logits.shape[-2:] != output_size:
            self.auxiliary_logits = F.interpolate(
                self.auxiliary_logits,
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )
        return output


class OfficialVistaFormerAdapter(nn.Module):
    def __init__(self, core: nn.Module, input_size: int, metadata: dict[str, str]) -> None:
        super().__init__()
        self.core = core
        self.input_size = int(input_size)
        self.official_source_metadata = dict(metadata)

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() != 5:
            raise ValueError(f"VistaFormer expects [B,T,C,H,W], got {tuple(x.shape)}.")
        output_size = x.shape[-2:]
        if output_size != (self.input_size, self.input_size):
            batch, steps, channels, _height, _width = x.shape
            x = F.interpolate(
                x.reshape(batch * steps, channels, *output_size),
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
            ).reshape(batch, steps, channels, self.input_size, self.input_size)
        output = self.core(x)
        if output.shape[-2:] != output_size:
            output = F.interpolate(output, size=output_size, mode="bilinear", align_corners=False)
        return output


class OfficialTSViTAdapter(nn.Module):
    def __init__(self, core: nn.Module, input_size: int, metadata: dict[str, str]) -> None:
        super().__init__()
        self.core = core
        self.input_size = int(input_size)
        self.official_source_metadata = dict(metadata)

    @staticmethod
    def _day_of_year_channel(x: Tensor) -> Tensor:
        batch, steps, _channels, height, width = x.shape
        month = torch.arange(steps, device=x.device, dtype=x.dtype).remainder(12)
        # Mid-month acquisition time in the [0, 1] convention used by the
        # author's TSViT lookup implementation.
        normalized_doy = ((month + 0.5) / 12.0).view(1, steps, 1, 1, 1)
        return normalized_doy.expand(batch, steps, 1, height, width)

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() != 5:
            raise ValueError(f"TSViT expects [B,T,C,H,W], got {tuple(x.shape)}.")
        output_size = x.shape[-2:]
        if output_size != (self.input_size, self.input_size):
            batch, steps, channels, _height, _width = x.shape
            x = F.interpolate(
                x.reshape(batch * steps, channels, *output_size),
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
            ).reshape(batch, steps, channels, self.input_size, self.input_size)
        x = torch.cat([x, self._day_of_year_channel(x)], dim=2)
        output = self.core(x.permute(0, 1, 3, 4, 2).contiguous())
        if output.shape[-2:] != output_size:
            output = F.interpolate(output, size=output_size, mode="bilinear", align_corners=False)
        return output


class OfficialUTAEAdapter(nn.Module):
    """Timestamp adapter around the unchanged author U-TAE core."""

    def __init__(self, core: nn.Module, input_size: int, metadata: dict[str, str]) -> None:
        super().__init__()
        self.core = core
        self.input_size = int(input_size)
        self.official_source_metadata = dict(metadata)

    @staticmethod
    def _monthly_positions(x: Tensor) -> Tensor:
        batch, steps = x.shape[:2]
        # U-TAE's positional encoder consumes acquisition-day coordinates.
        # Each EcoRegion sample concatenates the selected years into ordered
        # monthly composites; use deterministic mid-month positions inside
        # each year. This preserves the same seasonal coordinate contract for
        # the 2018-2023 training stack and the one-year validation/test stacks.
        month = torch.arange(steps, device=x.device).remainder(12)
        positions = ((month + 0.5) * (365.2425 / 12.0)).round()
        return positions.long().unsqueeze(0).expand(batch, steps)

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() != 5:
            raise ValueError(f"U-TAE expects [B,T,C,H,W], got {tuple(x.shape)}.")
        output_size = x.shape[-2:]
        if output_size != (self.input_size, self.input_size):
            batch, steps, channels, _height, _width = x.shape
            x = F.interpolate(
                x.reshape(batch * steps, channels, *output_size),
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
            ).reshape(batch, steps, channels, self.input_size, self.input_size)
        output = self.core(x, batch_positions=self._monthly_positions(x))
        if not isinstance(output, Tensor) or output.dim() != 4:
            raise RuntimeError(f"Official U-TAE returned unsupported output type/shape: {type(output).__name__}.")
        if output.shape[-2:] != output_size:
            output = F.interpolate(output, size=output_size, mode="bilinear", align_corners=False)
        return output


def _adapt_utae_binary_logit_head(core: nn.Module) -> None:
    """Remove only the author head's final ReLU for binary BCE logits.

    U-TAE's generic ``ConvBlock`` defaults to ``last_relu=True`` because the
    original PASTIS configuration emits multi-class feature maps.  A
    single-channel BCE head must instead produce unconstrained logits; keeping
    the final ReLU would make every probability at least 0.5.  The rest of the
    author architecture and head weights remain unchanged.
    """
    output_block = getattr(core, "out_conv", None)
    conv_layer = getattr(output_block, "conv", None)
    sequence = getattr(conv_layer, "conv", None)
    if not isinstance(sequence, nn.Sequential) or not sequence:
        raise RuntimeError("Official U-TAE output head does not expose the expected ConvBlock sequence.")
    if not isinstance(sequence[-1], nn.ReLU):
        raise RuntimeError(
            "Official U-TAE output head no longer ends in ReLU; review the pinned author source before adapting it."
        )
    sequence[-1] = nn.Identity()


def build_official_baseline(
    method: str,
    *,
    in_channels: int,
    input_size: int,
    source_root: str | Path | None = None,
    pretrained: bool = False,
    unetformer_window_size: int = 8,
    tsvit_patch_size: int = 4,
) -> nn.Module:
    """Build one author-released model with the project-specific input adapter."""
    source, _spec = resolve_official_source(method, source_root)
    metadata = official_source_metadata(method, source_root)
    metadata["pretrained"] = str(bool(pretrained)).lower()

    if method == "unetformer_full":
        # GeoSeg UNetFormer uses a ResNet-18 encoder with four spatial
        # reductions.  At 32x32 (or smaller) the deepest feature map is 1x1,
        # but GlobalLocalAttention applies directional reflection padding
        # there, which is undefined.  Detect this at construction time so a
        # patch-size configuration error cannot surface only after training
        # has started.
        if int(input_size) <= 32:
            raise ValueError(
                "UNetFormer requires input_size > 32: inputs of 32 px or smaller collapse its deepest "
                "decoder feature map to 1x1, which is incompatible with the official reflection-padding "
                "attention. Set training.patch_size / --train-patch-size to at least 64."
            )
        metadata["official_config_basis"] = "GeoSeg UNetFormer ResNet18 constructor"
        metadata["task_adaptation"] = "shared learned statistics-to-RGB 1x1 input projection; one output class"
        metadata["window_size"] = str(int(unetformer_window_size))
        model_class = _load_unetformer_class(source)
        core = model_class(
            decode_channels=64,
            dropout=0.1,
            backbone_name="swsl_resnet18",
            pretrained=bool(pretrained),
            window_size=int(unetformer_window_size),
            num_classes=1,
        )
        return OfficialStatic2DAdapter(core, in_channels, metadata)

    if method == "unetmamba_full":
        if pretrained:
            raise ValueError(
                "UNetMamba pretrained mode requires an explicit author backbone checkpoint and is intentionally "
                "not enabled in the scratch-trained main table."
            )
        model_class = _load_unetmamba_class(source)
        metadata["official_config_basis"] = "UNetMamba author UNetMamba/rest_lite constructor"
        metadata["task_adaptation"] = "shared learned statistics-to-RGB 1x1 input projection; one output class"
        metadata["inference_runtime"] = (
            "same official SelectiveScanCore CUDA forward kernel without "
            "backward-workspace retention when gradients are disabled"
        )
        core = model_class(pretrained=False, backbone_path=None, num_classes=1)
        return OfficialStatic2DAdapter(core, in_channels, metadata)

    if method == "vistaformer_full":
        if pretrained:
            raise ValueError("The VistaFormer author repository does not publish pretrained weights.")
        model_class = _load_vistaformer_class(source)
        metadata["official_config_basis"] = "configs/pastis/vistaformer_fold1.yaml"
        metadata["task_adaptation"] = (
            "input channels/classes/image size follow EcoRegion; the author PASTIS backbone/head recipe is "
            "retained and its trilinear head maps runtime sequence lengths to the configured 60/30/15 scales"
        )
        core = model_class(
            in_channels=int(in_channels),
            input_dim=int(input_size),
            num_classes=1,
            depths=[2, 2, 2],
            embed_dims=[32, 64, 128],
            seq_lens=[60, 30, 15],
            patch_sizes=[[1, 2, 2], 2, 2],
            strides=[[1, 2, 2], 2, 2],
            num_heads=[2, 4, 8],
            mlp_mult=4,
            gate=True,
            activation="gelu",
            use_squeeze=False,
            head_conv_dim=64,
            head_upsample_type="trilinear",
            head_temporal_agg_type="conv",
            head_norm_type="batch",
            dropout=0.175,
            drop_path=0.175,
        )
        return OfficialVistaFormerAdapter(core, input_size, metadata)

    if method == "tsvit_full":
        if pretrained:
            raise ValueError("The TSViT author repository does not publish a project-compatible pretrained checkpoint.")
        patch_size = int(tsvit_patch_size)
        if patch_size <= 0 or int(input_size) % patch_size != 0:
            raise ValueError(
                f"TSViT patch size {patch_size} must divide the model input size {input_size}."
            )
        model_class = _load_tsvit_class(source)
        metadata["official_config_basis"] = "configs/PASTIS24/TSViT_fold1.yaml"
        metadata["task_adaptation"] = (
            "input channels/classes/image resolution follow EcoRegion; ordered monthly composites use synthetic "
            "mid-month day-of-year coordinates repeated annually; the official TSViT core is unchanged and accepts runtime T"
        )
        config = {
            "img_res": int(input_size),
            "patch_size": patch_size,
            "num_classes": 1,
            "max_seq_len": 60,
            "dim": 128,
            "temporal_depth": 4,
            "spatial_depth": 4,
            "heads": 4,
            "dim_head": 32,
            "dropout": 0.0,
            "emb_dropout": 0.0,
            "pool": "cls",
            "scale_dim": 4,
            # The official implementation reserves its last channel for the
            # acquisition-time coordinate appended by OfficialTSViTAdapter.
            "num_channels": int(in_channels) + 1,
        }
        core = model_class(config)
        return OfficialTSViTAdapter(core, input_size, metadata)

    if method == "utae_full":
        if pretrained:
            raise ValueError(
                "The published U-TAE checkpoint is trained for PASTIS Sentinel-2 crop classes and is not "
                "input/output compatible with the LC-free EcoRegion probability task. Use scratch training "
                "for the main comparison; transfer learning must be reported as a separate experiment."
            )
        if int(input_size) < 16:
            raise ValueError(
                "U-TAE requires input_size >= 16 for its four-stage reflect-padded encoder."
            )
        model_class = _load_utae_class(source)
        metadata["official_config_basis"] = "author UTAE constructor and PASTIS semantic-segmentation recipe"
        metadata["task_adaptation"] = (
            "input channels and one output probability logit follow EcoRegion; deterministic seasonal mid-month "
            "positions are supplied; only the generic head's final ReLU is disabled so binary BCE receives "
            "unconstrained logits"
        )
        core = model_class(
            input_dim=int(in_channels),
            encoder_widths=[64, 64, 64, 128],
            decoder_widths=[32, 32, 64, 128],
            out_conv=[32, 1],
            str_conv_k=4,
            str_conv_s=2,
            str_conv_p=1,
            agg_mode="att_group",
            encoder_norm="group",
            n_head=16,
            d_model=256,
            d_k=4,
            encoder=False,
            return_maps=False,
            pad_value=0,
            padding_mode="reflect",
        )
        _adapt_utae_binary_logit_head(core)
        return OfficialUTAEAdapter(core, input_size, metadata)

    raise ValueError(f"Unsupported official baseline {method!r}.")


__all__ = [
    "OFFICIAL_SOURCE_SPECS",
    "OfficialSourceSpec",
    "build_official_baseline",
    "default_official_source_root",
    "official_source_metadata",
    "resolve_official_source",
]
