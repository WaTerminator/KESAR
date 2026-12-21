"""Parameter-only EMA for evaluation, separate from student and teacher state."""

from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from math import isfinite
from typing import Literal, TypedDict

import torch
from torch import Tensor, nn

from kesar.artifacts.serialization import number, object_list, object_mapping, text_value


class ParameterAveraging(StrEnum):
    NONE = "none"
    SUBMITTED = "submitted_parameter_ema_v1"


class ParameterAverageState(TypedDict):
    schema: Literal[1]
    decay: float
    updates: int
    names: list[str]
    shadow: list[Tensor]


class ParameterEMA:
    """Match torch-ema 0.3's default update-count correction and arithmetic.

    Buffers, including running BatchNorm statistics, remain the student's.
    Callers must restore student parameters before refreshing a pseudo teacher.
    """

    def __init__(self, model: nn.Module, decay: float) -> None:
        if not isfinite(decay) or not 0 <= decay <= 1:
            raise ValueError(f"EMA decay must lie in [0, 1]: {decay}")
        named = tuple(model.named_parameters())
        if not named:
            raise ValueError("Parameter EMA requires a nonempty model")
        self.decay = decay
        self.updates = 0
        self.names = tuple(name for name, _ in named)
        self.shadow = tuple(parameter.detach().clone() for _, parameter in named)
        self.active = False

    def _parameters(self, model: nn.Module) -> tuple[nn.Parameter, ...]:
        named = tuple(model.named_parameters())
        if tuple(name for name, _ in named) != self.names:
            raise ValueError("EMA parameter names/order differ from the model")
        parameters = tuple(parameter for _, parameter in named)
        if any(
            (parameter.shape, parameter.dtype, parameter.device)
            != (shadow.shape, shadow.dtype, shadow.device)
            for parameter, shadow in zip(parameters, self.shadow)
        ):
            raise ValueError("EMA parameter shape, dtype or device differs from the model")
        return parameters

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        if self.active:
            raise RuntimeError("Cannot update EMA while averaged evaluation parameters are active")
        parameters = self._parameters(model)
        self.updates += 1
        coefficient = 1 - min(self.decay, (1 + self.updates) / (10 + self.updates))
        for shadow, parameter in zip(self.shadow, parameters):
            difference = shadow - parameter
            difference.mul_(coefficient)
            shadow.sub_(difference)

    @contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        if self.active:
            raise RuntimeError("Nested EMA parameter substitution is not allowed")
        parameters = self._parameters(model)
        stored = tuple(parameter.detach().clone() for parameter in parameters)
        self.active = True
        try:
            with torch.no_grad():
                for parameter, shadow in zip(parameters, self.shadow):
                    parameter.copy_(shadow)
            yield
        finally:
            with torch.no_grad():
                for parameter, student in zip(parameters, stored):
                    parameter.copy_(student)
            self.active = False

    def inference_state(self, model: nn.Module) -> dict[str, Tensor]:
        self._parameters(model)
        averaged = dict(zip(self.names, self.shadow))
        return {
            name: averaged.get(name, value).detach().cpu().clone()
            for name, value in model.state_dict().items()
        }

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        """Select averaged parameters for downstream inference after training ends."""
        if self.active:
            raise RuntimeError("Cannot permanently select EMA during temporary evaluation")
        for parameter, shadow in zip(self._parameters(model), self.shadow):
            parameter.copy_(shadow)

    def state_dict(self) -> ParameterAverageState:
        if self.active:
            raise RuntimeError("Save EMA training state after restoring student parameters")
        return {
            "schema": 1,
            "decay": self.decay,
            "updates": self.updates,
            "names": list(self.names),
            "shadow": [value.detach().cpu().clone() for value in self.shadow],
        }

    def load_state_dict(self, value: object) -> None:
        if self.active:
            raise RuntimeError("Cannot restore EMA during averaged evaluation")
        record = object_mapping(value, "EMA state")
        if record.keys() != {"schema", "decay", "updates", "names", "shadow"}:
            raise ValueError("EMA state fields differ from the checkpoint schema")
        names = tuple(
            text_value(name, "parameter name") for name in object_list(record["names"], "names")
        )
        if (
            record["schema"] != 1
            or number(record["decay"], "decay") != self.decay
            or names != self.names
        ):
            raise ValueError("EMA schema, decay or parameter names differ")
        updates = record["updates"]
        if type(updates) is not int or updates < 0:
            raise ValueError("EMA update count must be a nonnegative integer")
        values = object_list(record["shadow"], "shadow parameters")
        if len(values) != len(self.shadow):
            raise ValueError("EMA shadow parameter count differs")
        restored: list[Tensor] = []
        for name, saved, expected in zip(self.names, values, self.shadow):
            if (
                not isinstance(saved, Tensor)
                or saved.shape != expected.shape
                or saved.dtype != expected.dtype
            ):
                raise ValueError(f"EMA tensor shape/dtype differs: {name}")
            if not torch.isfinite(saved).all():
                raise ValueError(f"Nonfinite EMA tensor: {name}")
            restored.append(saved.detach().to(expected.device).clone())
        self.shadow = tuple(restored)
        self.updates = updates
