"""Dynamic parameter widget factory."""
from __future__ import annotations

from typing import Any, Callable

from qtpy.QtWidgets import (
    QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QLineEdit, QSpinBox, QWidget,
)

from ._ops import OpDef, ParamSpec


def build_param_row(
    spec: ParamSpec,
    on_change: Callable | None = None,
) -> tuple[QLabel, QWidget]:
    """Return (label_widget, input_widget) for a ParamSpec."""
    label = QLabel(spec.label + ":")
    label.setFixedWidth(120)

    if spec.kind == "int":
        widget = QSpinBox()
        widget.setRange(int(spec.minimum), int(spec.maximum))
        widget.setSingleStep(int(spec.step))
        widget.setValue(int(spec.default))
        if on_change:
            widget.valueChanged.connect(on_change)

    elif spec.kind == "float":
        widget = QDoubleSpinBox()
        widget.setRange(float(spec.minimum), float(spec.maximum))
        widget.setSingleStep(float(spec.step))
        widget.setDecimals(spec.decimals)
        widget.setValue(float(spec.default))
        if on_change:
            widget.valueChanged.connect(on_change)

    elif spec.kind == "choice":
        widget = QComboBox()
        widget.addItems(spec.choices)
        if str(spec.default) in spec.choices:
            widget.setCurrentText(str(spec.default))
        if on_change:
            widget.currentTextChanged.connect(on_change)

    elif spec.kind == "text":
        widget = QLineEdit()
        widget.setPlaceholderText(spec.label)
        widget.setText(str(spec.default))
        if on_change:
            widget.textChanged.connect(on_change)

    else:
        widget = QLineEdit(str(spec.default))
        if on_change:
            widget.textChanged.connect(on_change)

    return label, widget


def read_param_value(spec: ParamSpec, widget: QWidget) -> Any:
    if spec.kind == "int":
        return widget.value()
    if spec.kind == "float":
        return widget.value()
    if spec.kind == "choice":
        return widget.currentText()
    if spec.kind == "text":
        return widget.text()
    return None


def read_params(op: OpDef, widgets: dict[str, QWidget]) -> dict[str, Any]:
    return {spec.name: read_param_value(spec, widgets[spec.name]) for spec in op.params}
