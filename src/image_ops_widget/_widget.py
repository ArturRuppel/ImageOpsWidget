"""Main ImageOpsWidget napari dock widget."""
import numpy as np
import napari
from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import (
    QComboBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from napari.qt.threading import thread_worker

from ._ops import GROUPS, OPS, OpDef, apply_op_with_progress
from ._params import build_param_row, read_params
from ._warning import warn_mutation, warn_shape_change


# ── Axes widget ────────────────────────────────────────────────────────────

class AxesWidget(QWidget):
    """
    Displays the active array's shape as a row of toggle buttons.
    Highlighted (checked) axes are treated as spatial and processed together.
    Unchecked axes are iterated over frame-by-frame.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._shape: tuple[int, ...] = ()
        self._spatial: set[int] = set()
        self._btns: list[QToolButton] = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)

        self._shape_label = QLabel("—")
        self._shape_label.setStyleSheet("color: #888; font-size: 8pt;")
        lay.addWidget(self._shape_label)

        self._btn_row = QHBoxLayout()
        self._btn_row.setSpacing(4)
        self._btn_row.setAlignment(Qt.AlignLeft)
        lay.addLayout(self._btn_row)

    # ── public ──────────────────────────────────────────────────────────

    @property
    def spatial_axes(self) -> list[int]:
        return sorted(self._spatial)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    def set_shape(self, shape: tuple[int, ...], n_spatial: int = 2) -> None:
        self._shape = shape
        for btn in self._btns:
            self._btn_row.removeWidget(btn)
            btn.deleteLater()
        self._btns.clear()

        if not shape:
            self._shape_label.setText("—")
            self._spatial.clear()
            return

        self._shape_label.setText(f"shape {shape}")
        self._spatial = set(range(max(0, len(shape) - n_spatial), len(shape)))

        labels = _infer_axis_labels(shape)
        for i, (lbl, sz) in enumerate(zip(labels, shape)):
            btn = QToolButton()
            btn.setText(f"{lbl}\n{sz}")
            btn.setCheckable(True)
            btn.setChecked(i in self._spatial)
            btn.setFixedSize(46, 40)
            btn.setStyleSheet(
                "QToolButton { border: 1px solid #555; border-radius: 4px; font-size: 8pt; }"
                "QToolButton:checked { background: #3a6ea5; color: white; border-color: #5588c8; }"
            )
            btn.toggled.connect(lambda checked, idx=i: self._toggle(idx, checked))
            self._btn_row.addWidget(btn)
            self._btns.append(btn)

    # ── internal ─────────────────────────────────────────────────────────

    def _toggle(self, idx: int, checked: bool) -> None:
        if checked:
            self._spatial.add(idx)
        else:
            self._spatial.discard(idx)


def _infer_axis_labels(shape: tuple[int, ...]) -> list[str]:
    n = len(shape)
    if n == 2:
        return ["Y", "X"]
    if n == 3:
        return ["T", "Y", "X"]
    if n == 4:
        return ["T", "Z", "Y", "X"]
    if n == 5:
        return ["T", "C", "Z", "Y", "X"]
    return [str(i) for i in range(n)]


# ── Frame selector ─────────────────────────────────────────────────────────

class FrameSelectorWidget(QWidget):
    """Spinboxes to pick a single slice for preview (one per non-spatial axis)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self._info = QLabel("preview frame:")
        lay.addWidget(self._info)
        self._spins: dict[int, QSpinBox] = {}
        self._lay = lay

    def set_axes(
        self,
        shape: tuple[int, ...],
        spatial: list[int],
        current_step: tuple[int, ...] | None = None,
    ) -> None:
        for spin in self._spins.values():
            self._lay.removeWidget(spin)
            spin.deleteLater()
        self._spins.clear()
        # Also remove old axis labels
        while self._lay.count() > 1:
            item = self._lay.takeAt(1)
            if item.widget():
                item.widget().deleteLater()

        non_spatial = [i for i in range(len(shape)) if i not in spatial]
        if not non_spatial:
            self._info.setText("(fully spatial — no frame selection)")
            return

        labels = _infer_axis_labels(shape)
        self._info.setText("preview frame:")
        for ax in non_spatial:
            lbl = QLabel(f"{labels[ax]}:")
            lbl.setFixedWidth(18)
            self._lay.addWidget(lbl)
            spin = QSpinBox()
            spin.setRange(0, shape[ax] - 1)
            spin.setFixedWidth(52)
            if current_step is not None and ax < len(current_step):
                spin.setValue(int(np.clip(current_step[ax], 0, shape[ax] - 1)))
            self._lay.addWidget(spin)
            self._spins[ax] = spin

    def get_slice(self, ndim: int, spatial: list[int]) -> tuple:
        slc: list = [slice(None)] * ndim
        for ax, spin in self._spins.items():
            slc[ax] = spin.value()
        return tuple(slc)


# ── Main widget ────────────────────────────────────────────────────────────

class ImageOpsWidget(QWidget):
    """
    General-purpose image operations widget for napari.

    Applies operations (morphology, filters, thresholding, contrast, geometry)
    to the currently selected Image or Labels layer.

    - Preview: applies to one frame and shows result in a scratch layer.
    - Apply to Stack: iterates over non-spatial axes and mutates the layer in-place.
    """

    def __init__(self, viewer: napari.Viewer) -> None:
        super().__init__()
        self.viewer = viewer
        self._preview_layer = None
        self._worker = None
        self._param_widgets: dict[str, QWidget] = {}

        self._debounce = QTimer()
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(350)
        self._debounce.timeout.connect(self._run_preview)

        self._build_ui()

        viewer.layers.selection.events.changed.connect(self._on_selection_changed)
        viewer.dims.events.current_step.connect(self._on_dims_step_changed)
        self._on_selection_changed()

    # ── UI construction ────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(6)
        root.setContentsMargins(6, 6, 6, 6)

        # Active layer info strip
        self._layer_label = QLabel("No compatible layer selected")
        self._layer_label.setStyleSheet("color: #888; font-size: 8pt;")
        self._layer_label.setWordWrap(True)
        root.addWidget(self._layer_label)

        # ── Operation selectors ─────────────────────────────────────────
        grp_row = QHBoxLayout()
        grp_row.addWidget(QLabel("Group:"))
        self._group_combo = QComboBox()
        self._group_combo.addItems(GROUPS)
        self._group_combo.currentTextChanged.connect(self._on_group_changed)
        grp_row.addWidget(self._group_combo, 1)
        root.addLayout(grp_row)

        op_row = QHBoxLayout()
        op_row.addWidget(QLabel("Operation:"))
        self._op_combo = QComboBox()
        self._op_combo.currentIndexChanged.connect(self._on_op_changed)
        op_row.addWidget(self._op_combo, 1)
        root.addLayout(op_row)

        # ── Parameter area ──────────────────────────────────────────────
        self._param_frame = QFrame()
        self._param_frame.setFrameShape(QFrame.StyledPanel)
        self._param_frame.setMinimumHeight(32)
        self._param_layout = QVBoxLayout(self._param_frame)
        self._param_layout.setSpacing(4)
        self._param_layout.setContentsMargins(6, 6, 6, 6)
        root.addWidget(self._param_frame)

        # ── Axes configuration ──────────────────────────────────────────
        axes_box = QGroupBox("Spatial axes  (highlighted = processed together)")
        axes_inner = QVBoxLayout(axes_box)
        axes_inner.setSpacing(4)
        self._axes_widget = AxesWidget()
        axes_inner.addWidget(self._axes_widget)
        self._frame_selector = FrameSelectorWidget()
        axes_inner.addWidget(self._frame_selector)
        root.addWidget(axes_box)

        # ── Buttons ─────────────────────────────────────────────────────
        btn_row = QHBoxLayout()
        self._preview_btn = QPushButton("Preview")
        self._preview_btn.setToolTip("Apply to the selected frame and show result in a scratch layer")
        self._preview_btn.clicked.connect(self._on_preview_clicked)
        btn_row.addWidget(self._preview_btn)

        self._apply_btn = QPushButton("Apply to Stack")
        self._apply_btn.setToolTip("Apply to the full array and overwrite the active layer in place")
        self._apply_btn.clicked.connect(self._on_apply_clicked)
        btn_row.addWidget(self._apply_btn)

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self._on_cancel)
        btn_row.addWidget(self._cancel_btn)
        root.addLayout(btn_row)

        self._progress = QProgressBar()
        self._progress.setVisible(False)
        root.addWidget(self._progress)

        self._status = QLabel("")
        self._status.setWordWrap(True)
        self._status.setStyleSheet("font-size: 8pt; color: #aaa;")
        root.addWidget(self._status)

        root.addStretch(1)

        # Populate initial op list
        self._on_group_changed(self._group_combo.currentText())

    # ── Layer selection ────────────────────────────────────────────────────

    def _on_selection_changed(self, *_) -> None:
        layer = self._active_layer()
        if layer is None:
            self._layer_label.setText("No Image or Labels layer selected")
            self._axes_widget.set_shape(())
            return

        import napari.layers
        kind = "Image" if isinstance(layer, napari.layers.Image) else "Labels"
        shape = np.asarray(layer.data).shape
        self._layer_label.setText(f"{kind}: '{layer.name}'   {shape}   {layer.data.dtype}")

        self._axes_widget.set_shape(shape)
        self._frame_selector.set_axes(
            shape,
            self._axes_widget.spatial_axes,
            current_step=tuple(self.viewer.dims.current_step),
        )
        # Refresh op list — some ops are image-only
        self._on_group_changed(self._group_combo.currentText())

    def _on_dims_step_changed(self, *_) -> None:
        step = tuple(self.viewer.dims.current_step)
        for ax, spin in self._frame_selector._spins.items():
            if ax < len(step):
                spin.blockSignals(True)
                spin.setValue(int(np.clip(step[ax], spin.minimum(), spin.maximum())))
                spin.blockSignals(False)

    def _active_layer(self):
        import napari.layers
        sel = list(self.viewer.layers.selection)
        if not sel:
            return None
        layer = sel[0]
        return layer if isinstance(layer, (napari.layers.Image, napari.layers.Labels)) else None

    def _is_labels(self) -> bool:
        import napari.layers
        layer = self._active_layer()
        return isinstance(layer, napari.layers.Labels)

    # ── Operation selection ────────────────────────────────────────────────

    def _on_group_changed(self, group: str) -> None:
        layer_kind = "labels" if self._is_labels() else "image"
        self._op_combo.blockSignals(True)
        self._op_combo.clear()
        for key, op in OPS.items():
            if op.group != group:
                continue
            if op.layer_kind not in ("both", layer_kind):
                continue
            self._op_combo.addItem(op.name, key)
        self._op_combo.blockSignals(False)
        if self._op_combo.count():
            self._on_op_changed()

    def _on_op_changed(self, *_) -> None:
        op = self._current_op()
        if op:
            self._rebuild_params(op)
            self._debounce.start()

    def _current_op(self) -> OpDef | None:
        key = self._op_combo.currentData()
        return OPS.get(key) if key else None

    # ── Parameter area ─────────────────────────────────────────────────────

    def _rebuild_params(self, op: OpDef) -> None:
        while self._param_layout.count():
            item = self._param_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
            elif item.layout():
                # clear sublayout
                sub = item.layout()
                while sub.count():
                    w = sub.takeAt(0)
                    if w.widget():
                        w.widget().deleteLater()
        self._param_widgets.clear()

        if not op.params:
            lbl = QLabel("(no parameters)")
            lbl.setStyleSheet("color: #666; font-style: italic;")
            self._param_layout.addWidget(lbl)
            return

        for spec in op.params:
            row = QHBoxLayout()
            label, widget = build_param_row(spec, on_change=self._on_param_changed)
            row.addWidget(label)
            row.addWidget(widget, 1)
            self._param_layout.addLayout(row)
            self._param_widgets[spec.name] = widget

    def _on_param_changed(self, *_) -> None:
        self._debounce.start()

    def _collect_params(self) -> dict:
        op = self._current_op()
        return read_params(op, self._param_widgets) if op else {}

    # ── Preview ────────────────────────────────────────────────────────────

    def _on_preview_clicked(self) -> None:
        self._debounce.stop()
        self._run_preview()

    def _run_preview(self) -> None:
        layer = self._active_layer()
        op = self._current_op()
        if layer is None or op is None:
            return

        data = np.asarray(layer.data)
        params = self._collect_params()
        spatial = self._axes_widget.spatial_axes
        slc = self._frame_selector.get_slice(data.ndim, spatial)

        self._preview_btn.setEnabled(False)
        self._set_status("Computing preview…")

        # For full_array ops we run the whole thing but only show the selected slice
        input_arr = data if op.full_array else data[slc]

        @thread_worker(connect={
            "returned": self._on_preview_done,
            "errored":  self._on_preview_error,
        })
        def _work():
            result = op.fn(input_arr, **params)
            if op.full_array and not op.shape_changes:
                return result[slc]
            return result

        _work()

    def _on_preview_done(self, result: np.ndarray) -> None:
        self._preview_btn.setEnabled(True)
        layer = self._active_layer()
        name = f"[preview] {layer.name if layer else 'result'}"

        # Try to update existing preview layer
        if self._preview_layer is not None and self._preview_layer in self.viewer.layers:
            try:
                self._preview_layer.data = result
                self._preview_layer.refresh()
                self._set_status("Preview updated.")
                return
            except Exception:
                pass  # shape changed — fall through to create new layer

        import napari.layers
        if isinstance(layer, napari.layers.Labels):
            self._preview_layer = self.viewer.add_labels(
                np.asarray(result, dtype=np.int32), name=name
            )
        else:
            self._preview_layer = self.viewer.add_image(result, name=name)
        self._set_status("Preview added as new layer.")

    def _on_preview_error(self, exc: Exception) -> None:
        self._preview_btn.setEnabled(True)
        self._set_status(f"Preview error: {exc}")

    # ── Apply ──────────────────────────────────────────────────────────────

    def _on_apply_clicked(self) -> None:
        layer = self._active_layer()
        op = self._current_op()
        if layer is None or op is None:
            self._set_status("Select a layer and an operation first.")
            return

        if not warn_mutation(self):
            return
        if op.shape_changes and not warn_shape_change(self):
            return

        data = np.asarray(layer.data)
        params = self._collect_params()
        spatial = self._axes_widget.spatial_axes

        self._apply_btn.setEnabled(False)
        self._cancel_btn.setEnabled(True)
        self._progress.setRange(0, 0)
        self._progress.setVisible(True)
        self._set_status("Applying…")

        @thread_worker(connect={
            "yielded":   self._on_apply_progress,
            "returned":  lambda r: self._on_apply_done(r, layer),
            "errored":   self._on_apply_error,
        })
        def _work():
            # Exhaust the progress generator, forwarding each tick via yield,
            # then return the result via StopIteration.value → 'returned' signal.
            gen = apply_op_with_progress(op.key, data, spatial, **params)
            result = None
            try:
                while True:
                    yield next(gen)
            except StopIteration as exc:
                result = exc.value
            return result

        self._worker = _work()
        self._worker.aborted.connect(self._on_apply_cancelled)

    def _on_apply_progress(self, u: tuple) -> None:
        done, total, _ = u
        self._progress.setRange(0, max(total, 1))
        self._progress.setValue(done)
        self._set_status(f"Processing… {done}/{total}")

    def _on_apply_done(self, result: np.ndarray, layer) -> None:
        self._apply_btn.setEnabled(True)
        self._cancel_btn.setEnabled(False)
        self._progress.setVisible(False)
        try:
            layer.data = result
            layer.refresh()
            new_shape = np.asarray(result).shape
            self._axes_widget.set_shape(new_shape)
            self._frame_selector.set_axes(new_shape, self._axes_widget.spatial_axes)
            self._layer_label.setText(
                f"'{layer.name}'   {new_shape}   {result.dtype}"
            )
            self._set_status("Done — layer updated in place.")
        except Exception as e:
            self._set_status(f"Error writing result back to layer: {e}")

    def _on_apply_error(self, exc: Exception) -> None:
        self._apply_btn.setEnabled(True)
        self._cancel_btn.setEnabled(False)
        self._progress.setVisible(False)
        self._set_status(f"Error: {exc}")

    def _on_cancel(self) -> None:
        if self._worker is not None:
            self._worker.quit()

    def _on_apply_cancelled(self) -> None:
        self._apply_btn.setEnabled(True)
        self._cancel_btn.setEnabled(False)
        self._progress.setVisible(False)
        self._set_status("Cancelled.")

    # ── Helpers ────────────────────────────────────────────────────────────

    def _set_status(self, msg: str) -> None:
        self._status.setText(msg)

