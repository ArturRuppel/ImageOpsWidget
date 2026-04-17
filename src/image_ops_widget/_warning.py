"""In-place mutation warning dialogs with persistent 'don't show again' state."""
from __future__ import annotations

from qtpy.QtCore import QSettings
from qtpy.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QLabel, QVBoxLayout

_SETTINGS = QSettings("ImageOpsWidget", "ImageOpsWidget")

_KEY_MUTATION = "suppress_mutation_warning"
_KEY_SHAPE    = "suppress_shape_warning"


def _suppressed(key: str) -> bool:
    return _SETTINGS.value(key, False, type=bool)


def _show(parent, title: str, body: str, key: str) -> bool:
    """Show a modal warning. Returns True if the user clicked OK."""
    dlg = QDialog(parent)
    dlg.setWindowTitle(title)
    dlg.setMinimumWidth(380)

    lay = QVBoxLayout(dlg)
    lay.setSpacing(12)

    lbl = QLabel(body)
    lbl.setWordWrap(True)
    lay.addWidget(lbl)

    chk = QCheckBox("Don't show this warning again")
    lay.addWidget(chk)

    btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    btns.accepted.connect(dlg.accept)
    btns.rejected.connect(dlg.reject)
    lay.addWidget(btns)

    accepted = dlg.exec() == QDialog.Accepted
    if accepted and chk.isChecked():
        _SETTINGS.setValue(key, True)
    return accepted


def warn_mutation(parent=None) -> bool:
    """Warn that the active layer will be mutated in place. Returns True to proceed."""
    if _suppressed(_KEY_MUTATION):
        return True
    return _show(
        parent,
        "Apply In-Place",
        "<b>This will overwrite the active layer's data in place.</b><br><br>"
        "The original data cannot be recovered after applying. "
        "Duplicate the layer in napari first if you want to keep a backup.",
        _KEY_MUTATION,
    )


def warn_shape_change(parent=None) -> bool:
    """Warn that the operation will change the array shape. Returns True to proceed."""
    if _suppressed(_KEY_SHAPE):
        return True
    return _show(
        parent,
        "Shape Will Change",
        "<b>This operation will change the array shape.</b><br><br>"
        "Napari will accept the new data, but scale, contrast limits, "
        "and camera state may reset.",
        _KEY_SHAPE,
    )


def reset_warnings() -> None:
    """Clear all suppression flags (useful for debugging / settings reset)."""
    _SETTINGS.remove(_KEY_MUTATION)
    _SETTINGS.remove(_KEY_SHAPE)
