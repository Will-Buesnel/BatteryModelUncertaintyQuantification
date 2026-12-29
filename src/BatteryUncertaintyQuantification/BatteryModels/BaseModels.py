""" Base class for all battery models. This allows us to easily interchange the battery model we are using. """

from abc import ABC

class BaseModel(ABC):
    def __init__(self):
        pass

    state_names: list[str] = []  # will override in subclasses, e.g. ["soc", "v_rc1", "v_rc2"] for elec & ["T"] for temp.

    @property # added the propety tag since you can never set the value of this; it is a read-only attribute.
    def state_size(self) -> int:
        return len(self.state_names)

    def pack(self, **kwargs) -> list[float]:
        """Build a state vector from named values, in the model's canonical order."""
        return [kwargs[name] for name in self.state_names]

    def unpack(self, y) -> dict:
        """Inverse of pack — turn a state vector (or array of them) into a named dict."""
        return dict(zip(self.state_names, y))