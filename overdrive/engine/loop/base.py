__all__ = ["Loop"]


class Loop:
    mode: str | None = None

    def run(self, trainer):
        raise NotImplementedError

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state_dict: dict):
        pass
