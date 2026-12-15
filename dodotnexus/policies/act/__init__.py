from .configuration_act import ActConfig

__all__ = ["ActConfig", "ActPolicy", "build_act_policy"]


def __getattr__(name):
    if name == "ActPolicy":
        from .modeling_act import ActPolicy

        return ActPolicy
    if name == "build_act_policy":
        from .modeling_act import build_act_policy

        return build_act_policy
    raise AttributeError(name)
