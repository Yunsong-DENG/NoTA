def get_model(model_name, args):
    name = str(model_name).lower()
    if name == "sdlora":
        from models.sdlora import Learner
    elif name == "nota":
        from models.NoTA import Learner
    else:
        raise ValueError(
            f"Unknown model {model_name!r}. This release supports 'NoTA' and 'sdlora'."
        )

    return Learner(args)
