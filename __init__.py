"""ComfyUI entry point: ComfyUI loads this repository as a custom node pack (clone it into ComfyUI/custom_nodes/, then
pip install it there; README: ComfyUI). The nodes are in revelio/comfyui."""

import os as _os

if __name__ == "revelio":
    # Python was started in the folder holding this repository, so `import revelio` found the repository instead of the
    # package: stand in for the package (./revelio).
    __path__ = [_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "revelio")]
    _init = _os.path.join(__path__[0], "__init__.py")
    with open(_init) as _f:
        exec(compile(_f.read(), _init, "exec"))
else:
    try:
        from revelio.comfyui import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    except ImportError as _e:
        raise ImportError(f"Revelio nodes need the revelio package: pip install -e "
                          f"{_os.path.dirname(_os.path.abspath(__file__))}  ({_e})") from _e
    __all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
