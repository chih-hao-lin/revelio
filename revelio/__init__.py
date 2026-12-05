"""Revelio: edit only the tokens an instruction changes (edit-map predictor + sparse editor).

    from revelio import RevelioPipeline
    pipe = RevelioPipeline.from_pretrained("chih-hao-lin/revelio-klein-9b")   # FLUX.2-klein-9B (revelio.klein)
    pipe = RevelioPipeline.from_pretrained("chih-hao-lin/revelio-kontext-dev")  # FLUX.1-Kontext-dev (revelio.kontext)
"""

from revelio.klein import EditResult, Prepared, RevelioPipeline, map_overlay

__all__ = ["RevelioPipeline", "EditResult", "Prepared", "map_overlay"]
