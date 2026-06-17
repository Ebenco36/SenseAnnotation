"""
Annotation model plug-ins — each module self-registers on import.

To add a new model, create models/my_model.py and add:
    from . import my_model  # noqa: F401
"""
from . import pubmedbert_model  # noqa: F401
from . import vaxscope_model    # noqa: F401
