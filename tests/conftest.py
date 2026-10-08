import os
from pathlib import Path

import pytest

DATA_ROOT = os.environ.get("ELAB_DATA_ROOT")
PREPARED = os.environ.get("ELAB_PREPARED")


@pytest.fixture(scope="session")
def prepared():
    """Dados preparados reais (pulado se ELAB_PREPARED não estiver definido)."""
    if not PREPARED or not Path(PREPARED).is_dir():
        pytest.skip("defina ELAB_PREPARED para testes com dados reais")
    from elab.data.prepare import load
    return load(PREPARED)
