"""Registro de métodos por nome (o mesmo nome usado no matrix.yaml)."""

from elab.methods.ssl import GCPAL, InspectionL, TxGCL
from elab.methods.supervised_gnn import SupervisedGNN
from elab.methods.tabular import MLPX, RandomForest, XGBoost

METHODS = {
    "mlp_x": MLPX(), "random_forest": RandomForest(), "xgboost": XGBoost(),
    "gcn": SupervisedGNN("gcn"), "graphsage": SupervisedGNN("graphsage"), "gin": SupervisedGNN("gin"),
    "inspection_l_dgi": InspectionL(), "gcpal": GCPAL(), "s003_txgcl": TxGCL(),
}
# Chave do config que define as épocas do pré-treino de cada método auto-supervisionado.
PRETRAIN_EPOCHS_KEY = {"inspection_l_dgi": "dgi_epochs", "gcpal": "ssl_epochs", "s003_txgcl": "ssl_epochs"}


def get(name: str):
    if name not in METHODS:
        raise KeyError(f"método desconhecido: {name}")
    return METHODS[name]
