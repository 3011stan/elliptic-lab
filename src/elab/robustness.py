"""Perturbações de teste para H5 (D08). Só avaliação; nunca usa rótulos.

(a) `dust_k`: a transação ganha k saídas de valor mínimo (dust), financiadas pelo troco, com a
    mesma taxa por byte. Atualização determinística dos 17 aumentados no espaço bruto:
      num_output_addresses += k;  size += k·B;  fees += (fees/size)·k·B
      out_BTC_total -= Δfees (entradas fixas);  total_BTC = out_BTC_total
      out_BTC_min = min(out_BTC_min, d);  out_BTC_mean = out_BTC_total / num_output_addresses
    Inalterados: entradas, graus Tx→Tx (dust não gasto não cria aresta), out_BTC_max e
    out_BTC_median (sem os valores individuais, a mediana não é recalculável; limitação
    declarada), 93 locais e 72 agregados (anonimizados).
(b) `noise_sigma`: ruído gaussiano σ no bloco de agregados, no espaço z-score.

Os scores perturbados são calculados para TODOS os nós de teste; na avaliação, a composição
"só ilícitas perturbadas" usa o score perturbado nas ilícitas e o limpo nas demais.
"""

from __future__ import annotations

import torch

from elab.data.prepare import Prepared, Snapshot, group_slices


def _col(prepared: Prepared, name: str) -> int:
    return prepared.feature_names.index(name)


def dust(prepared: Prepared, snapshots: list[Snapshot], *, k: int, dust_btc: float, output_bytes: int) -> list[Snapshot]:
    """Snapshots com os 182 atributos completos (antes da seleção de colunas)."""
    c = {n: _col(prepared, n) for n in ("num_output_addresses", "size", "fees", "out_BTC_total", "total_BTC", "out_BTC_min", "out_BTC_mean")}
    out = []
    for s in snapshots:
        raw = prepared.raw(s.x.cpu())
        delta_size = float(k * output_bytes)
        rate = raw[:, c["fees"]] / raw[:, c["size"]].clamp_min(1.0)
        delta_fee = rate * delta_size
        raw[:, c["num_output_addresses"]] += k
        raw[:, c["size"]] += delta_size
        raw[:, c["fees"]] += delta_fee
        raw[:, c["out_BTC_total"]] = (raw[:, c["out_BTC_total"]] - delta_fee).clamp_min(0.0)
        raw[:, c["total_BTC"]] = raw[:, c["out_BTC_total"]]
        raw[:, c["out_BTC_min"]] = torch.minimum(raw[:, c["out_BTC_min"]], torch.full_like(rate, dust_btc))
        raw[:, c["out_BTC_mean"]] = raw[:, c["out_BTC_total"]] / raw[:, c["num_output_addresses"]]
        out.append(s.with_x(prepared.normalize(raw).to(s.x.device)))
    return out


def noise(snapshots: list[Snapshot], *, sigma: float, seed: int) -> list[Snapshot]:
    block = group_slices()["aggregate"]
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    for s in snapshots:
        x = s.x.clone()
        x[:, block] += sigma * torch.randn((x.shape[0], block.stop - block.start), generator=g).to(x.device)
        out.append(s.with_x(x))
    return out
