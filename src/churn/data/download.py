"""Download do dataset Telco Customer Churn (IBM).

Tenta múltiplas URLs públicas conhecidas (mirrors). O dataset original tem
~7043 linhas e 21 colunas (20 features + Churn).
"""

from __future__ import annotations

from pathlib import Path

import requests

from churn.config import RAW_CSV, ensure_dirs
from churn.logging_conf import get_logger

logger = get_logger(__name__)

# Mirrors públicos do Telco Customer Churn (IBM).
TELCO_URLS = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/treselle-systems/customer_churn_analysis/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/srees1988/predict-churn-py/main/customer_churn_data.csv",
]


def download_telco(dest: Path = RAW_CSV, force: bool = False) -> Path:
    """Baixa o CSV do Telco Churn. Retorna o caminho local."""
    ensure_dirs()
    if dest.exists() and not force:
        logger.info("Dataset já existente; pulando download.", extra={"path": str(dest)})
        return dest

    last_err: Exception | None = None
    for url in TELCO_URLS:
        try:
            logger.info("Baixando dataset.", extra={"url": url})
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            content = resp.content
            if len(content) < 100_000:
                raise ValueError(f"arquivo suspeito (tamanho={len(content)} bytes)")
            dest.write_bytes(content)
            logger.info(
                "Download concluído.", extra={"path": str(dest), "bytes": len(content)}
            )
            return dest
        except Exception as err:
            logger.warning("Falha no mirror.", extra={"url": url, "err": str(err)})
            last_err = err

    raise RuntimeError(
        f"Não foi possível baixar o dataset Telco de nenhum mirror. Último erro: {last_err}"
    )


if __name__ == "__main__":
    download_telco()
