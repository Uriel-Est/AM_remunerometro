"""Remunerômetro | RAIS 2025: seleção e diagnóstico dos 35 CBOs.

Dependências: numpy, pandas, pyarrow, matplotlib, scipy.
Arquivos de entrada: 7 Parquets originais rais_vinc_pub_*_2025.parquet.
Não produz Parquets intermediários.

Portabilidade:
  RAIS_2025_DIR: caminho para a pasta que contém os 7 Parquets.
  REMUNEROMETRO_OUTPUT_DIR: raiz das saídas (contendo diagnostico/ e modelos/).
Sem variáveis de ambiente, procura uma pasta data/bronze/rais_publica/2025
próxima ao projeto, ao diretório corrente ou ao diretório pessoal.
"""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SEMENTE = 45327
LOTE = 150_000
TOTAL_ESPERADO = 1_173_463

FAMILIAS = {"2111", "2112", "2123", "2124", "2522", "2525"}
CBOS_ADICIONAIS = {"212205", "142330", "142335", "262410", "262420"}

COLUNAS = {
    "cbo": "CBO 2002 Ocupação - Código",
    "ativo": "Ind Vínculo Ativo 31/12 - Código",
    "salario": "Vl Rem Dezembro Nom",
    "municipio": "Município - Código",
    "escolaridade": "Escolaridade Após 2005 - Código",
    "cnae": "CNAE 2.0 Subclasse - Codigo",
    "idade": "Idade",
    "horas": "Qtd Hora Contr",
    "sexo": "Sexo - Código",
    "raca": "Raça Cor - Código",
    "tempo_emprego": "Tempo Emprego",
    "natureza": "Natureza Jurídica - Código",
    "tamanho": "Tamanho Estabelecimento - Código",
}

UF = {
    "11": "RO", "12": "AC", "13": "AM", "14": "RR", "15": "PA",
    "16": "AP", "17": "TO", "21": "MA", "22": "PI", "23": "CE",
    "24": "RN", "25": "PB", "26": "PE", "27": "AL", "28": "SE",
    "29": "BA", "31": "MG", "32": "ES", "33": "RJ", "35": "SP",
    "41": "PR", "42": "SC", "43": "RS", "50": "MS", "51": "MT",
    "52": "GO", "53": "DF",
}


def _pasta_codigo() -> Path:
    """Local do arquivo; no console interativo, usa a pasta corrente."""
    if "__file__" in globals():
        return Path(__file__).resolve().parent
    return Path.cwd().resolve()


def _candidatos_data() -> list[Path]:
    """Convenções portáveis: projeto, diretório de trabalho e HOME."""
    bases = [_pasta_codigo(), Path.cwd().resolve(), Path.home().resolve()]
    candidatos = []
    for base in bases:
        for ancestral in (base, *list(base.parents)[:5]):
            candidatos.append(ancestral / "data")
        candidatos.append(base)  # se a própria base já é o diretório data
    # Remove duplicatas preservando a ordem.
    return list(dict.fromkeys(candidatos))


def resolver_caminhos() -> tuple[Path, Path]:
    """Retorna (PASTA_RAIS, RAIZ_SAIDA); não cria pastas de dados."""
    entrada_env = os.environ.get("RAIS_2025_DIR")
    raiz_legacy = os.environ.get("REMUNEROMETRO_DATA")
    saida_env = os.environ.get("REMUNEROMETRO_OUTPUT_DIR")

    if entrada_env:
        pasta_rais = Path(entrada_env).expanduser().resolve()
        if not pasta_rais.is_dir():
            raise FileNotFoundError(f"RAIS_2025_DIR não é uma pasta: {pasta_rais}")
        raiz_dados = pasta_rais.parents[2] if len(pasta_rais.parents) >= 3 else pasta_rais.parent
    else:
        raizes = ([Path(raiz_legacy).expanduser().resolve()] if raiz_legacy
                  else _candidatos_data())
        encontrados = [r / "bronze" / "rais_publica" / "2025" for r in raizes
                      if (r / "bronze" / "rais_publica" / "2025").is_dir()]
        if not encontrados:
            raise FileNotFoundError(
                "Não encontrei os Parquets da RAIS 2025. Configure RAIS_2025_DIR "
                "com a pasta que contém rais_vinc_pub_*_2025.parquet. "
                "Alternativamente, coloque a pasta data/ no diretório pessoal "
                "ou próximo ao projeto."
            )
        pasta_rais = encontrados[0]
        raiz_dados = pasta_rais.parents[2]  # .../data/bronze/rais_publica/2025 -> .../data

    if saida_env:
        raiz_saida = Path(saida_env).expanduser().resolve()
    else:
        raiz_saida = raiz_dados / "remunerometro"
    return pasta_rais, raiz_saida


def _codigo(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)


def _numero(s: pd.Series) -> pd.Series:
    # Na bronze RAIS 2025, a remuneração usa ponto como separador decimal.
    return pd.to_numeric(s.astype("string").str.strip().str.replace(",", ".", regex=False),
                         errors="coerce").astype("float64")


def arquivos_rais(pasta_rais: Path | None = None) -> list[Path]:
    pasta = pasta_rais if pasta_rais is not None else resolver_caminhos()[0]
    arquivos = sorted(pasta.glob("rais_vinc_pub_*_2025.parquet"))
    if len(arquivos) != 7:
        raise FileNotFoundError(
            f"Esperados 7 arquivos rais_vinc_pub_*_2025.parquet em {pasta}; "
            f"encontrados {len(arquivos)}. O arquivo de estabelecimentos não é usado."
        )
    return arquivos


def carregar_rais(verbose: bool = True, conferir_total: bool = True) -> pd.DataFrame:
    """Filtra em lotes e devolve em memória os vínculos elegíveis dos 35 CBOs."""
    pasta_rais, _ = resolver_caminhos()
    if verbose:
        print(f"Entrada RAIS: {pasta_rais}", flush=True)
    partes: list[pd.DataFrame] = []
    nomes = list(COLUNAS.values())
    inverso = {v: k for k, v in COLUNAS.items()}
    familias_arrow = pa.array(sorted(FAMILIAS))
    cbos_arrow = pa.array(sorted(CBOS_ADICIONAIS))

    for arquivo in arquivos_rais(pasta_rais):
        parquet = pq.ParquetFile(arquivo)
        faltantes = set(nomes).difference(parquet.schema_arrow.names)
        if faltantes:
            raise ValueError(f"Colunas ausentes em {arquivo.name}: {sorted(faltantes)}")
        total_arquivo = 0
        for lote in parquet.iter_batches(batch_size=LOTE, columns=nomes):
            cbo = pc.utf8_trim_whitespace(pc.cast(lote.column(0), pa.string()))
            familia = pc.utf8_slice_codeunits(cbo, 0, 4)
            filtro_cbo = pc.or_(pc.is_in(familia, value_set=familias_arrow),
                                pc.is_in(cbo, value_set=cbos_arrow))
            ativo = pc.utf8_trim_whitespace(pc.cast(lote.column(1), pa.string()))
            filtro = pc.and_(pc.fill_null(filtro_cbo, False),
                             pc.fill_null(pc.equal(ativo, "1"), False))
            selecionado = lote.filter(filtro)
            if not selecionado.num_rows:
                continue
            df = selecionado.to_pandas().rename(columns=inverso)
            for coluna in ("cbo", "ativo", "municipio", "escolaridade", "cnae",
                           "sexo", "raca", "natureza", "tamanho"):
                df[coluna] = _codigo(df[coluna])
            for coluna in ("salario", "idade", "horas", "tempo_emprego"):
                df[coluna] = _numero(df[coluna])
            validos = (df["cbo"].str.fullmatch(r"\d{6}").fillna(False)
                       & df["salario"].gt(0).fillna(False)
                       & np.isfinite(df["salario"].to_numpy()))
            df = df.loc[validos].drop(columns="ativo").copy()
            if not df.empty:
                partes.append(df)
                total_arquivo += len(df)
        if verbose:
            print(f"{arquivo.name}: {total_arquivo:,} vínculos", flush=True)

    if not partes:
        raise ValueError("Nenhum vínculo elegível encontrado.")
    dados = pd.concat(partes, ignore_index=True)
    del partes
    gc.collect()

    if conferir_total and (len(dados) != TOTAL_ESPERADO or dados.cbo.nunique() != 35):
        raise ValueError(
            f"Recorte divergente: {len(dados):,} vínculos, {dados.cbo.nunique()} CBOs; "
            f"referência: {TOTAL_ESPERADO:,} vínculos e 35 CBOs. "
            "Confira se os microdados são a mesma versão."
        )

    dados["grupo"] = np.select(
        [dados.cbo.str.startswith(("2111", "2112")),
         dados.cbo.str.startswith(("2122", "2123", "2124"))],
        ["Estatística e quantitativas", "TI e dados"],
        default="Expansão profissional",
    )
    dados["uf"] = dados.municipio.str[:2].map(UF)
    dados["cnae_divisao"] = dados.cnae.str[:2]
    dados["ln_salario"] = np.log(dados.salario.to_numpy())
    return dados


def tabela_descritiva(dados: pd.DataFrame, coluna: str, minimo: int = 30) -> pd.DataFrame:
    tabela = (dados.groupby(coluna, dropna=False)["salario"]
              .agg(n="size", media="mean", mediana="median", dp="std",
                   p10=lambda x: x.quantile(.10), p90=lambda x: x.quantile(.90))
              .reset_index())
    tabela = tabela.loc[tabela.n >= minimo].copy()
    tabela["cv"] = tabela.dp / tabela.media
    return tabela.sort_values("n", ascending=False)


def diagnosticar(dados: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde, skew

    _, raiz_saida = resolver_caminhos()
    saida = raiz_saida / "diagnostico"
    saida.mkdir(parents=True, exist_ok=True)
    n = len(dados)
    y = dados.salario.to_numpy()
    print("\n" + "=" * 76)
    print("DIAGNÓSTICO — RAIS 2025 | 35 CBOs")
    print("=" * 76)
    print(f"Vínculos: {n:,}")
    print(f"CBOs: {dados.cbo.nunique()}")
    print(f"Municípios (incluindo códigos inválidos): {dados.municipio.nunique()}")
    print(f"Média: R$ {np.mean(y):,.2f}")
    print(f"Mediana: R$ {np.median(y):,.2f}")
    print(f"Desvio-padrão: R$ {np.std(y):,.2f}")
    print(f"Assimetria: {skew(y):.3f}")

    print("\nPERCENTIS SALARIAIS")
    for p in (1, 5, 10, 25, 50, 75, 90, 95, 99):
        print(f"P{p:02d}: R$ {np.percentile(y, p):,.2f}")

    print("\nAUDITORIA DOS PREDITORES")
    for coluna in ("idade", "horas", "tempo_emprego", "escolaridade",
                   "sexo", "raca", "natureza", "tamanho", "municipio"):
        ausentes = int(dados[coluna].isna().sum())
        print(f"{coluna:18s}: NA original/conversão {ausentes:8,} ({100*ausentes/n:.2f}%)")
    horas_invalidas = int((~dados.horas.between(1, 80)).sum())
    print(f"{'horas inválidas':18s}: {horas_invalidas:8,} ({100*horas_invalidas/n:.2f}%) [fora 1–80 ou NA]")
    print("Códigos categóricos desconhecidos/sentinelas não são contados como NA.")

    for coluna in ("grupo", "cbo", "escolaridade", "sexo", "raca", "uf",
                   "cnae_divisao", "natureza", "tamanho"):
        print(f"\n--- {coluna.upper()} ---")
        resumo = tabela_descritiva(dados, coluna)
        print(resumo.head(35).to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    geovalidos = (dados.municipio.str.fullmatch(r"\d{6}").fillna(False)
                  & dados.uf.notna())
    contagem = dados.loc[geovalidos].groupby("municipio").size()
    print("\nPERFIL MUNICIPAL")
    print(f"Municípios com UF conhecida: {len(contagem):,}")
    for limite in (10, 30, 100):
        sub = contagem[contagem < limite]
        print(f"Municípios com n < {limite}: {len(sub):,}; "
              f"{100*sub.sum()/max(geovalidos.sum(), 1):.2f}% dos vínculos válidos")

    rng = np.random.default_rng(SEMENTE)
    limite = float(np.percentile(y, 99))
    zoom = y[y <= limite]
    amostra_kde = rng.choice(zoom, size=min(20_000, len(zoom)), replace=False)
    kde = gaussian_kde(amostra_kde)
    x = np.linspace(0, limite, 500)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.hist(zoom, bins=100, density=True, color="#B97850", alpha=.55, label="Histograma")
    ax.plot(x, kde(x), color="#633522", linewidth=2.5, label="Densidade KDE")
    ax.axvline(np.mean(y), color="#B34232", linestyle="--", label="Média global")
    ax.axvline(np.median(y), color="#315C80", linestyle=":", label="Mediana global")
    ax.set(title="RAIS 2025 — Remuneração dos 35 CBOs (até P99)",
           xlabel="Remuneração nominal de dezembro (R$)", ylabel="Densidade")
    ax.legend()
    ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(saida / "01_histograma_salarios.png", dpi=220)
    plt.close(fig)

    por_cbo = tabela_descritiva(dados, "cbo", minimo=1).sort_values("mediana")
    fig, ax = plt.subplots(figsize=(11, 10))
    ax.barh(por_cbo.cbo.astype(str), por_cbo.mediana, color="#B97850")
    ax.set(title="Remuneração mediana por CBO — RAIS 2025",
           xlabel="Mediana salarial (R$)", ylabel="CBO")
    fig.tight_layout()
    fig.savefig(saida / "02_medianas_por_cbo.png", dpi=220)
    plt.close(fig)

    print("\nDIAGNÓSTICO CONCLUÍDO")
    print(f"Figuras: {saida}")
    print("Nenhum Parquet intermediário criado.")


def main() -> None:
    inicio = time.perf_counter()
    dados = carregar_rais()
    diagnosticar(dados)
    print(f"Tempo total: {time.perf_counter() - inicio:.1f} segundos")


if __name__ == "__main__":
    main()
