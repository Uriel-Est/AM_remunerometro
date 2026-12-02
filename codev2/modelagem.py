"""Remunerômetro RAIS 2025 — pipeline INTEGRAL de três camadas.

Inclui o fechamento anterior completo (10 sorteios, Ridge/Boosting, OOF, quantis,
CQR, auditorias, figuras e modelos .joblib), mantém a validação exigida na
atividade final (grades, regra 1 DP, teste, resíduos OOF em log, função
remunerometro) e acrescenta expansão socioeconômica descritiva/documental.

Autônomo: não importa diagnostico.py ou outros scripts locais.
Caminhos por convenção ~/data ou RAIS_2025_DIR / REMUNEROMETRO_OUTPUT_DIR.
Não salva Parquets intermediários.

AVISOS ACADÊMICOS: a identidade com a amostra original da v1 NÃO está comprovada,
e seu antigo teste já foi consultado historicamente. Registre isso.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Leitura RAIS e caminhos embutidos abaixo — script totalmente independente.

# ============================================================
# LEITURA AUTONOMA DA RAIS 2025 E CAMINHOS PORTATEIS
# ============================================================
import gc
import os
from pathlib import Path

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
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("A leitura da RAIS requer pyarrow: pip install pyarrow") from exc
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


# ============================================================
# FECHAMENTO: estabilidade e intervalos salariais calibrados
# ============================================================
# Regra acadêmica preservada: em cada cenário, 2.000 vínculos
# provenientes dos 80% de desenvolvimento; 5 dobras; teste excluído.
# Duas alternativas pontuais PREDEFINIDAS com base na análise anterior:
# Ridge ampliado / HistGradientBoosting ampliado. Sem novo torneio.

from sklearn.metrics import mean_pinball_loss
from sklearn.base import clone
import joblib

SEMENTE = 45327
N_AMOSTRA = 2000
N_REPETICOES_AMOSTRA = 10
N_DOBRAS = 5
ALPHA_RIDGE = 10.0
COBERTURA_ALVO = 0.80

NUMERICAS = ['idade', 'horas', 'tempo_emprego']
CATEGORICAS = ['cbo', 'uf', 'escolaridade', 'cnae_divisao', 'natureza', 'tamanho']
AUDITORIAS = ['cbo', 'uf', 'escolaridade', 'natureza', 'tamanho', 'sexo', 'raca', 'faixa_observada']
FAIXAS = [0, 3000, 5000, 8000, 12000, 20000, np.inf]
ROTULOS = ['ate_3mil','3a5mil','5a8mil','8a12mil','12a20mil','20mil_mais']


def preparar(df):
    """Não modifica elegibilidade; invalidez de preditores vira NaN."""
    df = df.copy()
    for c in NUMERICAS:
        df[c] = pd.to_numeric(df[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
    df.loc[~df['idade'].between(14, 100), 'idade'] = np.nan
    df.loc[~df['horas'].between(1, 80), 'horas'] = np.nan
    df.loc[df['tempo_emprego'] < 0, 'tempo_emprego'] = np.nan
    for c in CATEGORICAS + ['sexo', 'raca']:
        df[c] = df[c].astype('string').str.strip().replace('', pd.NA).fillna('NA').astype(str)
    df['faixa_observada'] = pd.cut(df['salario'], bins=FAIXAS,
                  labels=ROTULOS, include_lowest=True).astype(str)
    return df


def encoder():
    try:
        return OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown='ignore', sparse=False)


def pipeline(algoritmo='boost', quantil=None):
    pre = ColumnTransformer([
        ('num', Pipeline([
            ('imputar', SimpleImputer(strategy='median')),
            ('padronizar', StandardScaler()),
        ]), NUMERICAS),
        ('cat', encoder(), CATEGORICAS),
    ], sparse_threshold=0)

    if algoritmo == 'ridge':
        if quantil is not None:
            raise ValueError('Ridge não oferece quantis diretamente.')
        reg = Ridge(alpha=ALPHA_RIDGE)
    elif algoritmo == 'boost':
        kw = dict(max_iter=160, max_leaf_nodes=15, min_samples_leaf=20,
                  l2_regularization=2, learning_rate=0.06,
                  early_stopping=False, random_state=SEMENTE)
        reg = (HistGradientBoostingRegressor(loss='quantile', quantile=quantil, **kw)
               if quantil is not None
               else HistGradientBoostingRegressor(loss='squared_error', **kw))
    else:
        raise ValueError(algoritmo)
    return Pipeline([('pre', pre), ('modelo', reg)])


def predizer_pontual(model, X):
    return np.exp(np.clip(model.predict(X), -18, 18))


def ajustar_pontual(algoritmo, X_train, y_train):
    m = pipeline(algoritmo)
    m.fit(X_train, np.log(y_train))
    return m


def metricas_pontuais(y, p):
    e = np.asarray(p) - np.asarray(y)
    return dict(mae=float(np.mean(np.abs(e))),
                rmse=float(np.sqrt(np.mean(e**2))),
                vies=float(np.mean(e)))


def estabilidade(amostra, folds, saida, repeticao):
    X = amostra[NUMERICAS + CATEGORICAS]
    y = amostra.salario.to_numpy(dtype=float)
    resultados = []
    for alg in ['ridge', 'boost']:
        for fold, (itr, iva) in enumerate(folds, 1):
            m = ajustar_pontual(alg, X.iloc[itr], y[itr])
            p = predizer_pontual(m, X.iloc[iva])
            resultados.append(dict(repeticao=repeticao, algoritmo=alg, dobra=fold,
                                   n_ajuste=len(itr), n_validacao=len(iva),
                                   **metricas_pontuais(y[iva], p)))
    return resultados


def avaliar_oof(amostra, folds):
    X = amostra[NUMERICAS+CATEGORICAS]
    y = amostra.salario.to_numpy(dtype=float)
    linhas = []
    for alg in ['ridge', 'boost']:
        pred = np.full(len(y), np.nan)
        for it, iv in folds:
            m = ajustar_pontual(alg, X.iloc[it], y[it])
            pred[iv] = predizer_pontual(m, X.iloc[iv])
        if not np.isfinite(pred).all():
            raise RuntimeError(f'OOF incompleto: {alg}')
        d = amostra[AUDITORIAS].copy()
        d.insert(0, 'indice_amostra', np.arange(len(y)))
        d.insert(1, 'algoritmo', alg)
        d['salario_real'] = y
        d['previsto'] = pred
        d['erro'] = pred - y
        d['erro_abs'] = np.abs(d['erro'])
        linhas.append(d)
    return pd.concat(linhas, ignore_index=True)


def quantis_ajustados(X_train, y_train):
    """Quantis de SALÁRIO em reais; 3 regressões independentes."""
    estimadores = {}
    for q in [0.10, 0.50, 0.90]:
        m = pipeline('boost', quantil=q)
        m.fit(X_train, y_train)
        estimadores[q] = m
    return estimadores


def prever_quantis(estimadores, X):
    p = np.column_stack([estimadores[q].predict(X) for q in [0.10, 0.50, 0.90]])
    # Evita cruzamento de quantis; não calibra o intervalo sozinho.
    return np.maximum(0, np.sort(p, axis=1))


def correcao_conformal(y_cal, p_cal, cobertura=COBERTURA_ALVO):
    """Quantil conformal de ordem ceil((n+1)*cobertura), em R$."""
    scores = np.maximum(p_cal[:, 0] - y_cal, y_cal - p_cal[:, 2])
    n = len(scores)
    k = int(np.ceil((n+1) * cobertura))
    if k > n:
        raise ValueError('Calibração insuficiente para esse nível de cobertura.')
    return float(np.partition(scores, k-1)[k-1])


def cqr_oof(amostra, folds):
    """OOF externa com calibração independente dentro de cada dobra."""
    X = amostra[NUMERICAS+CATEGORICAS]
    y = amostra.salario.to_numpy(dtype=float)
    tudo = []
    for i, (itr, iva) in enumerate(folds, 1):
        i_fit, i_cal = train_test_split(itr, test_size=0.20,
                                       shuffle=True, random_state=SEMENTE + i)
        estimadores = quantis_ajustados(X.iloc[i_fit], y[i_fit])
        p_cal = prever_quantis(estimadores, X.iloc[i_cal])
        ajuste = correcao_conformal(y[i_cal], p_cal)
        p_val = prever_quantis(estimadores, X.iloc[iva])
        lo = np.maximum(0, p_val[:, 0] - ajuste)
        hi = p_val[:, 2] + ajuste
        # Se score qhat negativo (possível), manter intervalo válido.
        hi = np.maximum(lo, hi)
        d = amostra.iloc[iva][AUDITORIAS].copy()
        d.insert(0, 'indice_amostra', iva)
        d['dobra'] = i
        d['salario_real'] = y[iva]
        d['p10_bruto'] = p_val[:,0]
        d['p50'] = p_val[:,1]
        d['p90_bruto'] = p_val[:,2]
        d['limite_inferior'] = lo
        d['limite_superior'] = hi
        d['coberto'] = (y[iva] >= lo) & (y[iva] <= hi)
        d['largura'] = hi - lo
        d['erro_mediana'] = p_val[:,1] - y[iva]
        d['qhat'] = ajuste
        tudo.append(d)
        print(f'  CQR dobra {i}: cobertura {d.coberto.mean():.1%}, '
              f'largura R$ {d.largura.mean():,.2f}, ajuste R$ {ajuste:,.2f}',flush=True)
    return pd.concat(tudo,ignore_index=True).sort_values('indice_amostra')


def auditar_grupos(ponto, faixa, saida):
    saidas = []
    for col in AUDITORIAS:
        for alg in ['ridge','boost']:
            d = ponto.loc[ponto.algoritmo==alg]
            t = d.groupby(col, dropna=False).agg(
                n=('erro','size'), mae=('erro_abs','mean'),
                vies=('erro','mean'), p90_erro_abs=('erro_abs',lambda x:x.quantile(.90)))
            t = t.reset_index().rename(columns={col:'categoria'})
            t.insert(0,'modelo',alg+'_pontual')
            t.insert(1,'atributo',col)
            t['cobertura']=np.nan
            t['largura_media']=np.nan
            saidas.append(t)
        t = faixa.groupby(col, dropna=False).agg(
            n=('erro_mediana','size'),
            mae=('erro_mediana',lambda x:float(np.abs(x).mean())),
            vies=('erro_mediana','mean'),
            p90_erro_abs=('erro_mediana',lambda x:float(np.abs(x).quantile(.90))),
            cobertura=('coberto','mean'), largura_media=('largura','mean'))
        t = t.reset_index().rename(columns={col:'categoria'})
        t.insert(0,'modelo','boost_quantílico_CQR')
        t.insert(1,'atributo',col)
        saidas.append(t)
    z = pd.concat(saidas, ignore_index=True)
    z['n_baixo'] = z.n < 25
    z.to_csv(saida/'fechamento_auditoria_grupos.csv',index=False, encoding='utf-8-sig')
    return z


def graficos(est, grupos, intervalo, saida):
    pivot = est.pivot_table(index='repeticao',columns='algoritmo',values='mae_cv',aggfunc='mean')
    fig,ax=plt.subplots(figsize=(9,5))
    ax.plot(pivot.index,pivot['ridge'],marker='o',label='Ridge ampliado')
    ax.plot(pivot.index,pivot['boost'],marker='o',label='HistBoosting ampliado')
    ax.set(xlabel='Amostra de 2.000 vínculos (repetição)',ylabel='MAE CV (R$)',
           title='Estabilidade entre dez amostras de desenvolvimento')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(saida/'fechamento_estabilidade_amostras.png',dpi=220);plt.close(fig)

    d = grupos[(grupos.atributo=='faixa_observada') &
               (grupos.modelo=='boost_quantílico_CQR')].copy()
    d['ordem']=d.categoria.map({v:i for i,v in enumerate(ROTULOS)})
    d=d.sort_values('ordem')
    fig,ax=plt.subplots(figsize=(10,5))
    ax.bar(d.categoria,d.cobertura*100)
    ax.axhline(COBERTURA_ALVO*100,ls='--',color='black',label='Nominal 80%')
    ax.set(ylabel='Cobertura observada (%)',ylim=(0,100),
           title='Cobertura CQR por faixa salarial observada (diagnóstico)')
    ax.tick_params(axis='x',rotation=20);ax.grid(axis='y',alpha=.2)
    ax.legend();fig.tight_layout()
    fig.savefig(saida/'fechamento_cobertura_faixa_observada.png',dpi=220);plt.close(fig)


def executar_fechamento(dados_entrada=None):
    inicio=time.perf_counter()
    origem,raiz_saida=resolver_caminhos()
    saida=raiz_saida/'modelos'
    saida.mkdir(parents=True,exist_ok=True)
    print('='*76+'\nREMUNERÔMETRO — FECHAMENTO DA MODELAGEM\n'+'='*76)
    print('RAIS:',origem,'\nSaídas:',saida)
    print('Regra: até 2.000 vínculos por ajuste; 20% reservados. Sem Parquets.\n')

    dados=preparar(carregar_rais() if dados_entrada is None else dados_entrada)
    ind_dev,ind_teste=train_test_split(np.arange(len(dados)),test_size=.20,
                                      shuffle=True,random_state=SEMENTE)
    print(f'Universo: {len(dados):,} | desenvolvimento: {len(ind_dev):,} | '
          f'teste reservado: {len(ind_teste):,}')
    rng=np.random.default_rng(SEMENTE)
    amostras=[]
    for r in range(N_REPETICOES_AMOSTRA):
        # Primeira amostra idêntica ao experimento anterior.
        rr = rng if r == 0 else np.random.default_rng(SEMENTE + r)
        ind = rr.choice(ind_dev,size=N_AMOSTRA,replace=False)
        amostras.append(ind)

    primeira=dados.iloc[amostras[0]].reset_index(drop=True)
    folds_base=list(KFold(n_splits=N_DOBRAS,shuffle=True,
                          random_state=SEMENTE).split(primeira))
    hash_amostra=hashlib.sha256(np.asarray(amostras[0],dtype='<i8').tobytes()).hexdigest()
    print('Hash amostra principal:',hash_amostra)

    # 1) Estabilidade entre sorteios independentes. Nenhum teste consultado.
    print('\nETAPA 1 — 10 amostras × 5 dobras × 2 finalistas',flush=True)
    linhas=[]
    for r, ind in enumerate(amostras, 1):
        am=dados.iloc[ind].reset_index(drop=True)
        cv=list(KFold(n_splits=N_DOBRAS,shuffle=True,
                        random_state=SEMENTE).split(am))
        linhas.extend(estabilidade(am,cv,saida,r))
        resumo=pd.DataFrame(linhas).query('repeticao == @r').groupby('algoritmo').mae.mean()
        print(f'  Amostra {r:02d}: Ridge R$ {resumo["ridge"]:,.2f} | '
              f'Boost R$ {resumo["boost"]:,.2f}',flush=True)
    estabilidade_df=pd.DataFrame(linhas)
    estabilidade_df.to_csv(saida/'fechamento_estabilidade_folds.csv',index=False,encoding='utf-8-sig')
    agregado=estabilidade_df.groupby(['repeticao','algoritmo']).agg(
        mae_cv=('mae','mean'),vies_cv=('vies','mean'),rmse_cv=('rmse','mean')).reset_index()
    agregado.to_csv(saida/'fechamento_estabilidade_amostras.csv',index=False,encoding='utf-8-sig')

    # 2) Predições OOF pontuais no sorteio original, sem refazer ranking.
    print('\nETAPA 2 — auditoria pontual OOF na amostra original',flush=True)
    oof=avaliar_oof(primeira,folds_base)
    oof.to_csv(saida/'fechamento_previsoes_pontuais_oof.csv',index=False,encoding='utf-8-sig')

    # 3) Quantis e CQR sem vazamento (treino / calibração / validação externos).
    print('\nETAPA 3 — quantis e CQR com calibração dentro das cinco dobras',flush=True)
    cqr=cqr_oof(primeira,folds_base)
    cqr.to_csv(saida/'fechamento_previsoes_cqr_oof.csv',index=False,encoding='utf-8-sig')
    grupos=auditar_grupos(oof,cqr,saida)
    graficos(agregado,grupos,cqr,saida)

    # 4) Congelamento: ajuste pontual nos 2000; quantis nos 1600
    #    restantes após reservar 400 exclusivamente para calibração.
    print('\nETAPA 4 — artefatos definitivos treinados apenas no desenvolvimento',flush=True)
    X=primeira[NUMERICAS+CATEGORICAS]
    y=primeira.salario.to_numpy(dtype=float)
    ridge=ajustar_pontual('ridge',X,y)
    boost=ajustar_pontual('boost',X,y)
    joblib.dump(ridge,saida/'fechamento_ridge_ampliado.joblib',compress=3)
    joblib.dump(boost,saida/'fechamento_boost_ampliado.joblib',compress=3)
    ii_fit,ii_cal=train_test_split(np.arange(len(primeira)),test_size=.20,
                                   shuffle=True,random_state=SEMENTE+100)
    q_modelos=quantis_ajustados(X.iloc[ii_fit],y[ii_fit])
    p_cal=prever_quantis(q_modelos,X.iloc[ii_cal])
    qhat=correcao_conformal(y[ii_cal],p_cal)
    pacote={'quantis':q_modelos,'ajuste_conformal_reais':qhat,
            'alpha_cqr':1-COBERTURA_ALVO,'colunas':NUMERICAS+CATEGORICAS,
            'n_ajuste':len(ii_fit),'n_calibracao':len(ii_cal)}
    joblib.dump(pacote,saida/'fechamento_boost_quantis_cqr.joblib',compress=3)

    # 5) Manifesto de reprodutibilidade + avisos sobre o alcance do estudo.
    medias=agregado.pivot(index='repeticao',columns='algoritmo',values='mae_cv')
    diferenca=medias['boost']-medias['ridge']
    n_amostras_boost_melhor=int((diferenca<0).sum())
    r_boost=float(agregado.loc[agregado.algoritmo=='boost','mae_cv'].mean())
    r_ridge=float(agregado.loc[agregado.algoritmo=='ridge','mae_cv'].mean())
    p10loss=mean_pinball_loss(cqr.salario_real,cqr.p10_bruto,alpha=.10)
    p50loss=mean_pinball_loss(cqr.salario_real,cqr.p50,alpha=.50)
    p90loss=mean_pinball_loss(cqr.salario_real,cqr.p90_bruto,alpha=.90)
    resumo={'semente':SEMENTE,'n_amostra':N_AMOSTRA,
      'numero_de_amostras':N_REPETICOES_AMOSTRA,'dobras':N_DOBRAS,
      'dev_n':len(ind_dev),'teste_reservado_n':len(ind_teste),
      'hash_amostra_principal':hash_amostra,
      'horario_utc':datetime.now(timezone.utc).isoformat(),
      'arquivos_origem':[{'arquivo':f.name,'bytes':f.stat().st_size} for f in arquivos_rais(origem)],
      'mae_cv_medio_10_amostras':{'ridge':r_ridge,'boost':r_boost},
      'n_amostras_boost_mae_menor':n_amostras_boost_melhor,
      'diferenca_mae_boost_menos_ridge_media':float(diferenca.mean()),
      'cqr_cobertura_oof':float(cqr.coberto.mean()),
      'cqr_largura_media_oof':float(cqr.largura.mean()),
      'cqr_mae_mediana_oof':float(np.abs(cqr.erro_mediana).mean()),
      'cqr_pinball_p10_p50_p90':{'p10':float(p10loss),'p50':float(p50loss),'p90':float(p90loss)},
      'cqr_n_fit_final':len(ii_fit),'cqr_n_cal_final':len(ii_cal),
      'cqr_ajuste_conformal_final_reais':qhat,
      'nota_uso':'Faixas condicionais de remuneracao FORMAL; nao representam PJ/autonomos.',
      'advertencias':[
       'As dez amostras se sobrepõem: resultados são análise de sensibilidade, não dez testes independentes.',
       'O teste de 20% foi utilizado em entrega anterior: não descrevê-lo como plenamente virgem.',
       'A calibração conformal oferece cobertura marginal sob trocaabilidade, não por CBO ou salário observado.',
       'Modelo pontual e modelo quantílico usam protocolos e tamanhos distintos; não comparar seus MAEs como se fossem pareados.',
       'O CQR final usa 1600 ajustes e 400 registros para calibração, todos dentro dos 2000.',
       'Artefatos .joblib devem ser carregados apenas de fonte confiável.']}
    (saida/'fechamento_manifesto.json').write_text(
        json.dumps(resumo,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\n'+'='*76+'\nRESULTADOS DO FECHAMENTO\n'+'='*76)
    print(f'Estabilidade CV (10 amostras): Ridge R$ {r_ridge:,.2f}; '
          f'Boost R$ {r_boost:,.2f}; Boost menor MAE em '
          f'{n_amostras_boost_melhor}/10 sorteios.')
    print(f'CQR OOF: cobertura {cqr.coberto.mean():.1%}, '
          f'largura R$ {cqr.largura.mean():,.2f}, '
          f'MAE da mediana R$ {np.abs(cqr.erro_mediana).mean():,.2f}.')
    print(f'CQR final: ajuste conformal R$ {qhat:,.2f}; '
          f'{len(ii_fit)} treino + {len(ii_cal)} calibracao.')
    print(f'Saídas: {saida}\nTempo: {time.perf_counter()-inicio:.1f} s')
    print('Nenhum parquet intermediário. Teste não consultado.')
    return {'dados':dados, 'amostra':primeira, 'id_dev':ind_dev, 'id_teste':ind_teste, 'hash':hash_amostra, 'saida':saida, 'ids_amostra_principal':amostras[0]}





# ============================================================
# REMUNERÔMETRO 2.0 — PROTOCOLO OBRIGATÓRIO DA ENTREGA
# ============================================================
import argparse
import warnings
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, train_test_split, ParameterGrid
from sklearn.inspection import permutation_importance
import joblib

SEMENTE = 45327
N_AMOSTRA = 2_000
NUMERICAS = ["idade", "horas", "tempo_emprego"]
CATEGORICAS = ["cbo", "uf", "escolaridade", "cnae_divisao", "natureza", "tamanho"]
ATRIBUTOS = NUMERICAS + CATEGORICAS
DOBRAS = 5

# Modelo linear da v1 preservado como candidato explícito (sem atributos ampliados).
NUMERICAS_V1 = ["idade", "horas"]
CATEGORICAS_V1 = ["cbo", "uf", "escolaridade", "cnae_divisao"]

# Grades iniciais: expansão automática se o melhor parâmetro estiver na borda.
GRADES = {
    "baseline": [{}],
    "ridge_v1": list(ParameterGrid({"alpha": [0.01, 0.1, 1, 10, 100, 1000]})),
    "ridge_ampliado": list(ParameterGrid({"alpha": [0.01, 0.1, 1, 10, 100, 1000]})),
    "arvore": list(ParameterGrid({"max_depth": [2, 3, 4, 6, 8, 12]})),
    "boosting": list(ParameterGrid({
        "learning_rate": [0.03, 0.06, 0.10],
        "max_iter": [60, 100, 160, 220, 320],
    })),
}


def preparar_rem2(dados: pd.DataFrame) -> pd.DataFrame:
    for col in NUMERICAS:
        dados[col] = pd.to_numeric(dados[col], errors="coerce")
        dados[col] = dados[col].replace([np.inf, -np.inf], np.nan)
    dados.loc[~dados["idade"].between(14, 100), "idade"] = np.nan
    dados.loc[~dados["horas"].between(1, 80), "horas"] = np.nan
    dados.loc[dados["tempo_emprego"] < 0, "tempo_emprego"] = np.nan
    for col in set(CATEGORICAS + ["sexo", "raca"]):
        dados[col] = dados[col].astype("string").str.strip().replace("", pd.NA).fillna("NA").astype(str)
    return dados


def construir(nome: str, params: dict | None = None) -> Pipeline:
    params = params or {}
    base_v1 = nome == "ridge_v1"
    num = NUMERICAS_V1 if base_v1 else NUMERICAS
    cat = CATEGORICAS_V1 if base_v1 else CATEGORICAS
    pre = ColumnTransformer([
        ("numericas", Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("padronizar", StandardScaler()),
        ]), num),
        ("categoricas", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ], remainder="drop", sparse_threshold=0)
    if nome == "baseline":
        # Mediana do log salarial: baseline compatível com a métrica MAE em reais após exp.
        reg = DummyRegressor(strategy="median")
    elif nome.startswith("ridge"):
        reg = Ridge(alpha=float(params.get("alpha", 10)))
    elif nome == "arvore":
        reg = DecisionTreeRegressor(
            max_depth=int(params.get("max_depth", 4)),
            min_samples_leaf=20, random_state=SEMENTE)
    elif nome == "boosting":
        reg = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=int(params.get("max_iter", 160)),
            learning_rate=float(params.get("learning_rate", 0.06)),
            max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=2,
            early_stopping=False, random_state=SEMENTE)
    else:
        raise ValueError(f"Modelo desconhecido: {nome}")
    return Pipeline([("preprocessamento", pre), ("modelo", reg)])


def prever_reais(modelo, x):
    return np.exp(np.clip(np.asarray(modelo.predict(x), dtype=float), -18, 18))


def avaliar_cv(nome, params, X, y_log, y_real, cv):
    resultado = []
    for dobra, (it, iv) in enumerate(cv, 1):
        m = construir(nome, params)
        m.fit(X.iloc[it], y_log[it])
        treino = prever_reais(m, X.iloc[it]); val = prever_reais(m, X.iloc[iv])
        resultado.append({"dobra": dobra,
            "mae_treino": mean_absolute_error(y_real[it], treino),
            "mae_cv": mean_absolute_error(y_real[iv], val)})
    return pd.DataFrame(resultado)


def _borda(grade: list[dict], selecionado: dict) -> dict:
    """Somente extremos efetivos são bordas. Valores internos NÃO são bordas."""
    if not selecionado:
        return {}
    limites = {k: (min(x[k] for x in grade), max(x[k] for x in grade))
               for k in selecionado}
    return {k: {"valor": v, "min": limites[k][0], "max": limites[k][1]}
            for k, v in selecionado.items()
            if v == limites[k][0] or v == limites[k][1]}

def _expandir_grade(grade: list[dict], borda: dict, nome: str):
    """Expansão conservadora; se persistir borda, script bloqueia a abertura do teste."""
    valores = {k: sorted(set(p[k] for p in grade)) for k in grade[0]}
    for k, d in borda.items():
        vs = valores[k]; at_min = d["valor"] == vs[0]; at_max = d["valor"] == vs[-1]
        if k == "alpha":
            if at_min: vs = [max(vs[0] / 10, 1e-8)] + vs
            if at_max: vs = vs + [vs[-1] * 10]
        elif k == "max_depth":
            if at_min: vs = [max(1, vs[0] - 1)] + vs
            if at_max: vs = vs + [vs[-1] + 6]
        elif k == "max_iter":
            if at_min: vs = [max(20, vs[0] // 2)] + vs
            if at_max: vs = vs + [vs[-1] + 160]
        elif k == "learning_rate":
            if at_min: vs = [vs[0] / 2] + vs
            if at_max: vs = vs + [round(vs[-1] * 1.5, 4)]
        valores[k] = sorted(set(vs))
    return list(ParameterGrid(valores))


def selecionar_com_bordas(X, ylog, y, cv, saida: Path, max_expansoes=2):
    linhas, folds = [], []
    selecionados = {}
    grades_finais = {}
    for nome, grade_inicial in GRADES.items():
        grade = list(grade_inicial)
        vistos = {}
        for tentativa in range(max_expansoes + 1):
            for params in grade:
                chave = json.dumps(params, sort_keys=True)
                if chave in vistos: continue
                df = avaliar_cv(nome, params, X, ylog, y, cv)
                vistos[chave] = {
                    "modelo": nome, "params": params, "mae_treino": float(df.mae_treino.mean()),
                    "mae_cv": float(df.mae_cv.mean()), "dp_cv": float(df.mae_cv.std(ddof=1))}
                folds.extend({"modelo": nome, "params": chave, **row} for row in df.to_dict("records"))
            eleito = min(vistos.values(), key=lambda r: r["mae_cv"])
            bordas = _borda(grade, eleito["params"])
            print(f"  {nome}: MAE CV R$ {eleito['mae_cv']:,.2f}, params={eleito['params']}, borda={list(bordas)}", flush=True)
            if not bordas: break
            if tentativa < max_expansoes:
                grade = _expandir_grade(grade, bordas, nome)
                print(f"    Grade expandida ({tentativa + 1}/{max_expansoes})", flush=True)
        if bordas:
            # Não alegar que o requisito de borda está cumprido quando não estiver.
            raise RuntimeError(
                f"Grade de {nome} terminou com ótimo na borda: {bordas}. "
                "Amplie a grade em GRADES e/ou max_expansoes, reexecute a CV. "
                "O teste NÃO foi aberto.")
        selecionados[nome] = eleito
        grades_finais[nome] = grade
        linhas.extend({**r, "params": json.dumps(r["params"], sort_keys=True)} for r in vistos.values())
    grade_df = pd.DataFrame(linhas)
    grade_df.to_csv(saida / "rem2_grade_cv.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(folds).to_csv(saida / "rem2_grade_folds.csv", index=False, encoding="utf-8-sig")
    return selecionados, grades_finais, grade_df


def figura_boost(grade_df, saida):
    df = grade_df.loc[grade_df.modelo.eq("boosting")].copy()
    df["learning_rate"] = df.params.map(lambda x: json.loads(x)["learning_rate"])
    df["max_iter"] = df.params.map(lambda x: json.loads(x)["max_iter"])
    fig, ax = plt.subplots(figsize=(9, 5))
    for taxa, g in df.groupby("learning_rate"):
        ax.plot(g.max_iter, g.mae_cv, marker="o", label=f"Taxa {taxa:g}")
    ax.set(xlabel="Número de árvores/iterações", ylabel="MAE médio de CV (R$)",
           title="Boosting: erro de validação por iterações e taxa de aprendizado")
    ax.grid(alpha=0.2); ax.legend(); fig.tight_layout()
    fig.savefig(saida / "rem2_boost_curva_taxas.png", dpi=190)
    plt.close(fig)


def escolher_1dp(selecionados, saida):
    df = pd.DataFrame([{**r, "params": json.dumps(r["params"], sort_keys=True)}
                       for r in selecionados.values()]).sort_values("mae_cv")
    melhor = df.iloc[0]
    limite = float(melhor.mae_cv + melhor.dp_cv)
    competitivos = df.loc[df.mae_cv <= limite].copy()
    # Entre equivalentes segundo 1 DP, preferir simplicidade; baseline só é
    # selecionado se de fato estiver no grupo competitivo.
    ordem_parcimonia = ["baseline", "ridge_v1", "ridge_ampliado", "arvore", "boosting"]
    escolhido = next(x for x in ordem_parcimonia if x in set(competitivos.modelo))
    params = selecionados[escolhido]["params"]
    justificativa = (
        f"Regra de 1 DP: melhor CV={melhor.mae_cv:.2f}, DP do melhor={melhor.dp_cv:.2f}, "
        f"limiar={limite:.2f}. Elegíveis: {', '.join(competitivos.modelo)}. "
        f"Escolhido {escolhido} por parcimônia, interpretabilidade e custo de manutenção "
        "entre modelos com erro de CV dentro do limite. A seleção antecede a avaliação do teste.")
    decisao = {
        "modelo": escolhido, "params": params, "justificativa": justificativa,
        "limiar_1dp": limite, "competitivos": competitivos.modelo.tolist(),
        "mae_melhor_cv": float(melhor.mae_cv), "dp_melhor_cv": float(melhor.dp_cv),
        "semente": SEMENTE, "amostra": N_AMOSTRA,
        "observacao": "Amostra reconstruída; identidade com v1 não confirmada sem índices originais."}
    (saida / "rem2_escolha_pre_teste.json").write_text(
        json.dumps(decisao, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nESCOLHA CONGELADA ANTES DO TESTE:", justificativa)
    print("Modelos a até 1 DP do melhor:", competitivos[["modelo", "mae_cv", "dp_cv"]].to_string(index=False))
    return decisao


def erro_grupo(df, grupo):
    t = df.groupby(grupo, dropna=False).agg(
        n=("real", "size"), mae_reais=("erro_abs", "mean"),
        erro_percentual_medio=("ape", "mean"), vies_reais=("erro", "mean"))
    return t.reset_index().rename(columns={grupo: "categoria"}).assign(variavel=grupo)


def dominio(X):
    n = {c: {"min": float(X[c].min()), "max": float(X[c].max())}
         for c in NUMERICAS if X[c].notna().any()}
    c = {x: sorted(X[x].astype(str).unique().tolist()) for x in CATEGORICAS}
    return n, c


def remunerometro(perfil: dict, artefato: dict) -> dict:
    """Recebe perfil como dict; retorna previsão, faixa de 80% e alertas de domínio."""
    colunas = artefato["atributos"]
    if not isinstance(perfil, dict): raise TypeError("O perfil precisa ser um dicionário.")
    faltantes = [k for k in colunas if k not in perfil]
    if faltantes: raise ValueError(f"Atributos ausentes: {faltantes}")
    x = pd.DataFrame([{k: perfil[k] for k in colunas}], columns=colunas)
    alertas = []
    for c in artefato["dominio_numerico"]:
        v = pd.to_numeric(x.at[0, c], errors="coerce")
        extremos = artefato["dominio_numerico"][c]
        if pd.isna(v): alertas.append(f"{c}: valor ausente ou inválido")
        elif not (extremos["min"] <= v <= extremos["max"]):
            alertas.append(f"{c}: fora do intervalo observado no treino")
        x[c] = pd.to_numeric(x[c], errors="coerce")
    for c in artefato["dominio_categorico"]:
        x[c] = x[c].astype(str)
        if str(x.at[0, c]) not in artefato["dominio_categorico"][c]:
            alertas.append(f"{c}: categoria não vista no treino")
    z = float(artefato["pipeline"].predict(x)[0])
    q10, q90 = artefato["residuos_oof_quantiles_log"]
    return {
        "previsao_reais": float(np.exp(np.clip(z, -18, 18))),
        "faixa_80_reais": [float(np.exp(np.clip(z + q10, -18, 18))),
                           float(np.exp(np.clip(z + q90, -18, 18)))],
        "cobertura_nominal_marginal": 0.8,
        "alertas_fora_dominio": alertas,
        "interpretacao": "Referência de remuneração formal, não salário individual garantido.",
    }


def executar_rem2(abrir_teste=True, permitir_reteste=False, contexto=None):
    ini = time.perf_counter()
    origem, raiz = resolver_caminhos()
    saida = raiz / "modelos"
    saida.mkdir(parents=True, exist_ok=True)
    if abrir_teste and (saida / "rem2_resultados.json").exists() and not permitir_reteste:
        raise RuntimeError("O teste REM2 já foi avaliado (rem2_resultados.json existe). "
                           "Não reabra o teste para seleção. Para rodar só o desenvolvimento, "
                           "use --sem-teste; para reexecução técnica estritamente necessária, "
                           "use --reteste e documente o motivo.")
    print("\n" + "=" * 78)
    print("REMUNERÔMETRO 2.0 — MODELAGEM EXIGIDA NA ENTREGA FINAL")
    print("=" * 78)
    print("RAIS:", origem, "| Produtos:", saida)
    dados = preparar_rem2(carregar_rais() if contexto is None else contexto["dados"].copy())
    if len(dados) != 1_173_463 or dados.cbo.nunique() != 35:
        raise ValueError("Recorte incompatível com o projeto original")
    if contexto is None:
        id_dev, id_teste = train_test_split(np.arange(len(dados)), test_size=.20,
                                            random_state=SEMENTE, shuffle=True)
        ids = np.random.default_rng(SEMENTE).choice(id_dev, size=N_AMOSTRA, replace=False)
    else:
        id_dev, id_teste = contexto["id_dev"], contexto["id_teste"]
        # Preserve exact primary sample from fechamento, not merely a new RNG draw.
        ids = np.asarray(contexto["ids_amostra_principal"], dtype=int)
    amostra = dados.iloc[ids].reset_index(drop=True)
    X = amostra[ATRIBUTOS].copy(); y = amostra.salario.to_numpy(float); ylog = np.log(y)
    cv = list(KFold(n_splits=DOBRAS, shuffle=True, random_state=SEMENTE).split(X))
    hash_ids = hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()
    print(f"Desenvolvimento {len(id_dev):,} | Teste {len(id_teste):,} | Amostra {len(ids):,}")
    print("Hash amostral:", hash_ids)
    if hash_ids != "bd6cd20ae20077dfa3ce6d464a0af45e040436b3de640b5c4fa9733bebbaa788":
        warnings.warn("Hash diferente do ciclo v2 anterior: verificar ordenação ou versão RAIS.")
    print("ATENÇÃO: mesmo hash da v2 não demonstra identidade com a amostra da v1.")

    print("\nETAPA 1 — Grade 5-fold, hiperparâmetros e curva do boosting")
    selecionados, grades, resultados = selecionar_com_bordas(X, ylog, y, cv, saida)
    figura_boost(resultados, saida)
    print("\nETAPA 2 — Regra de 1 DP e decisão antes do teste")
    decisao = escolher_1dp(selecionados, saida)
    escolhido = decisao["modelo"]; params_escolhidos = decisao["params"]

    # Resíduos OOF em LOG: operação inteira só dentro dos 2.000 de treinamento.
    print("\nETAPA 3 — Resíduos OOF em log e intervalo preditivo")
    residuos = np.full(N_AMOSTRA, np.nan)
    for it, iv in cv:
        m = construir(escolhido, params_escolhidos).fit(X.iloc[it], ylog[it])
        residuos[iv] = ylog[iv] - m.predict(X.iloc[iv])
    if not np.isfinite(residuos).all(): raise RuntimeError("Resíduos OOF inválidos")
    q10, q90 = map(float, np.quantile(residuos, [0.1, 0.9]))
    print(f"Quantis OOF residual-log: q10={q10:.5f}; q90={q90:.5f}")
    final = construir(escolhido, params_escolhidos).fit(X, ylog)
    ativos = NUMERICAS_V1 + CATEGORICAS_V1 if escolhido == "ridge_v1" else ATRIBUTOS
    dn, dc = dominio(X[ativos])
    artefato = {
        "pipeline": final, "atributos": ativos,
        "residuos_oof_quantiles_log": [q10, q90],
        "dominio_numerico": dn, "dominio_categorico": dc,
        "modelo": escolhido, "parametros": params_escolhidos,
        "semente": SEMENTE, "n_amostra": N_AMOSTRA,
        "nota": "Faixa residual OOF de 80%; modelo diferente do CQR experimental anterior."}
    joblib.dump(artefato, saida / "rem2_pipeline_residuos.joblib", compress=3)
    pd.DataFrame({"id_na_amostra": np.arange(N_AMOSTRA), "residuo_oof_log": residuos}).to_csv(
        saida / "rem2_residuos_oof_log.csv", index=False, encoding="utf-8-sig")

    print("\nETAPA 4 — Demonstração dos três perfis")
    x_base = {c: float(X[c].median()) for c in NUMERICAS}
    x_base.update({c: str(X[c].mode().iloc[0]) for c in CATEGORICAS})
    exemplos = {
        "tipico": x_base,
        "limite": {**x_base, "idade": dn["idade"]["max"]},
        "fora_dominio": {**x_base, "cbo": "999999"},
    }
    respostas = {}
    for nome, perfil in exemplos.items():
        resposta = remunerometro(perfil, artefato)
        respostas[nome] = {"perfil": perfil, "resultado": resposta}
        print(nome, resposta)
    (saida / "rem2_tres_perfis.json").write_text(
        json.dumps(respostas, ensure_ascii=False, indent=2), encoding="utf-8")

    if not abrir_teste:
        print("\nTESTE NÃO ABERTO (--sem-teste). A decisão e o modelo estão registrados.")
        return

    # O teste é acessado uma única vez após a escolha ter sido registrada.
    print("\nETAPA 5 — Abertura do teste (após congelamento da decisão)")
    Xte = dados.iloc[id_teste][ATRIBUTOS].copy()
    yte = dados.iloc[id_teste].salario.to_numpy(float)
    tab = []
    for nome, r in selecionados.items():
        m = final if nome == escolhido else construir(nome, r["params"]).fit(X, ylog)
        pred = prever_reais(m, Xte)
        tab.append({"modelo": nome, "parametros": json.dumps(r["params"]),
                    "mae_treino": r["mae_treino"], "mae_cv": r["mae_cv"],
                    "dp_cv": r["dp_cv"], "mae_teste": mean_absolute_error(yte, pred),
                    "rmse_teste": np.sqrt(mean_squared_error(yte, pred))})
        print(f"  {nome}: treino R$ {r['mae_treino']:,.2f} | CV R$ {r['mae_cv']:,.2f} | teste R$ {tab[-1]['mae_teste']:,.2f}")
    tabela = pd.DataFrame(tab).sort_values("mae_cv")
    tabela.to_csv(saida / "rem2_tabela_treino_cv_teste.csv", index=False, encoding="utf-8-sig")

    prelog = np.asarray(final.predict(Xte), dtype=float)
    previstos = np.exp(np.clip(prelog, -18, 18))
    inf = np.exp(np.clip(prelog + q10, -18, 18))
    sup = np.exp(np.clip(prelog + q90, -18, 18))
    cobertura = float(np.mean((yte >= inf) & (yte <= sup)))
    largura = float(np.mean(sup - inf))
    print(f"Cobertura observada TESTE: {cobertura:.2%} | largura média R$ {largura:,.2f}")

    perfis = dados.iloc[id_teste][["sexo", "escolaridade"]].copy()
    perfis["real"] = yte; perfis["predito"] = previstos
    perfis["erro"] = previstos - yte
    perfis["erro_abs"] = abs(perfis.erro)
    perfis["ape"] = perfis.erro_abs / np.maximum(yte, 1) * 100
    grupos = pd.concat([erro_grupo(perfis, "sexo"), erro_grupo(perfis, "escolaridade")], ignore_index=True)
    grupos.to_csv(saida / "rem2_erro_por_grupo.csv", index=False, encoding="utf-8-sig")

    print("\nETAPA 6 — Explicabilidade: permutação sobre uma dobra do desenvolvimento")
    it, iv = cv[0]
    modelo_exp = construir(escolhido, params_escolhidos).fit(X.iloc[it], ylog[it])
    pi = permutation_importance(
        modelo_exp, X.iloc[iv], y[iv], n_repeats=5, random_state=SEMENTE,
        scoring=lambda est, xv, yy: -mean_absolute_error(yy, prever_reais(est, xv)), n_jobs=1)
    imp = pd.DataFrame({"atributo": ATRIBUTOS, "delta_mae_reais": pi.importances_mean,
                        "dp": pi.importances_std}).sort_values("delta_mae_reais", ascending=False)
    imp.to_csv(saida / "rem2_importancia_permutacao.csv", index=False, encoding="utf-8-sig")

    resumo = {
        "escolha_antes_teste": decisao, "hash_amostra": hash_ids,
        "n_elegiveis": len(dados), "n_dev": len(id_dev), "n_teste": len(id_teste),
        "quantis_residuos_log": {"q10": q10, "q90": q90},
        "cobertura_teste": cobertura, "largura_media_teste": largura,
        "mae_teste_escolhido": float(mean_absolute_error(yte, previstos)),
        "nota_amostra": "Mesma semente e recorte, mas identidade v1 não comprovada.",
        "nota_teste": "Teste da v1 já consultado historicamente. Esta avaliação não é inteiramente inédita.",
        "nota_domino": "Aviso de fora do domínio não constitui estimador de confiança individual.",
        "fontes": [{"arquivo": p.name, "bytes": p.stat().st_size} for p in arquivos_rais(origem)],
    }
    (saida / "rem2_resultados.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nConcluído em", round(time.perf_counter()-ini, 1), "s. Produtos:", saida)
    print("ATENÇÃO: este protocolo de faixa residual é o exigido; o antigo dashboard CQR continua usando outro artefato.")





# ============================================================
# CAMADA 2 — INTERFACE PROGRAMÁTICA DO REMUNERÔMETRO QUANTÍLICO
# ============================================================

def remunerometro_quantilico(perfil: dict, artefato: dict | None = None) -> dict:
    """Consulta P10/P50/P90 e faixa CQR para um perfil sem retreinar.

    Se artefato=None, carrega o joblib próprio salvo por executar_fechamento.
    Não confundir quantis brutos com limites calibrados, nem a mediana
    prevista com salário garantido ou efeito causal.
    """
    if artefato is None:
        _, raiz = resolver_caminhos()
        caminho = raiz / "modelos" / "fechamento_boost_quantis_cqr.joblib"
        if not caminho.exists():
            raise FileNotFoundError(f"Modelo quantílico não encontrado: {caminho}")
        artefato = joblib.load(caminho)  # somente artefato próprio e confiável
    if not isinstance(perfil, dict):
        raise TypeError("O perfil deve ser um dicionário com atributos profissionais.")
    colunas = artefato["colunas"]
    faltantes = [c for c in colunas if c not in perfil]
    if faltantes:
        raise ValueError(f"Atributos faltantes: {faltantes}")
    X = pd.DataFrame([{c: perfil[c] for c in colunas}], columns=colunas)
    alertas = []
    for c in NUMERICAS:
        X[c] = pd.to_numeric(X[c], errors="coerce")
        if pd.isna(X.at[0, c]):
            alertas.append(f"{c}: valor numérico ausente/inválido")
    for c in CATEGORICAS:
        X[c] = X[c].astype("string").fillna("NA").astype(str)
    p10, p50, p90 = map(float, prever_quantis(artefato["quantis"], X)[0])
    ajuste = float(artefato["ajuste_conformal_reais"])
    inferior = max(0.0, p10 - ajuste)
    superior = max(inferior, p90 + ajuste)
    return {
        "p10_reais": p10, "p50_reais": p50, "p90_reais": p90,
        "faixa_cqr_80_reais": [inferior, superior],
        "ajuste_conformal_reais": ajuste,
        "cobertura_nominal_marginal": 0.80,
        "avisos": alertas + [
            "Quantis condicionais estimados, sem garantia individual ou causal.",
            "O CQR calibra cobertura marginal, não cobertura de cada perfil.",
            "Município e tipologia NÃO integram este modelo salvo."],
    }


# ============================================================
# CAMADA 3 — EXPANSÃO SOCIOECONÔMICA (NÃO CAUSAL)
# ============================================================
# Os diagnósticos abaixo são derivados de previsões quantílicas OOF: não usam
# o conjunto de teste e não treinam novos modelos. A análise territorial
# municipal requer código municipal, indisponível nas previsões OOF salvas;
# pode ser enriquecida com RAIS bruta e tabela EXTERNA de tipologia IBGE.
# A matriz documental é uma agenda de investigação, NÃO entrevistas nem
# material qualitativo coletado.

def _gravar_csv(df: pd.DataFrame, destino: Path):
    df.to_csv(destino, index=False, encoding="utf-8-sig")


def _perfil_grupo(g: pd.DataFrame) -> pd.Series:
    real = pd.to_numeric(g["salario_real"], errors="coerce").to_numpy(float)
    med = pd.to_numeric(g["p50"], errors="coerce").to_numpy(float)
    inf = pd.to_numeric(g["limite_inferior"], errors="coerce").to_numpy(float)
    sup = pd.to_numeric(g["limite_superior"], errors="coerce").to_numpy(float)
    ok = np.isfinite(real) & np.isfinite(med) & np.isfinite(inf) & np.isfinite(sup)
    real, med, inf, sup = real[ok], med[ok], inf[ok], sup[ok]
    if not len(real):
        return pd.Series({"n": 0})
    return pd.Series({
        "n": len(real),
        "salario_p10_observado": float(np.quantile(real, .10)),
        "salario_mediana_observada": float(np.median(real)),
        "salario_p90_observado": float(np.quantile(real, .90)),
        "amplitude_p90_p10_observada": float(np.quantile(real, .90) - np.quantile(real, .10)),
        "razao_p90_p10_observada": float(np.quantile(real, .90) / max(np.quantile(real, .10), .01)),
        "mae_mediana_reais": float(np.mean(np.abs(real - med))),
        "vies_mediana_reais": float(np.mean(med - real)),
        "cobertura_cqr": float(np.mean((real >= inf) & (real <= sup))),
        "largura_media_cqr_reais": float(np.mean(sup - inf)),
    })


def _tabela_grupos(oof: pd.DataFrame, coluna: str, minimo: int) -> pd.DataFrame:
    linhas = []
    for categoria, g in oof.groupby(coluna, dropna=False, sort=True):
        r = _perfil_grupo(g).to_dict()
        r.update({"variavel": coluna, "categoria": str(categoria),
                  "amostra_suficiente": len(g) >= minimo})
        if len(g) < minimo:
            # Evita divulgar quantis e coberturas instáveis em grupos minúsculos.
            for k in list(r):
                if k not in ("n", "variavel", "categoria", "amostra_suficiente"):
                    r[k] = np.nan
        linhas.append(r)
    return pd.DataFrame(linhas)


def _enriquecer_tipologia(dados: pd.DataFrame, tabela: Path) -> pd.DataFrame:
    """Exige CSV: code_muni,tipologia; nunca deduz tipologia por UF."""
    mapa = pd.read_csv(tabela, dtype=str, sep=None, engine="python")
    if not {"code_muni", "tipologia"}.issubset(mapa.columns):
        raise ValueError("CSV de tipologia deve possuir 'code_muni' e 'tipologia'.")
    mapa = mapa[["code_muni", "tipologia"]].copy()
    mapa["code_muni"] = mapa["code_muni"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
    mapa = mapa.dropna(subset=["tipologia"])
    if mapa.code_muni.duplicated().any():
        raise ValueError("A classificação municipal contém code_muni duplicado.")
    z = dados.copy()
    z["code_muni"] = z.municipio.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
    return z.merge(mapa, on="code_muni", how="left", validate="many_to_one")


def executar_expansao(*, tipologia_csv: str | None = None,
                      universo: bool = False, contexto=None,
                      minimo_oof: int = 30, minimo_universo: int = 50):
    """Camada III: OOF quantílico + leitura socioeconômica; sem teste nem treino.

    Padrão: somente lê fechamento_previsoes_cqr_oof.csv existente (2 mil OOF).
    --universo-expansao: lê RAIS para tabelas descritivas do universo dos 35 CBOs.
    --tipologia-csv: enriquece o universo com tipologia real, se fornecida.
    """
    _, raiz = resolver_caminhos()
    saida = raiz / "modelos"
    saida.mkdir(parents=True, exist_ok=True)
    arq = saida / "fechamento_previsoes_cqr_oof.csv"
    if not arq.is_file():
        raise FileNotFoundError(
            f"Falta {arq.name}. Execute antes --camada quantilica (ou use seus produtos anteriores).")
    oof = pd.read_csv(arq, dtype={"cbo": str, "uf": str, "escolaridade": str,
                                  "sexo": str, "raca": str, "natureza": str, "tamanho": str})
    colunas = {"salario_real", "p50", "limite_inferior", "limite_superior",
               "cbo", "uf", "escolaridade", "sexo", "raca", "natureza", "tamanho"}
    ausentes = colunas - set(oof.columns)
    if ausentes:
        raise ValueError(f"Colunas ausentes nas previsões CQR OOF: {sorted(ausentes)}")
    if oof.indice_amostra.duplicated().any() if "indice_amostra" in oof else False:
        raise ValueError("OOF CQR contém índices repetidos: inspecionar previsões antes da expansão.")

    variaveis = ["cbo", "uf", "escolaridade", "sexo", "raca", "natureza", "tamanho"]
    grupos = pd.concat([_tabela_grupos(oof, col, minimo_oof) for col in variaveis],
                       ignore_index=True)
    _gravar_csv(grupos, saida / "expansao_diagnostico_cqr_por_grupo.csv")
    _gravar_csv(grupos.loc[grupos.amostra_suficiente].sort_values(
        ["variavel", "amplitude_p90_p10_observada"], ascending=[True, False]),
        saida / "expansao_heterogeneidade_grupos_suficientes.csv")

    # Heterogeneidade intra-CBO é observacional; não deve ser atribuída ao modelo.
    cbo = grupos.loc[(grupos.variavel == "cbo") & grupos.amostra_suficiente].copy()
    fig, ax = plt.subplots(figsize=(10, max(4.5, .38 * max(len(cbo), 1))))
    if not cbo.empty:
        cbo = cbo.sort_values("amplitude_p90_p10_observada").tail(25)
        ax.barh(cbo.categoria, cbo.amplitude_p90_p10_observada)
    else:
        ax.text(.5, .5, "Nenhum CBO com n suficiente na amostra OOF",
                ha="center", va="center", transform=ax.transAxes)
    ax.set(xlabel="P90 − P10 observado (R$)",
           title="Heterogeneidade salarial intraocupacional — amostra OOF")
    fig.tight_layout()
    fig.savefig(saida / "expansao_dispersao_intra_cbo.png", dpi=180)
    plt.close(fig)

    # Roteiro documental: hipóteses e fontes, não achados qualitativos inventados.
    matriz = pd.DataFrame([
        {"eixo": "Ocupações", "hipotese": "CBO agrega funções e senioridades distintas",
         "evidencia_quantitativa": "Dispersão P90−P10 intra-CBO e cobertura por CBO",
         "fonte_qualitativa_possivel": "Descrições oficiais da CBO; anúncios de vagas",
         "limite": "Sem observação direta de responsabilidades, não atribuir causalidade"},
        {"eixo": "Território", "hipotese": "Inserção urbana e estrutura produtiva se associam à remuneração",
         "evidencia_quantitativa": "Distribuições por UF; por tipologia somente com tabela IBGE real",
         "fonte_qualitativa_possivel": "Metodologia IBGE de classificação territorial; estudos regionais",
         "limite": "UF não substitui município ou tipologia; município RAIS é do estabelecimento"},
        {"eixo": "Escolaridade", "hipotese": "Credenciais distinguem segmentos do emprego formal",
         "evidencia_quantitativa": "Quantis observados, MAE e cobertura por escolaridade",
         "fonte_qualitativa_possivel": "Dicionário RAIS; legislação profissional",
         "limite": "Associação não isola experiência, seleção ou composição ocupacional"},
        {"eixo": "Organização", "hipotese": "Porte e natureza jurídica refletem segmentação institucional",
         "evidencia_quantitativa": "Dispersão e cobertura por tamanho/natureza",
         "fonte_qualitativa_possivel": "Dicionário RAIS; normas de vínculos e categorias jurídicas",
         "limite": "Atributos são proxies; não identificam políticas internas de remuneração"},
    ])
    _gravar_csv(matriz, saida / "expansao_matriz_documental_hipoteses.csv")

    territorios = None
    if tipologia_csv and not universo:
        raise ValueError("--tipologia-csv exige --universo-expansao (o OOF não contém município).")
    if universo:
        print("[EXPANSÃO] Lendo universo da RAIS para análise descritiva; sem retreino/teste.", flush=True)
        dados = contexto["dados"] if contexto is not None else carregar_rais()
        dados = dados.copy()
        dados["municipio"] = dados.municipio.astype(str)
        if tipologia_csv:
            dados = _enriquecer_tipologia(dados, Path(tipologia_csv).expanduser())
        colunas_territorio = ["uf"] + (["tipologia"] if tipologia_csv else [])
        if "uf" not in dados:
            dados["uf"] = dados.municipio.str[:2].map(UF)
        linhas = []
        for group in colunas_territorio:
            for cat, g in dados.groupby(group, dropna=False):
                salarios = g.salario.to_numpy(float)
                registro = {"variavel": group, "categoria": str(cat), "n": len(salarios),
                            "cobertura_classificacao": bool(pd.notna(cat)),
                            "salario_p10": np.nan, "salario_p50": np.nan,
                            "salario_p90": np.nan, "amplitude_p90_p10": np.nan}
                if len(salarios) >= minimo_universo:
                    registro["salario_p10"], registro["salario_p50"], registro["salario_p90"] = (
                        float(v) for v in np.quantile(salarios, [.1, .5, .9]))
                    registro["amplitude_p90_p10"] = registro["salario_p90"] - registro["salario_p10"]
                linhas.append(registro)
        territorios = pd.DataFrame(linhas)
        _gravar_csv(territorios, saida / "expansao_distribuicao_territorial_universo.csv")
        # Estatística municipal observada, sem tipologia imputada nem exposição do indivíduo.
        municipal = dados.groupby("municipio", dropna=False).salario.agg(
            n="size", mediana="median").reset_index().rename(columns={"municipio": "code_muni"})
        municipal.loc[municipal.n < minimo_universo, "mediana"] = np.nan
        _gravar_csv(municipal, saida / "expansao_municipios_agregados.csv")

    manifest = {
        "camada": "expansao_socioeconomica", "fonte_oof": arq.name,
        "n_oof": int(len(oof)), "minimo_grupos_oof": minimo_oof,
        "universo_rais_lido": bool(universo), "tipologia_ibge_fornecida": bool(tipologia_csv),
        "minimo_universo": minimo_universo,
        "interpretacao": "Análise exploratória e agenda documental, não pesquisa qualitativa executada.",
        "limitacoes": [
            "CV OOF n=2000: grupos pequenos suprimidos e distribuição não representa necessariamente todo o universo.",
            "Quantis observados por grupo não são efeitos causais nem quantis condicionais de um único indivíduo.",
            "Cobertura marginal CQR não garante cobertura condicional em CBO/UF/sexo/escolaridade.",
            "O município RAIS corresponde ao estabelecimento; não necessariamente residência ou oferta futura.",
            "Não comparar previsões CQR OOF com métricas do teste REM2 como se fossem pareadas.",
        ],
        "arquivos": ["expansao_diagnostico_cqr_por_grupo.csv",
                     "expansao_heterogeneidade_grupos_suficientes.csv",
                     "expansao_dispersao_intra_cbo.png",
                     "expansao_matriz_documental_hipoteses.csv"] +
                    (["expansao_distribuicao_territorial_universo.csv",
                      "expansao_municipios_agregados.csv"] if universo else []),
    }
    (saida / "expansao_manifesto.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[EXPANSÃO] {len(oof)} previsões OOF; "
          f"{int(grupos.amostra_suficiente.sum())} grupos com n≥{minimo_oof}. Produtos: {saida}")
    return manifest


def verificar_produtos(*, testar_previsao: bool = True) -> dict:
    """Auditoria somente-leitura, sem abrir partição de teste nem reestimar."""
    _, raiz = resolver_caminhos()
    saida = raiz / "modelos"
    esperados = {
        "metodologica": ["rem2_resultados.json", "rem2_tabela_treino_cv_teste.csv",
                          "rem2_pipeline_residuos.joblib", "rem2_grade_cv.csv",
                          "rem2_erro_por_grupo.csv", "rem2_escolha_pre_teste.json"],
        "quantilica": ["fechamento_manifesto.json", "fechamento_previsoes_cqr_oof.csv",
                      "fechamento_boost_quantis_cqr.joblib",
                      "fechamento_estabilidade_amostras.csv"],
        "expansao": ["expansao_manifesto.json", "expansao_diagnostico_cqr_por_grupo.csv",
                     "expansao_matriz_documental_hipoteses.csv"],
    }
    presenca = {}
    for camada, nomes in esperados.items():
        presenca[camada] = {nome: (saida / nome).is_file() and (saida / nome).stat().st_size > 0
                            for nome in nomes}
        print(f"{camada.upper():15s}", sum(presenca[camada].values()), "/", len(nomes),
              "arquivos presentes")
        for nome, ok in presenca[camada].items():
            if not ok: print("  FALTA:", nome)
    if testar_previsao:
        arq = saida / "rem2_pipeline_residuos.joblib"
        tres = saida / "rem2_tres_perfis.json"
        if arq.exists() and tres.exists():
            try:
                artefato = joblib.load(arq)  # carregar apenas artefatos próprios/confiáveis
                perfis = json.loads(tres.read_text(encoding="utf-8"))
                p = perfis["tipico"]["perfil"]
                resultado = remunerometro(p, artefato)
                print("Predição pontual de verificação: R$",
                      round(resultado["previsao_reais"], 2))
            except Exception as exc:
                print("AVISO: falha no teste de predição salvo:", repr(exc))
                presenca["previsao_valida"] = False
            else:
                presenca["previsao_valida"] = True
    return presenca


# ============================================================
# ORQUESTRAÇÃO — UM SCRIPT, TRÊS CAMADAS
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Remunerômetro 2.0 — três camadas sem Parquets intermediários")
    parser.add_argument("--camada", choices=["metodologica", "quantilica", "expansao", "todas"],
                        default="todas", help="Camada a executar (padrão: todas).")
    parser.add_argument("--check", action="store_true",
                        help="Audita produtos existentes sem recalcular nem acessar teste.")
    parser.add_argument("--sem-teste", action="store_true",
                        help="Se precisar recalcular a camada I, não avalia o teste.")
    parser.add_argument("--reteste", action="store_true",
                        help="Reavalia o teste já registrado: somente correção técnica justificada.")
    parser.add_argument("--refazer", action="store_true",
                        help="Refaz produtos existentes da(s) camada(s) escolhida(s).")
    parser.add_argument("--universo-expansao", action="store_true",
                        help="Lê RAIS inteira para expansão territorial; sem modelos/teste.")
    parser.add_argument("--tipologia-csv", type=str, default=None,
                        help="CSV externo com code_muni,tipologia; exige --universo-expansao.")
    # Flags herdadas, mantendo compatibilidade com os comandos anteriores.
    parser.add_argument("--somente-fechamento", action="store_true",
                        help=argparse.SUPPRESS)
    parser.add_argument("--somente-rem2", action="store_true",
                        help=argparse.SUPPRESS)
    args, _ = parser.parse_known_args()
    if args.somente_fechamento and args.somente_rem2:
        parser.error("--somente-fechamento e --somente-rem2 são incompatíveis")
    if args.somente_fechamento: args.camada = "quantilica"
    if args.somente_rem2: args.camada = "metodologica"
    if args.tipologia_csv and not args.universo_expansao:
        parser.error("--tipologia-csv exige --universo-expansao")
    if args.reteste and not args.refazer:
        parser.error("--reteste exige --refazer, com justificativa técnica")
    if args.check:
        verificar_produtos()
        return

    _, raiz = resolver_caminhos()
    pasta = raiz / "modelos"
    pasta.mkdir(parents=True, exist_ok=True)
    executar_quantis = args.camada in {"quantilica", "todas"}
    executar_metodo = args.camada in {"metodologica", "todas"}
    executar_expansao_flag = args.camada in {"expansao", "todas"}
    resultado_rem2 = pasta / "rem2_resultados.json"
    resultado_cqr = pasta / "fechamento_manifesto.json"
    contexto = None

    # Se existirem produtos completos, rodar o comando padrão não destrói saídas.
    if executar_quantis:
        if resultado_cqr.exists() and not args.refazer:
            print("[QUANTÍLICA] Já há fechamento registrado. Preservado (use --refazer se necessário).")
        else:
            contexto = executar_fechamento()

    if executar_metodo:
        if resultado_rem2.exists() and not args.refazer:
            print("[METODOLÓGICA] Avaliação já registrada. Preservada; teste NÃO reaberto.")
        elif resultado_rem2.exists() and args.refazer and not args.sem_teste and not args.reteste:
            raise RuntimeError("Para refazer com teste já registrado, use --refazer --reteste "
                               "e documente a razão; ou --refazer --sem-teste.")
        else:
            executar_rem2(abrir_teste=not args.sem_teste,
                          permitir_reteste=args.reteste, contexto=contexto)

    if executar_expansao_flag:
        manifesto = pasta / "expansao_manifesto.json"
        if manifesto.exists() and not args.refazer and not args.universo_expansao:
            print("[EXPANSÃO] Produtos já registrados. Preservados (use --refazer para atualizar).")
        else:
            executar_expansao(tipologia_csv=args.tipologia_csv,
                              universo=args.universo_expansao, contexto=contexto)
    print("\nConcluído: nenhuma partição de teste foi reaberta sem autorização explícita.")
    print("Nenhum Parquet intermediário criado.")


if __name__ == "__main__":
    main()
