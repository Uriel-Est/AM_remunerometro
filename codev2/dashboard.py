"""Remunerômetro | simulador Gradio de remuneração formal (RAIS 2025).

Independente dos scripts de AED/modelagem e sem leitura da RAIS.

Execução:
    python dashboard.py             # servidor local + navegador
    python dashboard.py --check     # valida o artefato + executa 1 previsão, sem servidor
    python dashboard.py --share     # link temporário público (o PC precisa ficar ligado)

Diretórios: REMUNEROMETRO_MODELOS_DIR, REMUNEROMETRO_OUTPUT_DIR.
Coloque o arquivo .joblib em data/remunerometro/modelos/ ou em modelos/ junto do script.
Apenas carregue .joblib produzido por fonte confiável.
"""
from __future__ import annotations

import argparse
import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import gradio as gr
import sklearn

NOME_MODELO = "fechamento_boost_quantis_cqr.joblib"
COLUNAS = ["idade", "horas", "tempo_emprego", "cbo", "uf", "escolaridade", "cnae_divisao", "natureza", "tamanho"]
CATEGORICAS = ["cbo", "uf", "escolaridade", "cnae_divisao", "natureza", "tamanho"]
ESCOLARIDADE = {"9": "Superior completo", "10": "Mestrado", "11": "Doutorado"}
UF_NOMES = {"AC":"Acre","AL":"Alagoas","AP":"Amapá","AM":"Amazonas","BA":"Bahia","CE":"Ceará","DF":"Distrito Federal","ES":"Espírito Santo","GO":"Goiás","MA":"Maranhão","MT":"Mato Grosso","MS":"Mato Grosso do Sul","MG":"Minas Gerais","PA":"Pará","PB":"Paraíba","PR":"Paraná","PE":"Pernambuco","PI":"Piauí","RJ":"Rio de Janeiro","RN":"Rio Grande do Norte","RS":"Rio Grande do Sul","RO":"Rondônia","RR":"Roraima","SC":"Santa Catarina","SP":"São Paulo","SE":"Sergipe","TO":"Tocantins"}

# Rótulos para a interface; os valores enviados ao estimador permanecem códigos RAIS.
# Classes de tamanho: número de vínculos ativos do estabelecimento em 31/12.
TAMANHO_NOMES = {
    "1": "0 empregados", "2": "1 a 4 empregados", "3": "5 a 9 empregados",
    "4": "10 a 19 empregados", "5": "20 a 49 empregados",
    "6": "50 a 99 empregados", "7": "100 a 249 empregados",
    "8": "250 a 499 empregados", "9": "500 a 999 empregados",
    "10": "1.000 ou mais empregados",
}
# Naturezas verificadas na tabela oficial de códigos; demais valores exibem o código.
NATUREZA_NOMES = {
    "2011": "Empresa pública", "2046": "Sociedade anônima aberta",
    "2054": "Sociedade anônima fechada", "2062": "Sociedade empresária limitada",
    "2143": "Cooperativa", "2240": "Sociedade simples limitada",
    "3999": "Associação privada", "3069": "Fundação privada",
}
# CNAE 2.0: divisões mais frequentes no recorte, descrições resumidas.
CNAE_NOMES = {
    "62": "Serviços de tecnologia da informação",
    "63": "Serviços de informação",
    "64": "Serviços financeiros", "65": "Seguros e previdência complementar",
    "66": "Atividades auxiliares dos serviços financeiros",
    "69": "Atividades jurídicas, contabilidade e auditoria",
    "70": "Sedes de empresas e consultoria em gestão",
    "82": "Serviços de escritório e apoio administrativo",
    "84": "Administração pública, defesa e seguridade social",
    "85": "Educação", "86": "Atividades de atenção à saúde humana",
    "46": "Comércio por atacado", "47": "Comércio varejista",
    "61": "Telecomunicações", "72": "Pesquisa e desenvolvimento científico",
}
CBO_NOMES = {
    "212405": "Analista de desenvolvimento de sistemas",
    "212420": "Analista de suporte computacional",
    "212205": "Engenheiro de aplicativos em computação",
    "252205": "Auditor (contadores e afins)",
}

def rotulo_codigo(valor, dicionario, prefixo="Código"):
    valor = str(valor)
    descricao = dicionario.get(valor)
    return f"{descricao} ({valor})" if descricao else f"{prefixo} {valor} — descrição não cadastrada"



def localizar_modelos() -> Path:
    if os.getenv("REMUNEROMETRO_MODELOS_DIR"):
        return Path(os.environ["REMUNEROMETRO_MODELOS_DIR"]).expanduser().resolve()
    if os.getenv("REMUNEROMETRO_OUTPUT_DIR"):
        return (Path(os.environ["REMUNEROMETRO_OUTPUT_DIR"]).expanduser() / "modelos").resolve()
    aqui = Path(__file__).resolve().parent
    candidatos = [
        aqui / "modelos", aqui / "data" / "remunerometro" / "modelos",
        Path.home() / "data" / "remunerometro" / "modelos",
    ]
    for pai in (aqui, *list(aqui.parents)[:5]):
        candidatos.append(pai / "data" / "remunerometro" / "modelos")
    for caminho in candidatos:
        if (caminho / NOME_MODELO).is_file():
            return caminho.resolve()
    return candidatos[0]


@lru_cache(maxsize=2)
def carregar_pacote(path: str, mtime_ns: int):
    # Atenção: joblib não é formato seguro para artefatos de origem desconhecida.
    pacote = joblib.load(path)
    if not isinstance(pacote, dict):
        raise ValueError("O artefato final não contém um dicionário CQR.")
    exigidos = {"quantis", "ajuste_conformal_reais", "colunas"}
    if not exigidos.issubset(pacote):
        raise ValueError(f"Faltam chaves do artefato: {exigidos - set(pacote)}")
    if list(pacote["colunas"]) != COLUNAS:
        raise ValueError(f"Colunas incompatíveis no artefato: {pacote['colunas']}")
    if not all(q in pacote["quantis"] for q in (0.10, 0.50, 0.90)):
        raise ValueError("O artefato precisa conter os quantis 0.10, 0.50 e 0.90.")
    if not np.isfinite(float(pacote["ajuste_conformal_reais"])):
        raise ValueError("Correção conformal inválida.")
    return pacote


def modelos_e_categorias():
    if sklearn.__version__ != "1.7.2":
        raise RuntimeError(
            f"scikit-learn {sklearn.__version__} encontrado; este modelo foi salvo com "
            "scikit-learn 1.7.2. Execute: python -m pip install scikit-learn==1.7.2 "
            "no mesmo ambiente do dashboard."
        )
    pasta = localizar_modelos()
    arquivo = pasta / NOME_MODELO
    if not arquivo.is_file():
        raise FileNotFoundError(
            f"Arquivo ausente: {arquivo}. Defina REMUNEROMETRO_MODELOS_DIR "
            "para o diretório que contém o modelo final."
        )
    pacote = carregar_pacote(str(arquivo), arquivo.stat().st_mtime_ns)
    estimador = pacote["quantis"][0.50]
    cat = estimador.named_steps["pre"].named_transformers_["cat"]
    categorias = {
        col: sorted(str(v) for v in valores if str(v) != "NA")
        for col, valores in zip(CATEGORICAS, cat.categories_)
    }
    if any(not categorias.get(c) for c in CATEGORICAS):
        raise ValueError("Categorias não recuperadas do pré-processador do modelo.")
    return pasta, pacote, categorias


def formatar_reais(valor):
    return "R$ " + f"{float(valor):,.2f}".replace(",", "§").replace(".", ",").replace("§", ".")


def estimar(perfil, pacote):
    linha = pd.DataFrame([perfil], columns=COLUNAS)
    pred = np.array([float(pacote["quantis"][q].predict(linha)[0]) for q in (0.10, 0.50, 0.90)])
    if not np.isfinite(pred).all():
        raise ValueError("A previsão não retornou valores finitos.")
    # Mesma convenção usada no dashboard anterior.
    p10, p50, p90 = np.maximum(np.sort(pred), 0.0)
    ajuste = float(pacote["ajuste_conformal_reais"])
    baixo = max(0.0, float(p10) - ajuste)
    alto = max(baixo, float(p90) + ajuste)
    return baixo, float(p50), alto, float(p10), float(p90)


def grafico_intervalo(baixo, medio, alto):
    margem = max((alto - baixo) * 0.2, 900.0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[baixo, alto], y=[0, 0], mode="lines+markers",
        line=dict(color="#C17C53", width=16), marker=dict(color="#C17C53", size=12),
        name="Intervalo calibrado", hovertemplate="R$ %{x:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[medio], y=[0], mode="markers+text",
        marker=dict(color="#183D53", size=19, symbol="diamond"),
        text=["Mediana"], textposition="top center", name="P50",
        hovertemplate="Mediana: R$ %{x:,.0f}<extra></extra>"))
    fig.update_layout(height=235, margin=dict(l=15,r=15,t=45,b=35),
        xaxis=dict(title="Remuneração nominal de dezembro (R$)",
                   range=[max(0,baixo-margem), alto+margem], tickprefix="R$ "),
        yaxis=dict(visible=False, range=[-0.4,0.55]), showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def leitura_manifesto(pasta):
    caminho = pasta / "fechamento_manifesto.json"
    if not caminho.exists():
        return {}
    with caminho.open(encoding="utf-8") as f:
        return json.load(f)


def opcoes(valores, func=lambda v: v):
    return [(func(v), v) for v in valores]


def padrao(valores, escolhido):
    return escolhido if escolhido in valores else valores[0]


def interface():
    pasta, pacote, categorias = modelos_e_categorias()
    manifesto = leitura_manifesto(pasta)
    audit_file = pasta / "fechamento_auditoria_grupos.csv"
    auditoria = pd.read_csv(audit_file, dtype={"categoria":"string"}) if audit_file.exists() else pd.DataFrame()

    def fazer_previsao(cbo, uf, escolaridade, idade, horas, tempo, cnae, natureza, tamanho):
        perfil = {"cbo":str(cbo), "uf":str(uf), "escolaridade":str(escolaridade),
                  "idade":float(idade), "horas":float(horas), "tempo_emprego":float(tempo),
                  "cnae_divisao":str(cnae), "natureza":str(natureza), "tamanho":str(tamanho)}
        baixo, meio, alto, q10, q90 = estimar(perfil, pacote)
        texto = (f"### {formatar_reais(baixo)} a {formatar_reais(alto)}\n"
                 f"**Mediana estimada:** {formatar_reais(meio)}  \n"
                 f"**Faixa preditiva conformal calibrada (cobertura nominal marginal de 80%).**  \n"
                 f"Quantis brutos P10–P90: {formatar_reais(q10)} a {formatar_reais(q90)}. "
                 f"Ajuste conformal: {formatar_reais(pacote['ajuste_conformal_reais'])}.\n\n"
                 "*Não é garantia para este perfil específico. A validação apontou menor "
                 "cobertura nas remunerações extremas.*")
        return texto, grafico_intervalo(baixo, meio, alto)

    grupos = {
        "cbo":"Ocupação (CBO)", "uf":"UF", "escolaridade":"Escolaridade",
        "natureza":"Natureza jurídica", "tamanho":"Tamanho do estabelecimento",
        "sexo":"Sexo (somente auditoria)", "raca":"Raça/cor (somente auditoria)",
        "faixa_observada":"Faixa salarial observada (análise posterior)"
    }
    disponiveis = {c:rotulo for c,rotulo in grupos.items()
                   if not auditoria.empty and c in auditoria["atributo"].astype(str).unique()}

    def atualizar_auditoria(atributo):
        d = auditoria[(auditoria["atributo"] == atributo) &
            (auditoria["modelo"].astype(str) == "boost_quantílico_CQR")].copy()
        d["n"] = pd.to_numeric(d["n"],errors="coerce")
        d = d[d["n"] >= 25].sort_values("n", ascending=False)
        if d.empty:
            return None, pd.DataFrame({"Aviso":["Não há grupos com n ≥ 25"]})
        d["cobertura_percentual"] = pd.to_numeric(d["cobertura"], errors="coerce")*100
        fig = go.Figure(go.Bar(x=d["categoria"].astype(str),y=d["cobertura_percentual"],marker_color="#C17C53"))
        fig.add_hline(y=80,line_dash="dash",line_color="#183D53")
        fig.update_layout(height=350, yaxis=dict(title="Cobertura (%)",range=[0,100]),
            xaxis_title=grupos.get(atributo,atributo), margin=dict(l=5,r=10,t=20,b=35))
        cols = [c for c in ["categoria","n","cobertura_percentual","largura_media","mae","vies"] if c in d.columns]
        return fig, d[cols].round(2).rename(columns={"categoria":"Categoria", "n":"Vínculos",
            "cobertura_percentual":"Cobertura (%)", "largura_media":"Largura média (R$)",
            "mae":"MAE (R$)", "vies":"Viés (R$)"})

    css = """.gradio-container{max-width:1150px!important} .hero{padding:22px;border-radius:14px;background:#173449;color:white}
    .hero h1{color:white;font-size:2rem;margin:0} .hero p{color:#d8e1e7;margin:8px 0 0}"""
    with gr.Blocks(title="Remunerômetro | RAIS 2025") as app:
        gr.HTML("<div class='hero'><h1>Remunerômetro</h1>"
                "<p>Faixas salariais estimadas · vínculos formais · RAIS 2025</p></div>")
        with gr.Tabs():
            with gr.Tab("Simulador salarial"):
                gr.Markdown("Informe um perfil. Os campos são preditores **reais do modelo treinado**; "
                            "sexo e raça/cor não foram usados na predição.")
                if len(categorias["cbo"]) < 35:
                    gr.Markdown(f"> **Atenção:** o universo tem 35 CBOs, mas apenas "
                                f"{len(categorias['cbo'])} estão representados no ajuste final. "
                                "Para evitar perfis não vistos, somente esses códigos são oferecidos.")
                with gr.Row():
                    cbo = gr.Dropdown(opcoes(categorias["cbo"], lambda v: rotulo_codigo(v, CBO_NOMES, "CBO")),
                        value=padrao(categorias["cbo"], "212405"), label="CBO", interactive=True)
                    uf = gr.Dropdown(opcoes(categorias["uf"], lambda v:f"{v} — {UF_NOMES.get(v,v)}"),
                        value=padrao(categorias["uf"],"SP"), label="UF do estabelecimento")
                    escolaridade = gr.Dropdown(opcoes(categorias["escolaridade"],
                        lambda v:f"{v} — {ESCOLARIDADE.get(v,'Código RAIS')}"),
                        value=padrao(categorias["escolaridade"],"9"),label="Escolaridade")
                with gr.Row():
                    idade = gr.Slider(minimum=14, maximum=100,value=35,step=1,label="Idade (anos)")
                    horas = gr.Slider(minimum=1,maximum=80,value=40,step=1,label="Horas contratadas por semana")
                    tempo = gr.Number(value=36,minimum=0,maximum=720,precision=1,label="Tempo no emprego (meses)")
                with gr.Row():
                    cnae = gr.Dropdown(opcoes(categorias["cnae_divisao"], lambda v:rotulo_codigo(v, CNAE_NOMES, "Divisão CNAE")),
                        value=padrao(categorias["cnae_divisao"],"62"),label="Divisão CNAE")
                    natureza = gr.Dropdown(opcoes(categorias["natureza"],lambda v:rotulo_codigo(v, NATUREZA_NOMES) ),
                        value=padrao(categorias["natureza"],"2062"),label="Natureza jurídica")
                    tamanho = gr.Dropdown(opcoes(categorias["tamanho"],lambda v:rotulo_codigo(v, TAMANHO_NOMES) ),
                        value=padrao(categorias["tamanho"],"10"),label="Tamanho do estabelecimento (empregados ativos)")
                with gr.Accordion("Entenda os campos e códigos", open=False):
                    gr.Markdown(
                        "**Tamanho do estabelecimento** é a faixa de vínculos ativos em 31/12; "
                        "não é a classificação de micro/pequena empresa por faturamento. "
                        "**Natureza jurídica** identifica o tipo legal do empregador. "
                        "**CNAE** corresponde à atividade econômica principal do estabelecimento. "
                        "**CBO** identifica a ocupação registrada, não a formação acadêmica. "
                        "Descrições não cadastradas permanecem identificadas pelo código, "
                        "sem supor um significado."
                    )
                botao = gr.Button("Estimar faixa salarial", variant="primary")
                resultado = gr.Markdown("Clique em **Estimar faixa salarial** para consultar o modelo.")
                figura = gr.Plot(label="Faixa estimada")
                botao.click(fazer_previsao, inputs=[cbo,uf,escolaridade,idade,horas,tempo,cnae,natureza,tamanho],
                            outputs=[resultado,figura],show_progress="minimal")
            with gr.Tab("Validação e diagnóstico"):
                gr.Markdown(f"### Cobertura observada (CV): "
                    f"{100*float(manifesto.get('cqr_cobertura_oof', 0.7925)):.2f}%\n"
                    f"**Largura média da faixa:** "
                    f"{formatar_reais(manifesto.get('cqr_largura_media_oof', 11478.11))}  \n"
                    f"**MAE da mediana:** "
                    f"{formatar_reais(manifesto.get('cqr_mae_mediana_oof',4073.63))}\n\n"
                    "*Validação cruzada, não teste independente. Cobertura nominal de 80% é marginal.*")
                if disponiveis:
                    escolha = gr.Dropdown(opcoes(list(disponiveis),lambda c:disponiveis[c]),
                        value=next(iter(disponiveis)),label="Auditoria por grupo")
                    grafico_aud = gr.Plot(label="Cobertura por grupo")
                    tabela_aud = gr.Dataframe(label="Tabela de auditoria",interactive=False)
                    escolha.change(atualizar_auditoria,inputs=escolha,outputs=[grafico_aud,tabela_aud])
                    app.load(atualizar_auditoria,inputs=escolha,outputs=[grafico_aud,tabela_aud])
                else:
                    gr.Markdown("Auditoria não disponível: arquivo opcional ausente ou sem grupos.")
            with gr.Tab("Metodologia"):
                gr.Markdown("""### O que significa a faixa salarial?
O Remunerômetro combina **três modelos quantílicos** (P10, P50 e P90)
com **regressão quantílica conformalizada (CQR)**. A faixa é calibrada para
cobertura **marginal nominal de 80%**, não para afirmar que um indivíduo
específico tem 80% de probabilidade de receber salário dentro dela.

A validação observou cobertura geral próxima da nominal, mas pior nos extremos.
O modelo utiliza **CBO, UF do estabelecimento, escolaridade, CNAE, natureza
jurídica, tamanho do estabelecimento, idade, jornada e tempo no vínculo**.
Não utiliza sexo, raça/cor nem município individual.

**População de referência:** vínculos formais da RAIS 2025 nos 35 CBOs selecionados.
Não cobre adequadamente consultores PJ ou profissionais autônomos.
O ajuste final utiliza 1.600 vínculos e a calibração, 400 vínculos.

**Reprodutibilidade:** aplicativo sem acesso aos microdados da RAIS;
carrega somente o modelo final e arquivos de diagnóstico.
""")
    return app, css


def checar():
    pasta, pacote, categorias = modelos_e_categorias()
    perfil = {"idade":35.,"horas":40.,"tempo_emprego":36.,
              **{c:padrao(categorias[c],p) for c,p in {"cbo":"212405","uf":"SP",
                  "escolaridade":"9","cnae_divisao":"62","natureza":"2062","tamanho":"10"}.items()}}
    print("Artefato:",pasta/NOME_MODELO,flush=True)
    print("Categorias CBO no ajuste:",len(categorias["cbo"]),flush=True)
    print("Perfil:",perfil,flush=True)
    baixo,meio,alto,_,_ = estimar(perfil,pacote)
    print("TESTE DE INFERÊNCIA OK:",formatar_reais(baixo),"até",formatar_reais(alto),
          "| mediana",formatar_reais(meio),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true",help="Testa uma previsão antes de iniciar a interface")
    parser.add_argument("--share",action="store_true",help="Cria link temporário público; requer máquina ligada")
    parser.add_argument("--port",type=int,default=7860)
    args = parser.parse_args()
    try:
        if args.check:
            checar()
        else:
            # Verifica a inferência ANTES de subir o servidor web.
            checar()
            print("Construindo interface...", flush=True)
            app, css = interface()
            print(f"Abra http://127.0.0.1:{args.port} no navegador", flush=True)
            app.launch(server_name="127.0.0.1", server_port=args.port,
                       share=args.share, inbrowser=True, show_error=True, css=css)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(1, f"ERRO: {exc}\n")
