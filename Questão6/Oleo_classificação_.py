"""
PMC para classificacao binaria de oleo.

O que o script faz:
1. Usa os dados de treinamento digitados em DADOS_TREINAMENTO.
2. Executa exatamente 2 treinamentos com pesos e bias iniciais aleatorios
   entre 0 e 1, usando sementes diferentes.
3. Usa parada por paciencia = 6 e maximo de 200 epocas.
4. Salva tabelas com pesos, bias, epocas e classificacao das novas amostras.

Para alterar os dados, edite DADOS_TREINAMENTO e AMOSTRAS_NOVAS logo abaixo.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


# ============================================================
# CONFIGURACOES - MUDE AQUI
# ============================================================

PASTA_RESULTADOS = Path("resultados_classificacao_pmc")

CAMADAS_OCULTAS = (5,)
TREINAMENTOS = 2            
EPOCAS_MAX = 200           
PACIENCIA = 6              
TAXA_APRENDIZADO = 0.03
MIN_DELTA = 1e-8

# Sementes diferentes garantem pesos iniciais diferentes nos 2 treinamentos.
SEEDS = [14, 6]

# Coloque aqui os dados de treinamento: [x1, x2, x3, classe].
# classe C1 = -1, classe C2 = +1.
DADOS_TREINAMENTO = [
    [-0.6508, 0.1097, 4.0009, -1],
    [-1.4492, 0.8896, 4.4005, -1],
    [2.0850, 0.6876, 12.0710, -1],
    [0.2626, 1.1476, 7.7985, 1],
    [0.6418, 1.0234, 7.0427, 1],
    [0.2569, 0.6730, 8.3265, -1],
    [1.1155, 0.6043, 7.4446, 1],
    [0.0914, 0.3399, 7.0677, -1],
    [0.0121, 0.5256, 4.6316, 1],
    [-0.0429, 0.4660, 5.4323, 1],
    [0.4340, 0.6870, 8.2287, -1],
    [0.2735, 1.0287, 7.1934, 1],
    [0.4839, 0.4851, 7.4850, -1],
    [0.4089, -0.1267, 5.5019, -1],
    [1.4391, 0.1614, 8.5843, -1],
    [-0.9115, -0.1973, 2.1962, -1],
    [0.3654, 1.0475, 7.4858, 1],
    [0.2144, 0.7515, 7.1699, 1],
    [0.2013, 1.0014, 6.5489, 1],
    [0.6483, 0.2183, 5.8991, 1],
    [-0.1147, 0.2242, 7.2435, -1],
    [-0.7970, 0.8795, 3.8762, 1],
    [-1.0625, 0.6366, 2.4707, 1],
    [0.5307, 0.1285, 5.6883, 1],
    [-1.2200, 0.7777, 1.7252, 1],
    [0.3957, 0.1076, 5.6623, -1],
    [-0.1013, 0.5989, 7.1812, -1],
    [2.4482, 0.9455, 11.2095, 1],
    [2.0149, 0.6192, 10.9263, -1],
    [0.2012, 0.2611, 5.4631, 1],
]

# Coloque aqui as novas amostras: [x1, x2, x3].
AMOSTRAS_NOVAS = [
    [-0.3565, 0.0620, 5.9891],
    [-0.7842, 1.1267, 5.5912],
    [0.3012, 0.5611, 5.8234],
    [0.7757, 1.0648, 8.0677],
    [0.1570, 0.8028, 6.3040],
    [-0.7014, 1.0316, 3.6005],
    [0.3748, 0.1536, 6.1537],
    [-0.6920, 0.9404, 4.4058],
    [-1.3970, 0.7141, 4.9263],
    [-1.8842, -0.2805, 1.2548],
]


# ============================================================
# PREPARACAO DOS DADOS
# ============================================================


def ler_dados_treinamento() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    df = pd.DataFrame(DADOS_TREINAMENTO, columns=["x1", "x2", "x3", "classe"])

    X = df[["x1", "x2", "x3"]].to_numpy(dtype=float)
    y = df["classe"].to_numpy(dtype=float)
    y = np.where(y >= 0, 1, -1)
    df["classe"] = y

    return X, y, df


def ajustar_normalizacao(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    media = X.mean(axis=0)
    desvio = X.std(axis=0)
    desvio[desvio == 0] = 1.0
    return media, desvio


def normalizar(X: np.ndarray, media: np.ndarray, desvio: np.ndarray) -> np.ndarray:
    return (X - media) / desvio


# ============================================================
# PMC
# ============================================================


class PMC:
    def __init__(self, n_entradas: int, camadas_ocultas: tuple[int, ...], seed: int):
        rng = np.random.default_rng(seed)
        tamanhos = [n_entradas, *camadas_ocultas, 1]

        self.pesos = []
        self.bias = []
        for origem, destino in zip(tamanhos[:-1], tamanhos[1:]):
            self.pesos.append(rng.uniform(0.0, 1.0, size=(origem, destino)))
            self.bias.append(rng.uniform(0.0, 1.0, size=(1, destino)))

    def copiar_parametros(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        return [w.copy() for w in self.pesos], [b.copy() for b in self.bias]

    def restaurar_parametros(self, parametros: tuple[list[np.ndarray], list[np.ndarray]]) -> None:
        pesos, bias = parametros
        self.pesos = [w.copy() for w in pesos]
        self.bias = [b.copy() for b in bias]

    def forward(self, X: np.ndarray) -> list[np.ndarray]:
        ativacoes = [X]
        a = X
        for w, b in zip(self.pesos, self.bias):
            a = np.tanh(a @ w + b)
            ativacoes.append(a)
        return ativacoes

    def saida(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[-1].ravel()

    def classe(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.saida(X) >= 0, 1, -1)

    def treinar_epoca(self, X: np.ndarray, y: np.ndarray, taxa: float) -> None:
        y_coluna = y.reshape(-1, 1)
        ativacoes = self.forward(X)

        delta = (2.0 / len(X)) * (ativacoes[-1] - y_coluna)
        delta = delta * (1.0 - ativacoes[-1] ** 2)

        for i in range(len(self.pesos) - 1, -1, -1):
            grad_w = ativacoes[i].T @ delta
            grad_b = delta.sum(axis=0, keepdims=True)

            if i > 0:
                delta_anterior = (delta @ self.pesos[i].T) * (1.0 - ativacoes[i] ** 2)
            else:
                delta_anterior = None

            self.pesos[i] -= taxa * grad_w
            self.bias[i] -= taxa * grad_b

            if delta_anterior is not None:
                delta = delta_anterior


def calcular_metricas(modelo: PMC, X: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    saida = modelo.saida(X)
    classes = np.where(saida >= 0, 1, -1)
    mse = float(np.mean((y - saida) ** 2))
    acuracia = float(np.mean(classes == y))
    erros = int(np.sum(classes != y))
    return mse, acuracia, erros


def nomes_camadas(n_entradas: int, camadas_ocultas: tuple[int, ...]) -> list[list[str]]:
    nomes = [[f"x{i + 1}" for i in range(n_entradas)]]
    for indice, qtd in enumerate(camadas_ocultas, start=1):
        nomes.append([f"h{indice}_{j + 1}" for j in range(qtd)])
    nomes.append(["saida"])
    return nomes


def parametros_para_tabela(
    parametros: tuple[list[np.ndarray], list[np.ndarray]],
    treinamento: int,
    momento: str,
    n_entradas: int,
    camadas_ocultas: tuple[int, ...],
) -> pd.DataFrame:
    pesos, bias = parametros
    nomes = nomes_camadas(n_entradas, camadas_ocultas)
    linhas = []

    for camada, (w, b) in enumerate(zip(pesos, bias), start=1):
        origem = nomes[camada - 1]
        destino = nomes[camada]

        for i, nome_origem in enumerate(origem):
            for j, nome_destino in enumerate(destino):
                linhas.append({
                    "treinamento": treinamento,
                    "momento": momento,
                    "camada": camada,
                    "tipo": "peso",
                    "origem": nome_origem,
                    "destino": nome_destino,
                    "valor": w[i, j],
                })

        for j, nome_destino in enumerate(destino):
            linhas.append({
                "treinamento": treinamento,
                "momento": momento,
                "camada": camada,
                "tipo": "bias",
                "origem": "bias",
                "destino": nome_destino,
                "valor": b[0, j],
            })

    return pd.DataFrame(linhas)


def salvar_grafico_png(
    caminho: Path,
    titulo: str,
    series: list[tuple[str, list[float] | np.ndarray]],
    eixo_y: str,
    y_min: float | None = None,
    y_max: float | None = None,
    linha_zero: bool = False,
) -> None:
    largura, altura = 820, 460
    margem_esq, margem_dir = 70, 25
    margem_topo, margem_base = 55, 80
    plot_w = largura - margem_esq - margem_dir
    plot_h = altura - margem_topo - margem_base
    cores = ["#2563eb", "#dc2626", "#16a34a", "#9333ea"]

    valores = [float(v) for _, s in series for v in s]
    if y_min is None:
        y_min = min(valores)
    if y_max is None:
        y_max = max(valores)
    if y_min == y_max:
        y_min -= 1
        y_max += 1

    n = max(len(s) for _, s in series)
    imagem = Image.new("RGB", (largura, altura), "white")
    desenho = ImageDraw.Draw(imagem)
    try:
        fonte = ImageFont.truetype("arial.ttf", 13)
        fonte_titulo = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        fonte = ImageFont.load_default()
        fonte_titulo = fonte

    def sx(i: int) -> float:
        return margem_esq + (i / max(n - 1, 1)) * plot_w

    def sy(v: float) -> float:
        return margem_topo + ((y_max - v) / (y_max - y_min)) * plot_h

    desenho.text((largura / 2, 25), titulo, fill="#111827", font=fonte_titulo, anchor="mm")

    for i in range(6):
        valor = y_min + (y_max - y_min) * i / 5
        y = sy(valor)
        desenho.line((margem_esq, y, largura - margem_dir, y), fill="#e5e7eb", width=1)
        desenho.text((margem_esq - 8, y), f"{valor:.2f}", fill="#111827", font=fonte, anchor="rm")

    if linha_zero and y_min < 0 < y_max:
        y = sy(0)
        for x in range(margem_esq, largura - margem_dir, 14):
            desenho.line((x, y, x + 8, y), fill="#111827", width=1)

    desenho.line((margem_esq, altura - margem_base, largura - margem_dir, altura - margem_base), fill="#111827", width=1)
    desenho.line((margem_esq, margem_topo, margem_esq, altura - margem_base), fill="#111827", width=1)
    desenho.text((margem_esq, margem_topo - 18), eixo_y, fill="#111827", font=fonte, anchor="lm")
    desenho.text((largura / 2, altura - 25), "Epoca / amostra", fill="#111827", font=fonte, anchor="mm")

    for indice, (nome, valores_serie) in enumerate(series):
        cor = cores[indice % len(cores)]
        pontos = [(sx(i), sy(float(v))) for i, v in enumerate(valores_serie)]
        desenho.line(pontos, fill=cor, width=3, joint="curve")
        leg_x = margem_esq + indice * 190
        leg_y = altura - 52
        desenho.line((leg_x, leg_y, leg_x + 28, leg_y), fill=cor, width=3)
        desenho.text((leg_x + 35, leg_y), nome, fill="#111827", font=fonte, anchor="lm")

    imagem.save(caminho)


# ============================================================
# TREINAMENTO E RELATORIO
# ============================================================


def treinar_rede(
    X: np.ndarray,
    y: np.ndarray,
    numero_treinamento: int,
    seed: int,
) -> dict:
    modelo = PMC(X.shape[1], CAMADAS_OCULTAS, seed)

    parametros_iniciais = modelo.copiar_parametros()
    melhor_parametros = modelo.copiar_parametros()
    melhor_mse = np.inf
    melhor_epoca = 0
    sem_melhora = 0
    historico = []
    criterio_parada = "limite de epocas"

    for epoca in range(1, EPOCAS_MAX + 1):
        modelo.treinar_epoca(X, y, TAXA_APRENDIZADO)
        mse, acuracia, erros = calcular_metricas(modelo, X, y)

        historico.append({
            "treinamento": numero_treinamento,
            "epoca": epoca,
            "mse": mse,
            "acuracia": acuracia,
            "erros": erros,
        })

        if mse < melhor_mse - MIN_DELTA:
            melhor_mse = mse
            melhor_epoca = epoca
            melhor_parametros = modelo.copiar_parametros()
            sem_melhora = 0
        else:
            sem_melhora += 1

        if sem_melhora >= PACIENCIA:
            criterio_parada = "paciencia"
            break

    modelo.restaurar_parametros(melhor_parametros)
    mse, acuracia, erros = calcular_metricas(modelo, X, y)

    return {
        "treinamento": numero_treinamento,
        "seed": seed,
        "modelo": modelo,
        "historico": pd.DataFrame(historico),
        "pesos_iniciais": parametros_para_tabela(
            parametros_iniciais, numero_treinamento, "inicial", X.shape[1], CAMADAS_OCULTAS
        ),
        "pesos_finais": parametros_para_tabela(
            modelo.copiar_parametros(), numero_treinamento, "final", X.shape[1], CAMADAS_OCULTAS
        ),
        "epocas_treinadas": len(historico),
        "melhor_epoca": melhor_epoca,
        "criterio_parada": criterio_parada,
        "mse_treinamento": mse,
        "acuracia_treinamento": acuracia,
        "erros_treinamento": erros,
    }


def classificar_amostras(
    resultados: list[dict],
    media: np.ndarray,
    desvio: np.ndarray,
) -> pd.DataFrame:
    X_novo = np.array(AMOSTRAS_NOVAS, dtype=float)
    X_novo_norm = normalizar(X_novo, media, desvio)

    df = pd.DataFrame(X_novo, columns=["x1", "x2", "x3"])
    df.insert(0, "amostra", np.arange(1, len(df) + 1))

    for resultado in resultados:
        numero = resultado["treinamento"]
        modelo = resultado["modelo"]
        saida = modelo.saida(X_novo_norm)
        classes = np.where(saida >= 0, 1, -1)

        df[f"saida_treinamento_{numero}"] = saida
        df[f"classe_treinamento_{numero}"] = classes

    return df


def salvar_graficos(resultados: list[dict], classificacao: pd.DataFrame) -> None:
    series_mse = [
        (f"Treinamento {r['treinamento']}", r["historico"]["mse"].to_numpy())
        for r in resultados
    ]
    series_acuracia = [
        (f"Treinamento {r['treinamento']}", r["historico"]["acuracia"].to_numpy())
        for r in resultados
    ]
    series_saidas = [
        (
            f"Treinamento {r['treinamento']}",
            classificacao[f"saida_treinamento_{r['treinamento']}"].to_numpy(),
        )
        for r in resultados
    ]

    salvar_grafico_png(PASTA_RESULTADOS / "grafico_mse.png", "EQM por epoca", series_mse, "EQM", y_min=0)
    salvar_grafico_png(
        PASTA_RESULTADOS / "grafico_acuracia.png",
        "Acuracia por epoca",
        series_acuracia,
        "Acuracia",
        y_min=0,
        y_max=1,
    )
    salvar_grafico_png(
        PASTA_RESULTADOS / "grafico_saidas_amostras.png",
        "Saidas das novas amostras",
        series_saidas,
        "Saida PMC",
        y_min=-1.1,
        y_max=1.1,
        linha_zero=True,
    )


def salvar_relatorio(
    resumo: pd.DataFrame,
    pesos_finais: pd.DataFrame,
    classificacao: pd.DataFrame,
) -> None:
    texto = f"""
CLASSIFICACAO PMC - OLEO
========================

a) Foram executados {TREINAMENTOS} treinamentos da PMC.
   Os pesos e bias iniciais foram gerados aleatoriamente entre 0 e 1.
   Sementes usadas: {SEEDS}

b) Resumo dos treinamentos:
{resumo.to_string(index=False)}

Pesos e bias finais das duas redes:
{pesos_finais.to_string(index=False)}

c) Classificacao das novas amostras:
{classificacao.to_string(index=False)}

Graficos salvos:
grafico_mse.png
grafico_acuracia.png
grafico_saidas_amostras.png

Convencao:
C1 = -1
C2 = +1

Criterio de parada:
paciencia = {PACIENCIA} epocas sem melhora do EQM, ou maximo de {EPOCAS_MAX} epocas.
"""
    (PASTA_RESULTADOS / "resposta_para_relatorio.txt").write_text(texto.strip(), encoding="utf-8")


def main() -> None:
    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

    X, y, df_treino = ler_dados_treinamento()
    media, desvio = ajustar_normalizacao(X)
    X_norm = normalizar(X, media, desvio)

    resultados = []
    for i in range(TREINAMENTOS):
        numero = i + 1
        print(f"Treinando rede {numero}/{TREINAMENTOS}...")
        resultado = treinar_rede(X_norm, y, numero, SEEDS[i])
        resultados.append(resultado)
        print(
            f"  epocas={resultado['epocas_treinadas']} | "
            f"acuracia={resultado['acuracia_treinamento']:.4f} | "
            f"EQM={resultado['mse_treinamento']:.6f}"
        )

    resumo = pd.DataFrame([
        {
            "treinamento": r["treinamento"],
            "seed": r["seed"],
            "camadas_ocultas": str(CAMADAS_OCULTAS),
            "epocas_treinadas": r["epocas_treinadas"],
            "melhor_epoca": r["melhor_epoca"],
            "criterio_parada": r["criterio_parada"],
            "mse_treinamento": r["mse_treinamento"],
            "acuracia_treinamento": r["acuracia_treinamento"],
            "erros_treinamento": r["erros_treinamento"],
        }
        for r in resultados
    ])

    historico = pd.concat([r["historico"] for r in resultados], ignore_index=True)
    pesos_iniciais = pd.concat([r["pesos_iniciais"] for r in resultados], ignore_index=True)
    pesos_finais = pd.concat([r["pesos_finais"] for r in resultados], ignore_index=True)
    classificacao = classificar_amostras(resultados, media, desvio)

    df_treino.to_csv(PASTA_RESULTADOS / "dados_treinamento.csv", index=False, sep=";", decimal=",")
    resumo.to_csv(PASTA_RESULTADOS / "resumo_treinamentos.csv", index=False, sep=";", decimal=",")
    historico.to_csv(PASTA_RESULTADOS / "historico_treinamentos.csv", index=False, sep=";", decimal=",")
    pesos_iniciais.to_csv(PASTA_RESULTADOS / "pesos_bias_iniciais_todos.csv", index=False, sep=";", decimal=",")
    pesos_finais.to_csv(PASTA_RESULTADOS / "pesos_bias_finais_todos.csv", index=False, sep=";", decimal=",")
    classificacao.to_csv(PASTA_RESULTADOS / "classificacao_amostras.csv", index=False, sep=";", decimal=",")

    salvar_graficos(resultados, classificacao)
    salvar_relatorio(resumo, pesos_finais, classificacao)

    print("\nResumo dos treinamentos:")
    print(resumo.to_string(index=False))
    print("\nClassificacao das novas amostras:")
    print(classificacao.to_string(index=False))
    print(f"\nArquivos salvos em: {PASTA_RESULTADOS.resolve()}")


if __name__ == "__main__":
    main()
