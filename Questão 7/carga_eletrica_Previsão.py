"""
PMC simples para previsao de carga eletrica.

O que o script faz:
1. Le a serie PA(MW) de dados/carga_eletrica.xlsx.
2. Usa as entradas configuradas em ENTRADAS.
3. Treina varias arquiteturas e repeticoes configuradas pelo usuario.
4. Faz teste cego recursivo das ultimas 24 horas da base.
5. Calcula MAPE, RMSE e MSE.
6. Gera previsao recursiva de 1 a 24 horas a frente.

Para informar valores reais das proximas horas, preencha PA_REAL_HORAS_FUTURAS.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


# ============================================================
# CONFIGURACOES - MUDE AQUI
# ============================================================

ARQUIVO = Path("dados") / "carga_eletrica.xlsx"
PASTA_RESULTADOS = Path("resultados_series_temporais")

# Entradas da rede.
# Use 1 para PA(k-1), 2 para PA(k-2), 24 para PA(k-24), etc.
ENTRADAS = [1, 2, 24]
PASSOS_FRENTE = 24

# Coloque aqui as arquiteturas candidatas.

ARQUITETURAS = [(8, 4)]

# Quantas repeticoes independentes serao feitas para cada arquitetura.
REPETICOES = 20

# Tipos disponiveis: "tanh", "relu", "leaky_relu", "sigmoid", "linear".
ATIVACAO_OCULTA = "tanh"
ATIVACAO_SAIDA = "linear"

SEED_BASE = 1406

EPOCAS_MAX = 1000
PACIENCIA = 10
TAXA_APRENDIZADO = 0.01
MIN_DELTA = 1e-4
FRACAO_VALIDACAO = 0.15

# Labels das horas futuras. Pode trocar por horarios, por exemplo:
# ["01:00", "02:00", ..., "24:00"].
HORAS_FUTURAS = list(range(1, PASSOS_FRENTE + 1))

# Opcional: coloque aqui os valores reais de PA das proximas 24 horas.
# Se deixar vazio, o codigo apenas gera as previsoes futuras sem calcular erro.
PA_REAL_HORAS_FUTURAS = [
    # 2800, 2700, 2600, ...
]


# ============================================================
# LEITURA E PREPARACAO DA SERIE
# ============================================================


def ler_serie() -> np.ndarray:
    dados = pd.read_excel(ARQUIVO)
    serie = pd.to_numeric(dados.iloc[:, 0], errors="coerce").dropna().to_numpy(dtype=float)
    if len(serie) < max(ENTRADAS) + PASSOS_FRENTE + 1:
        raise ValueError("Serie curta demais para montar os atrasos e o teste de 24 horas.")
    return serie


def montar_supervisionado(serie: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X, y, indices_k = [], [], []
    for k in range(max(ENTRADAS), len(serie)):
        X.append([serie[k - entrada] for entrada in ENTRADAS])
        y.append(serie[k])
        indices_k.append(k)
    return np.array(X), np.array(y), np.array(indices_k)


def dividir_treino_validacao(
    X: np.ndarray,
    y: np.ndarray,
    indices_k: np.ndarray,
    tamanho_serie: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    inicio_teste_cego = tamanho_serie - PASSOS_FRENTE
    mascara_treino = indices_k < inicio_teste_cego

    X_treino_total = X[mascara_treino]
    y_treino_total = y[mascara_treino]
    k_treino_total = indices_k[mascara_treino]

    n_validacao = max(1, int(len(X_treino_total) * FRACAO_VALIDACAO))
    X_treino = X_treino_total[:-n_validacao]
    y_treino = y_treino_total[:-n_validacao]
    k_treino = k_treino_total[:-n_validacao]
    X_validacao = X_treino_total[-n_validacao:]
    y_validacao = y_treino_total[-n_validacao:]
    k_validacao = k_treino_total[-n_validacao:]

    return X_treino, y_treino, k_treino, X_validacao, y_validacao, k_validacao


def normalizador(vetor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    media = vetor.mean(axis=0)
    desvio = vetor.std(axis=0)
    desvio = np.where(desvio == 0, 1.0, desvio)
    return media, desvio


def normalizar(vetor: np.ndarray, media: np.ndarray, desvio: np.ndarray) -> np.ndarray:
    return (vetor - media) / desvio


def metricas(y_real: np.ndarray, y_prev: np.ndarray) -> dict:
    erro = y_real - y_prev
    mse = float(np.mean(erro ** 2))
    rmse = float(np.sqrt(mse))
    mascara = np.abs(y_real) > 1e-8
    mape = float(np.mean(np.abs(erro[mascara] / y_real[mascara])) * 100)
    return {"MAPE": mape, "RMSE": rmse, "MSE": mse}


def nome_arquitetura(camadas: tuple[int, ...]) -> str:
    return "sem_oculta" if not camadas else "camadas_" + "_".join(map(str, camadas))


def ativar(z: np.ndarray, nome: str) -> np.ndarray:
    nome = nome.lower().strip()
    if nome == "tanh":
        return np.tanh(z)
    if nome == "relu":
        return np.maximum(0.0, z)
    if nome == "leaky_relu":
        return np.where(z > 0, z, 0.01 * z)
    if nome == "sigmoid":
        return 1.0 / (1.0 + np.exp(-z))
    if nome == "linear":
        return z
    raise ValueError(f"Ativacao invalida: {nome}")


def derivada_ativacao(a: np.ndarray, nome: str) -> np.ndarray:
    nome = nome.lower().strip()
    if nome == "tanh":
        return 1.0 - a ** 2
    if nome == "relu":
        return (a > 0).astype(float)
    if nome == "leaky_relu":
        return np.where(a > 0, 1.0, 0.01)
    if nome == "sigmoid":
        return a * (1.0 - a)
    if nome == "linear":
        return np.ones_like(a)
    raise ValueError(f"Ativacao invalida: {nome}")


# ============================================================
# REDE PMC SIMPLES
# ============================================================


class PMC:
    def __init__(
        self,
        n_entradas: int,
        camadas: tuple[int, ...],
        seed: int,
        ativacao_oculta: str,
        ativacao_saida: str,
    ):
        rng = np.random.default_rng(seed)
        tamanhos = [n_entradas, *camadas, 1]
        self.ativacoes = [
            ativacao_saida if i == len(tamanhos) - 2 else ativacao_oculta
            for i in range(len(tamanhos) - 1)
        ]
        self.pesos = []
        self.bias = []

        for origem, destino in zip(tamanhos[:-1], tamanhos[1:]):
            self.pesos.append(rng.uniform(-0.5, 0.5, size=(origem, destino)))
            self.bias.append(np.zeros((1, destino)))

    def copiar_parametros(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        return [w.copy() for w in self.pesos], [b.copy() for b in self.bias]

    def restaurar_parametros(self, parametros: tuple[list[np.ndarray], list[np.ndarray]]) -> None:
        pesos, bias = parametros
        self.pesos = [w.copy() for w in pesos]
        self.bias = [b.copy() for b in bias]

    def forward(self, X: np.ndarray) -> list[np.ndarray]:
        ativacoes = [X]
        a = X
        for i, (w, b) in enumerate(zip(self.pesos, self.bias)):
            z = a @ w + b
            a = ativar(z, self.ativacoes[i])
            ativacoes.append(a)
        return ativacoes

    def saida(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[-1].ravel()

    def treinar_epoca(self, X: np.ndarray, y: np.ndarray, taxa: float) -> None:
        y_coluna = y.reshape(-1, 1)
        ativacoes = self.forward(X)
        delta = (2.0 / len(X)) * (ativacoes[-1] - y_coluna)
        delta = delta * derivada_ativacao(ativacoes[-1], self.ativacoes[-1])

        for i in range(len(self.pesos) - 1, -1, -1):
            grad_w = ativacoes[i].T @ delta
            grad_b = delta.sum(axis=0, keepdims=True)

            if i > 0:
                delta_anterior = (delta @ self.pesos[i].T) * derivada_ativacao(
                    ativacoes[i],
                    self.ativacoes[i - 1],
                )
            else:
                delta_anterior = None

            self.pesos[i] -= taxa * grad_w
            self.bias[i] -= taxa * grad_b

            if delta_anterior is not None:
                delta = delta_anterior


def prever_normalizado(modelo: PMC, X: np.ndarray, media_y: float, desvio_y: float) -> np.ndarray:
    return modelo.saida(X) * desvio_y + media_y


def treinar_candidato(
    indice_arquitetura: int,
    camadas: tuple[int, ...],
    repeticao: int,
    X_treino: np.ndarray,
    y_treino: np.ndarray,
    X_validacao: np.ndarray,
    y_validacao: np.ndarray,
) -> dict:
    media_X, desvio_X = normalizador(X_treino)
    media_y = float(y_treino.mean())
    desvio_y = float(y_treino.std()) or 1.0

    X_treino_n = normalizar(X_treino, media_X, desvio_X)
    X_validacao_n = normalizar(X_validacao, media_X, desvio_X)
    y_treino_n = (y_treino - media_y) / desvio_y

    nome = f"{nome_arquitetura(camadas)}_rep_{repeticao}"
    seed = SEED_BASE + repeticao + (1000 * indice_arquitetura)
    modelo = PMC(X_treino.shape[1], camadas, seed, ATIVACAO_OCULTA, ATIVACAO_SAIDA)
    melhor_parametros = modelo.copiar_parametros()
    melhor_rmse = np.inf
    melhor_epoca = 0
    sem_melhora = 0
    historico = []

    for epoca in range(1, EPOCAS_MAX + 1):
        modelo.treinar_epoca(X_treino_n, y_treino_n, TAXA_APRENDIZADO)
        prev_treino = prever_normalizado(modelo, X_treino_n, media_y, desvio_y)
        prev_validacao = prever_normalizado(modelo, X_validacao_n, media_y, desvio_y)
        rmse_treino = metricas(y_treino, prev_treino)["RMSE"]
        rmse_validacao = metricas(y_validacao, prev_validacao)["RMSE"]

        historico.append({
            "epoca": epoca,
            "rmse_treino": rmse_treino,
            "rmse_validacao": rmse_validacao,
        })

        if rmse_validacao < melhor_rmse - MIN_DELTA:
            melhor_rmse = rmse_validacao
            melhor_epoca = epoca
            melhor_parametros = modelo.copiar_parametros()
            sem_melhora = 0
        else:
            sem_melhora += 1

        if sem_melhora >= PACIENCIA:
            break

    modelo.restaurar_parametros(melhor_parametros)
    return {
        "nome": nome,
        "arquitetura": nome_arquitetura(camadas),
        "camadas": camadas,
        "repeticao": repeticao,
        "seed": seed,
        "ativacao_oculta": ATIVACAO_OCULTA,
        "ativacao_saida": ATIVACAO_SAIDA,
        "modelo": modelo,
        "media_X": media_X,
        "desvio_X": desvio_X,
        "media_y": media_y,
        "desvio_y": desvio_y,
        "melhor_epoca": melhor_epoca,
        "epocas_treinadas": len(historico),
        "historico": pd.DataFrame(historico),
    }


def prever_um_passo(modelo_info: dict, historico: list[float]) -> float:
    entrada = np.array([[historico[-entrada] for entrada in ENTRADAS]], dtype=float)
    entrada_n = normalizar(entrada, modelo_info["media_X"], modelo_info["desvio_X"])
    return float(prever_normalizado(modelo_info["modelo"], entrada_n, modelo_info["media_y"], modelo_info["desvio_y"])[0])


def previsao_recursiva(modelo_info: dict, historico_inicial: np.ndarray, passos: int) -> np.ndarray:
    historico = list(map(float, historico_inicial))
    previsoes = []
    for _ in range(passos):
        previsto = prever_um_passo(modelo_info, historico)
        previsoes.append(previsto)
        historico.append(previsto)
    return np.array(previsoes)


def prever_conjunto(modelo_info: dict, X: np.ndarray) -> np.ndarray:
    X_norm = normalizar(X, modelo_info["media_X"], modelo_info["desvio_X"])
    return prever_normalizado(
        modelo_info["modelo"],
        X_norm,
        modelo_info["media_y"],
        modelo_info["desvio_y"],
    )


def analisar_melhores_repeticoes(df_metricas: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, str]:
    analise = df_metricas.copy()
    analise["rank_MAPE"] = analise["MAPE"].rank(method="min", ascending=True).astype(int)
    analise["rank_RMSE"] = analise["RMSE"].rank(method="min", ascending=True).astype(int)
    analise["pontuacao_MAPE_RMSE"] = analise["rank_MAPE"] + analise["rank_RMSE"]
    analise = analise.sort_values(["pontuacao_MAPE_RMSE", "MAPE", "RMSE", "MSE"]).reset_index(drop=True)

    melhor_geral = analise.iloc[0]
    melhor_mape = df_metricas.sort_values("MAPE").iloc[0]
    melhor_rmse = df_metricas.sort_values("RMSE").iloc[0]

    texto = f"""
ANALISE DA MELHOR REPETICAO
===========================

Criterio adotado:
Para considerar MAPE e RMSE ao mesmo tempo, foi calculado um ranking para cada
metrica. A menor MAPE recebe rank 1 e o menor RMSE recebe rank 1.
A pontuacao final e:

pontuacao_MAPE_RMSE = rank_MAPE + rank_RMSE

A melhor repeticao e aquela com menor pontuacao. Em caso de empate, o desempate
usa menor MAPE, depois menor RMSE e depois menor MSE.

Melhor repeticao considerando MAPE e RMSE:
Previsor: {melhor_geral["previsor"]}
Arquitetura: {melhor_geral["arquitetura"]}
Repeticao: {int(melhor_geral["repeticao"])}
MAPE: {melhor_geral["MAPE"]:.6f} %
RMSE: {melhor_geral["RMSE"]:.6f}
MSE: {melhor_geral["MSE"]:.6f}
rank_MAPE: {int(melhor_geral["rank_MAPE"])}
rank_RMSE: {int(melhor_geral["rank_RMSE"])}
Pontuacao: {int(melhor_geral["pontuacao_MAPE_RMSE"])}

Melhor repeticao somente por MAPE:
{melhor_mape["previsor"]} | MAPE={melhor_mape["MAPE"]:.6f}% | RMSE={melhor_mape["RMSE"]:.6f}

Melhor repeticao somente por RMSE:
{melhor_rmse["previsor"]} | MAPE={melhor_rmse["MAPE"]:.6f}% | RMSE={melhor_rmse["RMSE"]:.6f}

Ranking completo:
{analise.to_string(index=False)}
"""
    return analise, melhor_geral, texto.strip()


# ============================================================
# GRAFICOS PNG
# ============================================================


def fonte_padrao(tamanho: int = 13):
    try:
        return ImageFont.truetype("arial.ttf", tamanho)
    except OSError:
        return ImageFont.load_default()


def salvar_grafico_png(
    caminho: Path,
    titulo: str,
    series: list[tuple[str, np.ndarray]],
    eixo_y: str,
    y_min: float | None = None,
    y_max: float | None = None,
) -> None:
    largura, altura = 900, 540
    margem_esq, margem_dir = 80, 35
    margem_topo, margem_base = 65, 125
    plot_w = largura - margem_esq - margem_dir
    plot_h = altura - margem_topo - margem_base
    cores = ["#2563eb", "#dc2626", "#16a34a", "#9333ea"]

    valores = [float(v) for _, serie in series for v in serie]
    if y_min is None:
        y_min = min(valores)
    if y_max is None:
        y_max = max(valores)
    if np.isclose(y_min, y_max):
        y_min -= 1
        y_max += 1
    folga = (y_max - y_min) * 0.06
    y_min -= folga
    y_max += folga

    n = max(len(serie) for _, serie in series)
    imagem = Image.new("RGB", (largura, altura), "white")
    desenho = ImageDraw.Draw(imagem)
    fonte = fonte_padrao(13)
    fonte_titulo = fonte_padrao(22)

    def sx(i: int) -> float:
        return margem_esq + (i / max(n - 1, 1)) * plot_w

    def sy(v: float) -> float:
        return margem_topo + ((y_max - v) / (y_max - y_min)) * plot_h

    desenho.text((largura / 2, 30), titulo, fill="#111827", font=fonte_titulo, anchor="mm")

    for i in range(6):
        valor = y_min + (y_max - y_min) * i / 5
        y = sy(valor)
        desenho.line((margem_esq, y, largura - margem_dir, y), fill="#e5e7eb", width=1)
        desenho.text((margem_esq - 8, y), f"{valor:.2f}", fill="#111827", font=fonte, anchor="rm")

    desenho.line((margem_esq, altura - margem_base, largura - margem_dir, altura - margem_base), fill="#111827")
    desenho.line((margem_esq, margem_topo, margem_esq, altura - margem_base), fill="#111827")
    desenho.text((margem_esq, margem_topo - 20), eixo_y, fill="#111827", font=fonte, anchor="lm")
    desenho.text((largura / 2, altura - 25), "Passo / amostra", fill="#111827", font=fonte, anchor="mm")

    for indice, (nome, serie) in enumerate(series):
        cor = cores[indice % len(cores)]
        pontos = [(sx(i), sy(float(v))) for i, v in enumerate(serie)]
        desenho.line(pontos, fill=cor, width=3)
        leg_x = margem_esq + (indice % 3) * 260
        leg_y = altura - 85 + (indice // 3) * 24
        desenho.line((leg_x, leg_y, leg_x + 28, leg_y), fill=cor, width=3)
        desenho.text((leg_x + 35, leg_y), nome, fill="#111827", font=fonte, anchor="lm")

    imagem.save(caminho)


def salvar_resultados_repeticao(
    pasta: Path,
    modelo_info: dict,
    k_treino: np.ndarray,
    y_treino: np.ndarray,
    previsao_treino: np.ndarray,
    k_validacao: np.ndarray,
    y_validacao: np.ndarray,
    previsao_validacao: np.ndarray,
    previsao_teste: np.ndarray,
    real_teste_cego: np.ndarray,
    previsao_futura: np.ndarray,
    metricas_repeticao: dict,
) -> None:
    pasta.mkdir(parents=True, exist_ok=True)

    modelo_info["historico"].to_csv(pasta / "historico.csv", index=False, sep=";", decimal=",")
    pd.DataFrame([metricas_repeticao]).to_csv(pasta / "metricas_teste_cego.csv", index=False, sep=";", decimal=",")

    df_treino = pd.DataFrame({
        "k": k_treino,
        "PA_real": y_treino,
        "PA_prevista": previsao_treino,
        "erro": y_treino - previsao_treino,
        "erro_absoluto": np.abs(y_treino - previsao_treino),
    })
    df_treino.to_csv(pasta / "treinamento_real_vs_previsto.csv", index=False, sep=";", decimal=",")

    df_validacao = pd.DataFrame({
        "k": k_validacao,
        "PA_real": y_validacao,
        "PA_prevista": previsao_validacao,
        "erro": y_validacao - previsao_validacao,
        "erro_absoluto": np.abs(y_validacao - previsao_validacao),
    })
    df_validacao.to_csv(pasta / "validacao_real_vs_previsto.csv", index=False, sep=";", decimal=",")

    erro_teste = real_teste_cego - previsao_teste
    df_teste = pd.DataFrame({
        "hora_a_frente": np.arange(1, PASSOS_FRENTE + 1),
        "PA_real": real_teste_cego,
        "PA_prevista": previsao_teste,
        "erro": erro_teste,
        "erro_absoluto": np.abs(erro_teste),
        "erro_percentual_absoluto": np.abs(erro_teste / real_teste_cego) * 100,
    })
    df_teste.to_csv(pasta / "teste_cego_24h.csv", index=False, sep=";", decimal=",")
    df_teste.to_csv(pasta / "teste_real_vs_previsto.csv", index=False, sep=";", decimal=",")

    df_futuro = pd.DataFrame({
        "hora_a_frente": HORAS_FUTURAS,
        "PA_prevista": previsao_futura,
    })
    if len(PA_REAL_HORAS_FUTURAS) == PASSOS_FRENTE:
        real_futuro = np.array(PA_REAL_HORAS_FUTURAS, dtype=float)
        erro_futuro = real_futuro - previsao_futura
        df_futuro["PA_real_futuro"] = real_futuro
        df_futuro["erro"] = erro_futuro
        df_futuro["erro_absoluto"] = np.abs(erro_futuro)
        df_futuro["erro_percentual_absoluto"] = np.abs(erro_futuro / real_futuro) * 100
    df_futuro.to_csv(pasta / "previsao_futura_24h.csv", index=False, sep=";", decimal=",")

    salvar_grafico_png(
        pasta / "grafico_treinamento_real_vs_previsto.png",
        f"Treinamento - {modelo_info['nome']}",
        [("Real", y_treino), ("Previsto", previsao_treino)],
        "PA(MW)",
    )
    salvar_grafico_png(
        pasta / "grafico_validacao_real_vs_previsto.png",
        f"Validacao - {modelo_info['nome']}",
        [("Real", y_validacao), ("Previsto", previsao_validacao)],
        "PA(MW)",
    )
    salvar_grafico_png(
        pasta / "grafico_teste_real_vs_previsto.png",
        f"Teste cego - {modelo_info['nome']}",
        [("Real", real_teste_cego), ("Previsto", previsao_teste)],
        "PA(MW)",
    )
    salvar_grafico_png(
        pasta / "grafico_teste_cego.png",
        f"Teste cego - {modelo_info['nome']}",
        [("Real", real_teste_cego), ("Previsto", previsao_teste)],
        "PA(MW)",
    )
    salvar_grafico_png(
        pasta / "grafico_previsao_futura.png",
        f"Previsao futura - {modelo_info['nome']}",
        [("Previsto", previsao_futura)],
        "PA(MW)",
    )
    salvar_grafico_png(
        pasta / "grafico_rmse_treinamento.png",
        f"RMSE por epoca - {modelo_info['nome']}",
        [
            ("Treino", modelo_info["historico"]["rmse_treino"].to_numpy()),
            ("Validacao", modelo_info["historico"]["rmse_validacao"].to_numpy()),
        ],
        "RMSE",
    )


# ============================================================
# RESPOSTAS
# ============================================================


def main() -> None:
    if REPETICOES < 1:
        raise ValueError("REPETICOES precisa ser pelo menos 1.")
    if not ARQUITETURAS:
        raise ValueError("ARQUITETURAS precisa ter pelo menos uma arquitetura.")

    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

    serie = ler_serie()
    X, y, indices_k = montar_supervisionado(serie)
    X_treino, y_treino, k_treino, X_validacao, y_validacao, k_validacao = dividir_treino_validacao(
        X,
        y,
        indices_k,
        len(serie),
    )

    inicio_teste = len(serie) - PASSOS_FRENTE
    real_teste_cego = serie[inicio_teste:]
    historico_teste_cego = serie[:inicio_teste]

    print(f"Total de pontos da serie: {len(serie)}")
    print(f"Entradas configuradas: {ENTRADAS}")
    print(f"Entradas usadas: {', '.join(f'PA(k-{entrada})' for entrada in ENTRADAS)}")
    print(f"Teste cego: ultimas {PASSOS_FRENTE} horas da serie")
    print(f"Arquiteturas: {ARQUITETURAS}")
    print(f"Repeticoes por arquitetura: {REPETICOES}")
    print(f"Ativacao oculta: {ATIVACAO_OCULTA}")
    print(f"Ativacao saida: {ATIVACAO_SAIDA}")

    modelos = []
    metricas_teste = []
    df_teste = pd.DataFrame({
        "hora_a_frente": np.arange(1, PASSOS_FRENTE + 1),
        "PA_real": real_teste_cego,
    })

    for indice_arquitetura, camadas in enumerate(ARQUITETURAS, start=1):
        nome_arq = nome_arquitetura(camadas)
        pasta_arquitetura = PASTA_RESULTADOS / nome_arq
        pasta_arquitetura.mkdir(parents=True, exist_ok=True)

        print(f"\nArquitetura {camadas} -> {nome_arq}")
        for repeticao in range(1, REPETICOES + 1):
            pasta_repeticao = pasta_arquitetura / f"repeticao_{repeticao}"
            print(f"  Treinando repeticao {repeticao}/{REPETICOES}...")
            modelo_info = treinar_candidato(
                indice_arquitetura,
                camadas,
                repeticao,
                X_treino,
                y_treino,
                X_validacao,
                y_validacao,
            )
            modelos.append(modelo_info)

            previsao_treino = prever_conjunto(modelo_info, X_treino)
            previsao_validacao = prever_conjunto(modelo_info, X_validacao)
            previsao_teste = previsao_recursiva(modelo_info, historico_teste_cego, PASSOS_FRENTE)
            previsao_futura = previsao_recursiva(modelo_info, serie, PASSOS_FRENTE)
            df_teste[modelo_info["nome"]] = previsao_teste
            m_treino = metricas(y_treino, previsao_treino)
            m_validacao = metricas(y_validacao, previsao_validacao)
            m = metricas(real_teste_cego, previsao_teste)
            linha_metricas = {
                "previsor": modelo_info["nome"],
                "arquitetura": modelo_info["arquitetura"],
                "camadas": str(modelo_info["camadas"]),
                "repeticao": repeticao,
                "seed": modelo_info["seed"],
                "ativacao_oculta": ATIVACAO_OCULTA,
                "ativacao_saida": ATIVACAO_SAIDA,
                "epocas_treinadas": modelo_info["epocas_treinadas"],
                "melhor_epoca": modelo_info["melhor_epoca"],
                "pasta": str(pasta_repeticao),
                "treino_MAPE": m_treino["MAPE"],
                "treino_RMSE": m_treino["RMSE"],
                "treino_MSE": m_treino["MSE"],
                "validacao_MAPE": m_validacao["MAPE"],
                "validacao_RMSE": m_validacao["RMSE"],
                "validacao_MSE": m_validacao["MSE"],
                **m,
            }
            metricas_teste.append(linha_metricas)
            salvar_resultados_repeticao(
                pasta_repeticao,
                modelo_info,
                k_treino,
                y_treino,
                previsao_treino,
                k_validacao,
                y_validacao,
                previsao_validacao,
                previsao_teste,
                real_teste_cego,
                previsao_futura,
                linha_metricas,
            )

            print(
                f"    MAPE={m['MAPE']:.4f}% | "
                f"RMSE={m['RMSE']:.4f} | "
                f"MSE={m['MSE']:.4f}"
            )
    df_metricas = pd.DataFrame(metricas_teste)
    analise_rankeada, melhor_geral, texto_analise = analisar_melhores_repeticoes(df_metricas)
    melhores_por_arquitetura = analise_rankeada.loc[
        analise_rankeada.groupby("arquitetura")["pontuacao_MAPE_RMSE"].idxmin()
    ]
    melhores_por_arquitetura = melhores_por_arquitetura.sort_values(
        ["pontuacao_MAPE_RMSE", "MAPE", "RMSE", "MSE"]
    )
    melhor_nome = melhor_geral["previsor"]

    for arquitetura, grupo in analise_rankeada.groupby("arquitetura"):
        pasta_arquitetura = PASTA_RESULTADOS / arquitetura
        grupo.to_csv(pasta_arquitetura / "comparacao_repeticoes.csv", index=False, sep=";", decimal=",")
        melhor_arq = grupo.iloc[0]
        texto_arq = f"""
ANALISE DA ARQUITETURA {arquitetura}
====================================

Melhor repeticao considerando MAPE e RMSE:
{melhor_arq["previsor"]}

MAPE: {melhor_arq["MAPE"]:.6f} %
RMSE: {melhor_arq["RMSE"]:.6f}
MSE: {melhor_arq["MSE"]:.6f}
Pontuacao MAPE+RMSE: {int(melhor_arq["pontuacao_MAPE_RMSE"])}

Ranking das repeticoes:
{grupo.to_string(index=False)}
"""
        (pasta_arquitetura / "analise_melhor_repeticao.txt").write_text(texto_arq.strip(), encoding="utf-8")

    df_futuro = pd.DataFrame({"hora_a_frente": HORAS_FUTURAS})
    for modelo_info in modelos:
        df_futuro[modelo_info["nome"]] = previsao_recursiva(modelo_info, serie, PASSOS_FRENTE)

    nomes_melhores = melhores_por_arquitetura["previsor"].tolist()
    modelos_grafico = [
        next(modelo for modelo in modelos if modelo["nome"] == nome)
        for nome in nomes_melhores
    ]

    metricas_futuro = None
    if len(PA_REAL_HORAS_FUTURAS) == PASSOS_FRENTE:
        real_futuro = np.array(PA_REAL_HORAS_FUTURAS, dtype=float)
        df_futuro.insert(1, "PA_real_futuro", real_futuro)
        metricas_futuro = pd.DataFrame([
            {"previsor": modelo["nome"], **metricas(real_futuro, df_futuro[modelo["nome"]].to_numpy())}
            for modelo in modelos
        ]).sort_values("RMSE")

    df_teste.to_csv(PASTA_RESULTADOS / "teste_cego_24h.csv", index=False, sep=";", decimal=",")
    analise_rankeada.to_csv(PASTA_RESULTADOS / "metricas_teste_cego.csv", index=False, sep=";", decimal=",")
    melhores_por_arquitetura.to_csv(
        PASTA_RESULTADOS / "comparacao_arquiteturas.csv",
        index=False,
        sep=";",
        decimal=",",
    )
    (PASTA_RESULTADOS / "analise_melhor_repeticao.txt").write_text(texto_analise, encoding="utf-8")
    df_futuro.to_csv(PASTA_RESULTADOS / "previsao_futura_24h.csv", index=False, sep=";", decimal=",")
    if metricas_futuro is not None:
        metricas_futuro.to_csv(PASTA_RESULTADOS / "metricas_futuro_informado.csv", index=False, sep=";", decimal=",")

    salvar_grafico_png(
        PASTA_RESULTADOS / "grafico_treinamento_real_vs_previsto.png",
        "Treinamento - melhores repeticoes por arquitetura",
        [("Real", y_treino), *[(m["nome"], prever_conjunto(m, X_treino)) for m in modelos_grafico]],
        "PA(MW)",
    )
    salvar_grafico_png(
        PASTA_RESULTADOS / "grafico_validacao_real_vs_previsto.png",
        "Validacao - melhores repeticoes por arquitetura",
        [("Real", y_validacao), *[(m["nome"], prever_conjunto(m, X_validacao)) for m in modelos_grafico]],
        "PA(MW)",
    )
    salvar_grafico_png(
        PASTA_RESULTADOS / "grafico_teste_cego.png",
        "Teste cego - melhores repeticoes por arquitetura",
        [("Real", real_teste_cego), *[(m["nome"], df_teste[m["nome"]].to_numpy()) for m in modelos_grafico]],
        "PA(MW)",
    )
    salvar_grafico_png(
        PASTA_RESULTADOS / "grafico_teste_real_vs_previsto.png",
        "Teste cego - melhores repeticoes por arquitetura",
        [("Real", real_teste_cego), *[(m["nome"], df_teste[m["nome"]].to_numpy()) for m in modelos_grafico]],
        "PA(MW)",
    )
    salvar_grafico_png(
        PASTA_RESULTADOS / "grafico_previsao_futura.png",
        "Previsao futura - melhores repeticoes por arquitetura",
        [(m["nome"], df_futuro[m["nome"]].to_numpy()) for m in modelos_grafico],
        "PA(MW)",
    )
    salvar_grafico_png(
        PASTA_RESULTADOS / "grafico_rmse_treinamento.png",
        "RMSE de validacao - melhores repeticoes por arquitetura",
        [(m["nome"], m["historico"]["rmse_validacao"].to_numpy()) for m in modelos_grafico],
        "RMSE",
    )

    texto_futuro = "Valores reais futuros nao informados."
    if metricas_futuro is not None:
        texto_futuro = (
            "Metricas com PA_REAL_HORAS_FUTURAS:\n"
            f"{metricas_futuro.to_string(index=False)}"
        )

    texto = f"""
PREVISAO TEMPORAL DE CARGA ELETRICA
===================================

Entradas da rede:
ENTRADAS = {ENTRADAS}

Interpretacao:
1 representa PA(k-1)
2 representa PA(k-2)
24 representa PA(k-24)

Saida da rede:
PA(k)

Configuracao:
Arquiteturas testadas: {ARQUITETURAS}
Repeticoes por arquitetura: {REPETICOES}
Ativacao oculta: {ATIVACAO_OCULTA}
Ativacao saida: {ATIVACAO_SAIDA}

Teste cego:
Foram escondidas as ultimas {PASSOS_FRENTE} horas da serie. A previsao foi
feita de forma recursiva de 1 a {PASSOS_FRENTE} passos a frente.

Metricas no teste cego com ranking MAPE/RMSE:
{analise_rankeada.to_string(index=False)}

Melhor repeticao de cada arquitetura:
{melhores_por_arquitetura.to_string(index=False)}

Melhor repeticao considerando MAPE e RMSE:
{melhor_nome}

Previsao futura:
Arquivo previsao_futura_24h.csv gerado com previsoes de 1 a 24 horas a frente.

{texto_futuro}

Graficos gerados:
grafico_treinamento_real_vs_previsto.png
grafico_validacao_real_vs_previsto.png
grafico_teste_real_vs_previsto.png
grafico_teste_cego.png
grafico_previsao_futura.png
grafico_rmse_treinamento.png
"""
    (PASTA_RESULTADOS / "resposta_para_relatorio.txt").write_text(texto.strip(), encoding="utf-8")

    print("\nMetricas do teste cego com ranking MAPE/RMSE:")
    print(analise_rankeada.to_string(index=False))
    print(f"\nMelhor repeticao considerando MAPE e RMSE: {melhor_nome}")
    print(f"Arquivos salvos em: {PASTA_RESULTADOS.resolve()}")


if __name__ == "__main__":
    main()
