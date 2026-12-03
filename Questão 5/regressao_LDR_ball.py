"""
Rede neural PMC para regressao - usando PyTorch.

Code pronto, apenas adaptado para o trabalho de regressao LDR_ball.xlsx. 

Formato esperado:
- dados/LDR_ball.xlsx
- linha 1 = v1
- linha 2 = v2
- linha 3 = posicao em polegadas

"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

try:
    import matplotlib.pyplot as plt
except ImportError:  # Graficos sao opcionais.
    plt = None


# ============================================================
# CONFIGURACOES - MUDE AQUI
# ============================================================

ARQUIVO = Path("dados") / "LDR_ball.xlsx"
PASTA_RESULTADOS = Path("resultados_regressao_ldr")

# Coloque aqui as possibilidades de camadas/neuronios.
# Exemplos: (4,), (8,), (8, 4), () para sem camada oculta.
ARQUITETURAS = [(1,), (2,), (3,), (4,), (5,)]

ATIVACAO_OCULTA = "tanh"
ATIVACAO_SAIDA = "linear"

# Quantas repeticoes independentes serao feitas para cada arquitetura.
REPETICOES = 20

EPOCAS_MAX = 1000
PACIENCIA = 20
MIN_DELTA = 1e-6
TAXA_APRENDIZADO = 0.01
OTIMIZADOR = "adam"
PESO_DECAIMENTO = 1e-4

TREINO = 0.70
VALIDACAO = 0.15
TESTE = 0.15

SEED_BASE = 333
DIVISAO_ESTRATIFICADA = True
BINS_ESTRATIFICACAO = 10
TOLERANCIA_PARCIMONIA_RMSE = 0.005

CHAVES_CONFIGURACAO = [
    "ARQUIVO",
    "PASTA_RESULTADOS",
    "ARQUITETURAS",
    "ATIVACAO_OCULTA",
    "ATIVACAO_SAIDA",
    "REPETICOES",
    "EPOCAS_MAX",
    "PACIENCIA",
    "MIN_DELTA",
    "TAXA_APRENDIZADO",
    "OTIMIZADOR",
    "PESO_DECAIMENTO",
    "TREINO",
    "VALIDACAO",
    "TESTE",
    "SEED_BASE",
    "DIVISAO_ESTRATIFICADA",
    "BINS_ESTRATIFICACAO",
    "TOLERANCIA_PARCIMONIA_RMSE",
]


# ============================================================
# CONFIGURACAO E UTILITARIOS
# ============================================================

ATIVACOES_DISPONIVEIS = ("tanh", "relu", "leaky_relu", "sigmoid", "linear")
OTIMIZADORES_DISPONIVEIS = ("adam", "adamw", "sgd")


def converter_json(valor: Any) -> Any:
    if isinstance(valor, Path):
        return str(valor)
    if isinstance(valor, tuple):
        return [converter_json(v) for v in valor]
    if isinstance(valor, list):
        return [converter_json(v) for v in valor]
    if isinstance(valor, dict):
        return {k: converter_json(v) for k, v in valor.items()}
    if isinstance(valor, np.integer):
        return int(valor)
    if isinstance(valor, np.floating):
        return float(valor)
    return valor


def salvar_configuracao(caminho: Path, extras: dict[str, Any] | None = None) -> None:
    config = {chave: converter_json(globals()[chave]) for chave in CHAVES_CONFIGURACAO}
    if extras:
        config.update({k: converter_json(v) for k, v in extras.items()})
    caminho.write_text(json.dumps(config, indent=4, ensure_ascii=False), encoding="utf-8")


def interpretar_camadas(texto: str | tuple[int, ...] | list[int]) -> tuple[int, ...]:
    if isinstance(texto, tuple):
        return tuple(int(v) for v in texto)
    if isinstance(texto, list):
        return tuple(int(v) for v in texto)

    texto = str(texto).strip().lower()
    if texto in {"", "0", "sem", "none", "nenhuma"}:
        return ()
    for caractere in "()[]{}":
        texto = texto.replace(caractere, " ")
    texto = texto.replace(",", " ").replace(";", " ")
    valores = [int(parte) for parte in texto.split() if parte.strip()]
    if any(v <= 0 for v in valores):
        raise ValueError("As camadas ocultas precisam ter neuronios positivos.")
    return tuple(valores)


def interpretar_arquiteturas(texto: str | list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    if isinstance(texto, list):
        return [interpretar_camadas(item) for item in texto]
    grupos = re.findall(r"\(([^)]*)\)", texto)
    if grupos:
        return [interpretar_camadas(grupo) for grupo in grupos]
    return [interpretar_camadas(item) for item in re.split(r"\s*[|;]\s*", texto) if item.strip()]


def configurar_por_linha_comando() -> None:
    parser = argparse.ArgumentParser(description="Regressao PMC LDR com PyTorch.")
    parser.add_argument("--arquivo", dest="ARQUIVO", type=Path)
    parser.add_argument("--arquiteturas", help='Ex.: "4;8;8,4"')
    parser.add_argument("--camadas", help="Atalho para treinar uma unica arquitetura. Ex.: 8,4")
    parser.add_argument("--ativacao", "--ativacao-oculta", dest="ATIVACAO_OCULTA", choices=ATIVACOES_DISPONIVEIS)
    parser.add_argument("--ativacao-saida", dest="ATIVACAO_SAIDA", choices=ATIVACOES_DISPONIVEIS)
    parser.add_argument("--taxa", "--taxa-aprendizado", dest="TAXA_APRENDIZADO", type=float)
    parser.add_argument("--otimizador", dest="OTIMIZADOR", choices=OTIMIZADORES_DISPONIVEIS)
    parser.add_argument("--peso-decaimento", dest="PESO_DECAIMENTO", type=float)
    parser.add_argument("--paciencia", dest="PACIENCIA", type=int)
    parser.add_argument("--epocas", "--epocas-max", dest="EPOCAS_MAX", type=int)
    parser.add_argument("--min-delta", dest="MIN_DELTA", type=float)
    parser.add_argument("--repeticoes", dest="REPETICOES", type=int)
    parser.add_argument("--treino", dest="TREINO", type=float)
    parser.add_argument("--validacao", dest="VALIDACAO", type=float)
    parser.add_argument("--teste", dest="TESTE", type=float)
    parser.add_argument("--seed-base", dest="SEED_BASE", type=int)
    parser.add_argument("--bins-estratificacao", dest="BINS_ESTRATIFICACAO", type=int)
    parser.add_argument("--sem-estratificacao", dest="DIVISAO_ESTRATIFICADA", action="store_false")
    parser.add_argument("--tolerancia-parcimonia", dest="TOLERANCIA_PARCIMONIA_RMSE", type=float)
    parser.add_argument("--pasta-resultados", dest="PASTA_RESULTADOS", type=Path)

    args = parser.parse_args()
    valores = vars(args)
    if valores.get("arquiteturas"):
        globals()["ARQUITETURAS"] = interpretar_arquiteturas(valores["arquiteturas"])
    if valores.get("camadas"):
        globals()["ARQUITETURAS"] = [interpretar_camadas(valores["camadas"])]

    for chave, valor in valores.items():
        if valor is not None and chave not in {"arquiteturas", "camadas"}:
            globals()[chave] = valor


def nome_arquitetura(camadas: tuple[int, ...]) -> str:
    return "camadas_sem_oculta" if not camadas else "camadas_" + "_".join(map(str, camadas))


def contar_parametros(n_entradas: int, camadas: tuple[int, ...]) -> int:
    tamanhos = [n_entradas, *camadas, 1]
    return sum((origem + 1) * destino for origem, destino in zip(tamanhos[:-1], tamanhos[1:]))


def ajustar_normalizador(vetor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    media = vetor.mean(axis=0)
    desvio = vetor.std(axis=0)
    desvio = np.where(desvio == 0, 1.0, desvio)
    return media, desvio


def normalizar(vetor: np.ndarray, media: np.ndarray, desvio: np.ndarray) -> np.ndarray:
    return (vetor - media) / desvio


def desnormalizar(vetor: np.ndarray, media: np.ndarray, desvio: np.ndarray) -> np.ndarray:
    return vetor * desvio + media


# ============================================================
# DADOS E METRICAS
# ============================================================


@dataclass
class Conjunto:
    nome: str
    X_norm: np.ndarray
    y: np.ndarray


def ler_excel() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    dados = pd.read_excel(ARQUIVO, header=None).dropna(axis=1, how="all")
    df = dados.iloc[0:3, 1:].T
    df.columns = ["v1", "v2", "posicao"]
    df = df.apply(pd.to_numeric, errors="coerce").dropna()

    X = df[["v1", "v2"]].to_numpy(dtype=float)
    y = df["posicao"].to_numpy(dtype=float)
    return X, y, df


def dividir_dados_aleatorio(X: np.ndarray, y: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X))

    n_teste = max(1, round(len(X) * TESTE))
    n_validacao = max(1, round(len(X) * VALIDACAO))
    idx_teste = indices[:n_teste]
    idx_validacao = indices[n_teste:n_teste + n_validacao]
    idx_treino = indices[n_teste + n_validacao:]
    return idx_treino, idx_validacao, idx_teste


def dividir_dados_estratificado(y: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    ordenados = np.argsort(y)
    n_grupos = min(max(1, BINS_ESTRATIFICACAO), max(1, len(y) // 4))

    idx_treino: list[int] = []
    idx_validacao: list[int] = []
    idx_teste: list[int] = []

    for grupo in np.array_split(ordenados, n_grupos):
        grupo = grupo.copy()
        rng.shuffle(grupo)
        n = len(grupo)
        n_teste = max(1, round(n * TESTE)) if TESTE > 0 and n >= 3 else 0
        n_validacao = max(1, round(n * VALIDACAO)) if VALIDACAO > 0 and n - n_teste >= 2 else 0

        if n_teste + n_validacao >= n:
            n_validacao = max(0, n - n_teste - 1)
        if n_teste + n_validacao >= n:
            n_teste = max(0, n - n_validacao - 1)

        idx_teste.extend(grupo[:n_teste])
        idx_validacao.extend(grupo[n_teste:n_teste + n_validacao])
        idx_treino.extend(grupo[n_teste + n_validacao:])

    return np.array(idx_treino), np.array(idx_validacao), np.array(idx_teste)


def dividir_dados(X: np.ndarray, y: np.ndarray, seed: int):
    if DIVISAO_ESTRATIFICADA:
        idx_treino, idx_validacao, idx_teste = dividir_dados_estratificado(y, seed)
    else:
        idx_treino, idx_validacao, idx_teste = dividir_dados_aleatorio(X, y, seed)

    if len(idx_treino) == 0 or len(idx_validacao) == 0 or len(idx_teste) == 0:
        idx_treino, idx_validacao, idx_teste = dividir_dados_aleatorio(X, y, seed)

    return (
        X[idx_treino],
        X[idx_validacao],
        X[idx_teste],
        y[idx_treino],
        y[idx_validacao],
        y[idx_teste],
    )


def metricas(y_real: np.ndarray, y_prev: np.ndarray) -> dict:
    erro = y_real - y_prev
    mse = float(np.mean(erro ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(erro)))
    ss_res = float(np.sum(erro ** 2))
    ss_tot = float(np.sum((y_real - np.mean(y_real)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan
    mask = np.abs(y_real) > 1e-8
    mape = float(np.mean(np.abs(erro[mask] / y_real[mask])) * 100) if np.any(mask) else np.nan
    smape = float(np.mean(2 * np.abs(erro) / np.maximum(np.abs(y_real) + np.abs(y_prev), 1e-8)) * 100)
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2, "MAPE": mape, "SMAPE": smape}


def salvar_grafico_linhas(
    caminho: Path,
    titulo: str,
    series: list[tuple[str, np.ndarray]],
    eixo_y: str,
    eixo_x: str | None = None,
) -> None:
    if plt is None:
        return
    plt.figure(figsize=(9, 5))
    for nome, valores in series:
        plt.plot(np.arange(1, len(valores) + 1), valores, label=nome)
    plt.title(titulo)
    plt.xlabel(eixo_x or ("Amostra" if "amostra" in titulo.lower() or "previsto" in titulo.lower() else "Epoca"))
    plt.ylabel(eixo_y)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(caminho, dpi=220)
    plt.close()


def salvar_grafico_dispersao(caminho: Path, titulo: str, y_real: np.ndarray, y_prev: np.ndarray) -> None:
    if plt is None:
        return
    minimo = float(min(np.min(y_real), np.min(y_prev)))
    maximo = float(max(np.max(y_real), np.max(y_prev)))
    margem = 0.05 * (maximo - minimo) if maximo > minimo else 0.1
    minimo -= margem
    maximo += margem

    plt.figure(figsize=(6.5, 6))
    plt.scatter(y_real, y_prev, s=34, color="#2563EB", edgecolor="#111827", linewidth=0.4, alpha=0.85)
    plt.plot([minimo, maximo], [minimo, maximo], color="#DC2626", linestyle="--", linewidth=1.5, label="Ideal")
    plt.title(titulo)
    plt.xlabel("Posicao real (pol)")
    plt.ylabel("Posicao prevista (pol)")
    plt.xlim(minimo, maximo)
    plt.ylim(minimo, maximo)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(caminho, dpi=220)
    plt.close()


# ============================================================
# REDE PYTORCH
# ============================================================


def criar_ativacao(nome: str) -> nn.Module:
    nome = nome.lower().strip()
    if nome == "tanh":
        return nn.Tanh()
    if nome == "relu":
        return nn.ReLU()
    if nome == "leaky_relu":
        return nn.LeakyReLU(0.01)
    if nome == "sigmoid":
        return nn.Sigmoid()
    if nome == "linear":
        return nn.Identity()
    raise ValueError(f"Funcao de ativacao invalida: {nome}")


def criar_otimizador(modelo: nn.Module) -> torch.optim.Optimizer:
    nome = OTIMIZADOR.lower().strip()
    if nome == "adam":
        return torch.optim.Adam(modelo.parameters(), lr=TAXA_APRENDIZADO, weight_decay=PESO_DECAIMENTO)
    if nome == "adamw":
        return torch.optim.AdamW(modelo.parameters(), lr=TAXA_APRENDIZADO, weight_decay=PESO_DECAIMENTO)
    if nome == "sgd":
        return torch.optim.SGD(modelo.parameters(), lr=TAXA_APRENDIZADO, weight_decay=PESO_DECAIMENTO)
    raise ValueError(f"Otimizador invalido: {OTIMIZADOR}")


class PMCRegressao(nn.Module):
    def __init__(
        self,
        n_entradas: int,
        camadas_ocultas: tuple[int, ...],
        seed: int,
        ativacao_oculta: str,
        ativacao_saida: str,
    ):
        super().__init__()
        tamanhos = [n_entradas, *camadas_ocultas, 1]
        self.lineares = nn.ModuleList(
            nn.Linear(origem, destino) for origem, destino in zip(tamanhos[:-1], tamanhos[1:])
        )
        self.ativacoes = nn.ModuleList(
            criar_ativacao(ativacao_saida if i == len(tamanhos) - 2 else ativacao_oculta)
            for i in range(len(tamanhos) - 1)
        )

        torch.manual_seed(seed)
        with torch.no_grad():
            for linear in self.lineares:
                nn.init.xavier_uniform_(linear.weight)
                nn.init.zeros_(linear.bias)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        saida = X
        for linear, ativacao in zip(self.lineares, self.ativacoes):
            saida = ativacao(linear(saida))
        return saida


def copiar_estado(modelo: nn.Module) -> dict[str, torch.Tensor]:
    return {chave: valor.detach().clone() for chave, valor in modelo.state_dict().items()}


def carregar_estado(modelo: nn.Module, estado: dict[str, torch.Tensor]) -> None:
    modelo.load_state_dict({chave: valor.clone() for chave, valor in estado.items()})


def prever_norm(modelo: PMCRegressao, X_norm: np.ndarray) -> np.ndarray:
    modelo.eval()
    with torch.no_grad():
        X_tensor = torch.as_tensor(X_norm, dtype=torch.float32)
        return modelo(X_tensor).cpu().numpy().ravel()


def prever(modelo: PMCRegressao, X_norm: np.ndarray, media_y: np.ndarray, desvio_y: np.ndarray) -> np.ndarray:
    y_prev_norm = prever_norm(modelo, X_norm)
    return desnormalizar(y_prev_norm, media_y.ravel(), desvio_y.ravel())


# ============================================================
# TREINAMENTO E RESPOSTAS
# ============================================================


def salvar_predicoes_e_grafico(
    pasta: Path,
    nome: str,
    y_real: np.ndarray,
    y_prev: np.ndarray,
) -> dict:
    erro = y_prev - y_real
    df = pd.DataFrame({
        "posicao_real": y_real,
        "posicao_prevista": y_prev,
        "erro": erro,
        "erro_absoluto": np.abs(erro),
    })
    df.to_csv(pasta / f"predicoes_{nome}.csv", index=False, sep=";", decimal=",")
    ordem = np.argsort(y_real)
    salvar_grafico_linhas(
        pasta / f"real_vs_previsto_{nome}.png",
        f"{nome.capitalize()} - real x previsto por posicao",
        [("Real", y_real[ordem]), ("Previsto", y_prev[ordem])],
        "Posicao (pol)",
        eixo_x="Amostras ordenadas por posicao real",
    )
    salvar_grafico_linhas(
        pasta / f"erro_por_amostra_{nome}.png",
        f"{nome.capitalize()} - erro por posicao",
        [("Previsto - real", erro[ordem])],
        "Erro (pol)",
        eixo_x="Amostras ordenadas por posicao real",
    )
    salvar_grafico_dispersao(
        pasta / f"dispersao_real_vs_previsto_{nome}.png",
        f"{nome.capitalize()} - dispersao real x previsto",
        y_real,
        y_prev,
    )
    return metricas(y_real, y_prev)


def treinar_repeticao(X: np.ndarray, y: np.ndarray, repeticao: int, camadas: tuple[int, ...], pasta_arquitetura: Path) -> dict:
    seed = SEED_BASE + repeticao
    pasta = pasta_arquitetura / f"repeticao_{repeticao}"
    pasta.mkdir(parents=True, exist_ok=True)

    X_treino, X_val, X_teste, y_treino, y_val, y_teste = dividir_dados(X, y, seed)
    media_X, desvio_X = ajustar_normalizador(X_treino)
    media_y, desvio_y = ajustar_normalizador(y_treino.reshape(-1, 1))

    conjuntos = [
        Conjunto("treino", normalizar(X_treino, media_X, desvio_X), y_treino),
        Conjunto("validacao", normalizar(X_val, media_X, desvio_X), y_val),
        Conjunto("teste", normalizar(X_teste, media_X, desvio_X), y_teste),
    ]
    y_treino_norm = normalizar(y_treino.reshape(-1, 1), media_y, desvio_y)

    modelo = PMCRegressao(X.shape[1], camadas, seed, ATIVACAO_OCULTA, ATIVACAO_SAIDA)
    melhor_estado = copiar_estado(modelo)
    melhor_rmse_val = np.inf
    melhor_epoca = 0
    sem_melhora = 0
    historico = []

    X_treino_tensor = torch.as_tensor(conjuntos[0].X_norm, dtype=torch.float32)
    y_treino_tensor = torch.as_tensor(y_treino_norm, dtype=torch.float32)
    otimizador = criar_otimizador(modelo)
    perda = nn.MSELoss()

    for epoca in range(1, EPOCAS_MAX + 1):
        modelo.train()
        otimizador.zero_grad()
        loss = perda(modelo(X_treino_tensor), y_treino_tensor)
        loss.backward()
        otimizador.step()

        linha = {"epoca": epoca}
        for conjunto in conjuntos:
            y_prev = prever(modelo, conjunto.X_norm, media_y, desvio_y)
            for chave, valor in metricas(conjunto.y, y_prev).items():
                linha[f"{conjunto.nome}_{chave}"] = valor
        historico.append(linha)

        if linha["validacao_RMSE"] < melhor_rmse_val - MIN_DELTA:
            melhor_rmse_val = linha["validacao_RMSE"]
            melhor_epoca = epoca
            melhor_estado = copiar_estado(modelo)
            sem_melhora = 0
        else:
            sem_melhora += 1
        if sem_melhora >= PACIENCIA:
            break

    carregar_estado(modelo, melhor_estado)
    historico_df = pd.DataFrame(historico)
    historico_df.to_csv(pasta / "historico.csv", index=False, sep=";", decimal=",")
    salvar_grafico_linhas(
        pasta / "rmse_por_epoca.png",
        "RMSE por epoca",
        [
            ("Treino", historico_df["treino_RMSE"].to_numpy()),
            ("Validacao", historico_df["validacao_RMSE"].to_numpy()),
            ("Teste", historico_df["teste_RMSE"].to_numpy()),
        ],
        "RMSE (pol)",
    )

    resultado = {
        "repeticao": repeticao,
        "seed": seed,
        "camadas_ocultas": str(camadas),
        "ativacao_oculta": ATIVACAO_OCULTA,
        "ativacao_saida": ATIVACAO_SAIDA,
        "otimizador": OTIMIZADOR,
        "taxa_aprendizado": TAXA_APRENDIZADO,
        "peso_decaimento": PESO_DECAIMENTO,
        "paciencia": PACIENCIA,
        "n_parametros": contar_parametros(X.shape[1], camadas),
        "n_treino": len(y_treino),
        "n_validacao": len(y_val),
        "n_teste": len(y_teste),
        "melhor_epoca": melhor_epoca,
        "epocas_treinadas": len(historico_df),
    }

    for conjunto in conjuntos:
        y_prev = prever(modelo, conjunto.X_norm, media_y, desvio_y)
        for chave, valor in salvar_predicoes_e_grafico(pasta, conjunto.nome, conjunto.y, y_prev).items():
            resultado[f"{conjunto.nome}_{chave}"] = valor

    y_prev_todos = prever(modelo, normalizar(X, media_X, desvio_X), media_y, desvio_y)
    for chave, valor in salvar_predicoes_e_grafico(pasta, "todos", y, y_prev_todos).items():
        resultado[f"todos_{chave}"] = valor

    torch.save(copiar_estado(modelo), pasta / "modelo_final.pt")
    torch.save(
        {
            "estado_modelo": copiar_estado(modelo),
            "camadas_ocultas": camadas,
            "ativacao_oculta": ATIVACAO_OCULTA,
            "ativacao_saida": ATIVACAO_SAIDA,
            "media_X": media_X,
            "desvio_X": desvio_X,
            "media_y": media_y,
            "desvio_y": desvio_y,
            "entradas": ["v1", "v2"],
            "saida": "posicao_pol",
        },
        pasta / "checkpoint_modelo.pt",
    )
    pd.DataFrame({"media_X": media_X, "desvio_X": desvio_X}).to_csv(
        pasta / "normalizacao_X.csv",
        index=False,
        sep=";",
        decimal=",",
    )
    pd.DataFrame({"media_y": media_y.ravel(), "desvio_y": desvio_y.ravel()}).to_csv(
        pasta / "normalizacao_y.csv",
        index=False,
        sep=";",
        decimal=",",
    )
    return resultado


def executar_arquitetura(camadas: tuple[int, ...], X: np.ndarray, y: np.ndarray) -> dict:
    pasta_arquitetura = PASTA_RESULTADOS / nome_arquitetura(camadas)
    pasta_arquitetura.mkdir(parents=True, exist_ok=True)
    salvar_configuracao(pasta_arquitetura / "configuracao_usada.json", {"CAMADAS_TESTADAS": camadas})

    resultados = []
    for repeticao in range(1, REPETICOES + 1):
        print(f"  Repeticao {repeticao}/{REPETICOES}...")
        resultado = treinar_repeticao(X, y, repeticao, camadas, pasta_arquitetura)
        resultados.append(resultado)
        print(
            f"    RMSE val={resultado['validacao_RMSE']:.5f} | "
            f"RMSE teste={resultado['teste_RMSE']:.5f} | "
            f"R2 teste={resultado['teste_R2']:.5f}"
        )

    resumo = pd.DataFrame(resultados).sort_values(["validacao_RMSE", "n_parametros", "teste_RMSE"])
    resumo.to_csv(pasta_arquitetura / "resumo_resultados.csv", index=False, sep=";", decimal=",")
    melhor = resumo.iloc[0]
    texto = f"""
MELHOR REDE DE REGRESSAO
========================

Criterio usado:
menor RMSE na validacao. O teste fica apenas para avaliacao final.

Repeticao: {int(melhor["repeticao"])}
Camadas ocultas: {melhor["camadas_ocultas"]}
Parametros treinaveis: {int(melhor["n_parametros"])}
Ativacao oculta: {melhor["ativacao_oculta"]}
Ativacao saida: {melhor["ativacao_saida"]}
Otimizador: {melhor["otimizador"]}
Taxa de aprendizado: {melhor["taxa_aprendizado"]}
Peso de decaimento: {melhor["peso_decaimento"]}
Paciencia: {int(melhor["paciencia"])}
Melhor epoca: {int(melhor["melhor_epoca"])}
Epocas treinadas: {int(melhor["epocas_treinadas"])}

Metricas na validacao:
MAE: {melhor["validacao_MAE"]:.6f}
MSE: {melhor["validacao_MSE"]:.6f}
RMSE: {melhor["validacao_RMSE"]:.6f}
R2: {melhor["validacao_R2"]:.6f}

Metricas no teste:
MAE: {melhor["teste_MAE"]:.6f}
MSE: {melhor["teste_MSE"]:.6f}
RMSE: {melhor["teste_RMSE"]:.6f}
R2: {melhor["teste_R2"]:.6f}
MAPE: {melhor["teste_MAPE"]:.6f} %
SMAPE: {melhor["teste_SMAPE"]:.6f} %

Graficos gerados em cada repeticao:
- real_vs_previsto_treino.png
- real_vs_previsto_validacao.png
- real_vs_previsto_teste.png
- real_vs_previsto_todos.png
- erro_por_amostra_treino.png
- erro_por_amostra_validacao.png
- erro_por_amostra_teste.png
- erro_por_amostra_todos.png
- dispersao_real_vs_previsto_treino.png
- dispersao_real_vs_previsto_validacao.png
- dispersao_real_vs_previsto_teste.png
- dispersao_real_vs_previsto_todos.png
"""
    (pasta_arquitetura / "avaliacao_melhor_rede.txt").write_text(texto.strip(), encoding="utf-8")

    linha_melhor = melhor.to_dict()
    linha_melhor["arquitetura"] = nome_arquitetura(camadas)
    linha_melhor["pasta"] = str(pasta_arquitetura)
    return linha_melhor


def escolher_melhor_geral(comparacao: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    melhor_validacao = float(comparacao["validacao_RMSE"].min())
    limite_parcimonia = melhor_validacao + TOLERANCIA_PARCIMONIA_RMSE
    comparacao = comparacao.copy()
    comparacao["dentro_margem_parcimonia"] = comparacao["validacao_RMSE"] <= limite_parcimonia

    candidatas = comparacao[comparacao["dentro_margem_parcimonia"]].copy()
    melhor = candidatas.sort_values(["n_parametros", "validacao_RMSE", "teste_RMSE"]).iloc[0]
    comparacao["arquitetura_escolhida"] = (
        (comparacao["arquitetura"] == melhor["arquitetura"])
        & (comparacao["repeticao"] == melhor["repeticao"])
    )
    comparacao = comparacao.sort_values(
        ["dentro_margem_parcimonia", "n_parametros", "validacao_RMSE", "teste_RMSE"],
        ascending=[False, True, True, True],
    )
    return comparacao, melhor


def main() -> None:
    configurar_por_linha_comando()
    if abs(TREINO + VALIDACAO + TESTE - 1) > 1e-8:
        raise ValueError("TREINO + VALIDACAO + TESTE precisa dar 1.0")
    if REPETICOES < 1:
        raise ValueError("REPETICOES precisa ser pelo menos 1.")
    if BINS_ESTRATIFICACAO < 1:
        raise ValueError("BINS_ESTRATIFICACAO precisa ser pelo menos 1.")

    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    salvar_configuracao(PASTA_RESULTADOS / "configuracao_usada.json")

    X, y, df = ler_excel()
    df.to_csv(PASTA_RESULTADOS / "dados_lidos.csv", index=False, sep=";", decimal=",")

    print(f"Total de amostras: {len(df)}")
    print(f"Arquiteturas: {ARQUITETURAS}")

    melhores = []
    for camadas in ARQUITETURAS:
        print(f"\nTreinando arquitetura {camadas} -> {nome_arquitetura(camadas)}")
        melhores.append(executar_arquitetura(camadas, X, y))

    comparacao, melhor_geral = escolher_melhor_geral(pd.DataFrame(melhores))
    comparacao.to_csv(PASTA_RESULTADOS / "comparacao_arquiteturas.csv", index=False, sep=";", decimal=",")

    texto = f"""
MELHOR ARQUITETURA GERAL
========================

Criterio:
entre as arquiteturas ate {TOLERANCIA_PARCIMONIA_RMSE:.6f} pol acima do melhor RMSE de validacao,
escolhe-se a de menor numero de parametros. O teste nao entra na escolha.

Arquitetura: {melhor_geral["arquitetura"]}
Camadas ocultas: {melhor_geral["camadas_ocultas"]}
Repeticao: {int(melhor_geral["repeticao"])}
Parametros treinaveis: {int(melhor_geral["n_parametros"])}
RMSE validacao: {melhor_geral["validacao_RMSE"]:.6f}
RMSE teste: {melhor_geral["teste_RMSE"]:.6f}
R2 teste: {melhor_geral["teste_R2"]:.6f}
RMSE todos: {melhor_geral["todos_RMSE"]:.6f}
Pasta: {melhor_geral["pasta"]}
"""
    (PASTA_RESULTADOS / "melhor_geral.txt").write_text(texto.strip(), encoding="utf-8")

    print("\nComparacao das arquiteturas:")
    print(comparacao.to_string(index=False))
    print(f"\nArquivos salvos em: {PASTA_RESULTADOS.resolve()}")


if __name__ == "__main__":
    main()
