import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

#Configuração visual
sns.set(style="whitegrid")

#leitura do dataset
df = pd.read_csv("eleicoes.csv", sep=",")

#Padronização e limpeza das colunas
df.columns = ["UF", "Candidate_Number", "Money", "Votes"]
df["UF"] = df["UF"].str.strip()
df["Money"] = df["Money"].astype(float)
df["Votes"] = df["Votes"].astype(float)

#Estatísticas descritivas basicas

print("Visualização Inicial")
print(df.head())
print("\n Estatisticas descritivas gerais")
estatisticas_basicas = df[["Money", "Votes"]].describe()
print(estatisticas_basicas)
print("\n")

#As estatísticas indicam forte assimetria positiva nas variáveis 'Votes' e 'Money', evidenciada pela diferença significativa entre média e mediana (média > mediana)
#e pelos valores máximos muito elevados, o que aponta para a presença de valores extremos (outliers).
#O desvio padrão alto em ambas as variáveis reforça a grande dispersão dos dados.

#histogramas de voto e dinheiro por estado

#vamos escolher 3 estados (SP, RJ, CE) e 30 como numero de bins
estados = ["SP", "RJ", "CE"]
bins_count = 30

print(f"Histograma para os estados: {", ".join(estados)}")

for uf in estados:
    #filtrar dados e remover votos/dinheiro definindo zero para o histograma (pois log(0) é indefinido)
    dados_votos = df[(df["UF"] == uf) & (df["Votes"] > 0)]
    dados_money = df[(df["UF"] == uf) & (df["Money"] > 0)]

    #Histograma de voto
    plt.figure(figsize=(8, 6))
    plt.hist(dados_votos["Votes"], bins=bins_count)
    plt.xscale("log")
    plt.yscale("log")
    plt.title(f"Histograma de votos - {uf} (Escala Log)")
    plt.xlabel("Votos (log)")
    plt.ylabel("Frequência (log)")
    plt.grid(True, which='both', ls="--", linewidth=0.5)
    plt.show()

    #A escala logarítmica revela uma forte concentração de candidatos na cauda inferior da distribuição (poucos votos), indicando que a maioria dos candidatos obteve poucos votos.
    #Isso demonstra uma forte assimetria positiva e a presença de valores extremos (candidatos muito votados).

    #Histograma de dinheiro
    plt.figure(figsize=(8, 6))
    plt.hist(dados_money["Money"], bins=bins_count)
    plt.xscale("log")
    plt.yscale("log")
    plt.title(f"Histograma de dinheiro - {uf} (Escala log)")
    plt.xlabel("Dinheiro de campanha (R$) (log)")
    plt.ylabel("Frequência (log)")
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.show()

    #Similarmente aos votos, a distribuição dos recursos de campanha apresenta uma cauda longa e forte concentração em valores baixos, confirmando a alta assimetria positiva.
    #Pouquíssimos candidatos investem ou arrecadam grandes somas de dinheiro (valores extremos).

#Gráfico de dispersão e correlação
correlacoes = {}

for uf in estados:
    #Filtra dados com Dinheiro > 0 e Votos > 0 para o cálculo da correlação e plotagem log-log
    dados = df[(df["UF"] == uf) & (df["Money"] > 0) & (df["Votes"] > 0)]
    
    #correlação de pearson
    corr = dados["Money"].corr(dados["Votes"])
    correlacoes["UF"] = corr

    plt.figure(figsize=(8, 6))

    #Uso de sns.regplot para plotar scatter e a linha de regressão (melhor visualização)
    sns.regplot(
        x="Money",
        y="Votes",
        data = dados,
        scatter_kws={"alpha": 0.6, 's': 20},
        line_kws={"color": "red"},
        logx=True #faz o ajuste linear sobre o logaritmo de Money
    )

    plt.xscale("log")
    plt.yscale("log")
    plt.title(f"Dispersão Dinheiro x Votos - {uf} Escala log() \nCorrelação de Pearson = {corr:.2f}")
    plt.xlabel("Dinheiro (R$) (log)")
    plt.ylabel("Votos (log)")
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.legend(["Candidatos" ,"Ajuste linear (log-log)"])
    plt.show()

print("\n COEFICIENTES DE CORRELAÇÃO DE PEARSON (Dinheiro x Votos)")
print(pd.Series(correlacoes).rename("Correlação"))
print("\n")

#Observa-se uma correlação positiva moderada a forte (variando por estado, mas geralmente acima de 0.5) entre dinheiro de campanha e votos.
#padrão visual do gráfico de dispersão, juntamente com a linha de regressão, mostra que, em escala log-log, um aumento nos recursos financeiros está associado a um aumento no número de votos.

#Correlação por estado do brasil inteiro

#filtra dados com Dinheiro > 0 e Votos > 0 para o cálculo da correlação

correlacao_uf = (
    df[(df["Money"] > 0) & (df["Votes"] > 0)]
    .groupby("UF")
    .apply(lambda x: x["Money"].corr(x["Votes"]))
    .reset_index(name="Correlacao_Dinheiro_Votos")
)

print("CORRELAÇÃO DINHEIRO X VOTOS POR ESTADO (BRASIL)")
print(correlacao_uf.sort_values(by="Correlacao_Dinheiro_Votos", ascending=False).to_markdown(index="False"))
print("\n")

#A maioria dos estados apresenta correlação positiva entre recursos financeiros e votos, embora a intensidade varie.
#Isso sugere que o investimento de campanha é um fator positivo, mas não único, no desempenho eleitoral em todo o Brasil.

#Medidas de tendência central e dispersão por estado

resumo_estados = df.groupby("UF").agg(
    Votes_mean=("Votes", "mean"),
    Votes_median=("Votes", "median"),
    Votes_std=("Votes", "std"),
    Votes_min=("Votes", "min"),
    Votes_max=("Votes", "max"),
    Votes_Q1=("Votes", lambda x: x.quantile(0.25)),
    Votes_Q3=("Votes", lambda x: x.quantile(0.75)),

    Money_mean=("Money", "mean"),
    Money_median=("Money", "median"),
    Money_std=("Money", "std"),
    Money_min=("Money", "min"),
    Money_max=("Money", "max"),
    Money_Q1=("Money", lambda x: x.quantile(0.25)),
    Money_Q3=("Money", lambda x: x.quantile(0.75))
)

print("RESUMO DE TENDÊNCIA CENTRAL E DISPERSÃO POR ESTADO (UF)")
print(resumo_estados.to_markdown())
print("\n")

#A diferença entre a média (Votes_mean/Money_mean) e a mediana (Votes_median/Money_median) em quase todos os estados confirma a assimetria positiva.
#Medidas como o desvio padrão (std) e a amplitude interquartil (Q3-Q1) mostram grande dispersão, refletindo a desigualdade na distribuição de votos e recursos entre os candidatos de cada UF.

#Regressão Linear para Previsão de Votos (SP, RJ, CE)

estados_ml = ["SP", "RJ", "CE"]

print("Modelo de Previsão de Votos (Regressão Linear)")

for uf in estados_ml:
    #Preparação e limpeza dos dados (Removendo zeros para permitir o log)
    dados_ml = df[(df["UF"] == uf) & (df["Money"] > 0) & (df["Votes"] > 0)].copy()

    #Transformação logarítmica Base (10)
    #X precisa ser uma matriz (duas chaves [[]]), y pode ser um vetor

    X = np.log10(dados_ml[["Money"]])
    y = np.log10(dados_ml[["Votes"]])

    #Criação e treino de modelo
    modelo = LinearRegression()
    modelo.fit(X, y)

    #Cálculo de métricas
    y_pred = modelo.predict(X)
    r2 = r2_score(y, y_pred)
    coeficiente_angular = modelo.coef_[0].item() #elasticidade

    #visualização do modelo
    plt.figure(figsize=(8, 5))
    plt.scatter(X, y, alpha=0.4, label="Dados Reais (Log)")
    plt.plot(X, y_pred, color="red", linewidth=2, label="Reta de Regressão")

    plt.title(f"Modelo de previsão: Votos vs Dinheiro - {uf}")
    plt.xlabel("Log10 (Dinheiro)")
    plt.ylabel("Log10 (Votos)")
    plt.legend()
    plt.grid(True, ls="--", alpha=0.6)
    plt.show()

    print(f"Estado: {uf}")
    print(f"→ R² (Poder de Explicação): {r2:.4f}")
    print(f"→ Inclinação (Elasticidade): {coeficiente_angular:.4f}")
    print(f"Significa que a cada 1% de aumento no dinheiro, os votos crescem aproximadamente {coeficiente_angular:.2f}%")
    print("-" * 50)

#Agrupamento de perfis (clustering) (SP, RJ, CE)

estados_alvo = ["SP", "RJ", "CE"]
df_3_estados = df[(df["UF"].isin(estados_alvo)) & (df["Money"] > 0) & (df["Votes"] > 0)].copy()

#transformação logarítmica
df_3_estados["Log_Money"] = np.log10(df_3_estados["Money"])
df_3_estados["Log_Votes"] = np.log10(df_3_estados["Votes"])

#Padronização
scaler = StandardScaler()

#Padronizamos os dados globais dos 3 estados para que a comparação seja justa
dados_escalonados = scaler.fit_transform(df_3_estados[["Log_Money", "Log_Votes"]])

#Aplicar o Kmeans
#Grupos costumam ser ideias para esse tipo de dado

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df_3_estados["Perfil"] = kmeans.fit_predict(dados_escalonados)

#Visualização comparativa por estado

plt.figure(figsize=(15, 6))
sns.scatterplot(
    x="Log_Money", y="Log_Votes",
    hue="Perfil", style="UF",
    data=df_3_estados,
    palette="Set1", alpha=0.7, s=60
)

plt.title("Perfis Eleitorais: Comparação entre SP, RJ e CE (Clustering)")
plt.xlabel("Dinheiro de Campanha (Log10)")
plt.ylabel("Votos Obtidos (Log10)")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.grid(True, alpha=0.3)
plt.show()

#Analisando a média de votos e dinheiro por perfil e por UF
resumo_regional = df_3_estados.groupby(["UF", "Perfil"])[["Money", "Votes"]].median().round(2)
print("Resumo dos Perfis por Estado")
print(resumo_regional)

#agora vamos usar dados logarítmicos dos 3 estados (SP, RJ, CE)
#Vamos reutilizar o df_3_estados e o dados_escalonados

df_anomalia = df_3_estados.copy()

#Configurar o modelo
#contaminatiom = 0.03 significa que esperamos 3% dos dados sejam anomalias
iso_forest = IsolationForest(contamination=0.03, random_state=42)

#Treina o modelo e identifica anomalias
#O modelo retornará 1 para normal e -1 para anomalia

df_anomalia["Anomalia_Label"] = iso_forest.fit_predict(dados_escalonados)

#visualização gráfica
plt.figure(figsize=(12, 7))
sns.scatterplot(
    x="Log_Money", y="Log_Votes",
    hue="Anomalia_Label",
    palette={1: "dodgerblue", -1: "red"},
    alpha=0.6, s=60, data=df_anomalia
)

plt.title("Detecção de Anomalias (Outliers) - SP, RJ e CE")
plt.xlabel("Dinheiro de Campanha (Log10)")
plt.ylabel("Votos Obtidos (Log10)")
plt.legend(title="Status do Candidato", labels=["Anomalia (Vermelho)", "Padrão Normal(Azul)"])
plt.grid(True, alpha=0.3)
plt.show()

#listar os fora da curva
print("CANDIDATOS DETECTADOS COMO ANOMALIAS (TOP 10)")
print(df_anomalia[df_anomalia["Anomalia_Label"] == -1][["UF", "Money", "Votes"]].sort_values(by="Votes", ascending=False).head(10))

#Classificação (Sucesso Eleitoral)

#Definir o que é "Sucesso" (top 10% votos por UF)
df_class = df.copy()
df_class ["Sucesso"] = df_class.groupby("UF")["Votes"].transform(
    lambda x: x >= x.quantile(0.90)
).astype(int)

#Preparar os dados usando Features e Target
#Usar Money e UF (convertido em números) para prever o sucesso

df_model = df_class[["Money", "UF", "Sucesso"]].copy()
df_model = pd.get_dummies(df_model, columns=["UF"])#Transforma siglas em colunas 0 e 1

X = df_model.drop("Sucesso", axis=1)
y = df_model["Sucesso"]

#Divisão de treino e teste, nesse exemplo o modelo estuda com 80% e testa com 20%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Treina o modelo (Random Forest)
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

#avaliação do modelo
y_pred = clf.predict(X_test)
print(f"Acurácia do Modelo: {accuracy_score(y_test, y_pred):.2%}")
print("\n Relatório de Classificação")
print(classification_report(y_test, y_pred))

#Importancia das varíaveis
importancias = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\n O que mais pesa para o 'Sucesso'? ")
print(importancias.head(5))

conf_matrix = confusion_matrix(y_test, y_pred)
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Previsão do Modelo')
plt.ylabel('Realidade (Top 10%)')
plt.title('Matriz de Confusão: Acertos vs Erros')
plt.show()