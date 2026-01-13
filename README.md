🗳️ Análise de Dados Eleitorais e Modelagem Preditiva
Este projeto realiza uma análise profunda da relação entre o financiamento de campanha (Money) e o desempenho nas urnas (Votes) nas eleições brasileiras. O estudo combina estatística descritiva, visualizações em escala logarítmica e algoritmos de Machine Learning para identificar padrões de sucesso eleitoral.

🚀 Tecnologias Utilizadas
Python 3.x

Pandas & Numpy: Manipulação e tratamento de dados.

Seaborn & Matplotlib: Visualizações estatísticas avançadas.

Scikit-Learn:

LinearRegression: Modelagem de elasticidade voto-dinheiro.

KMeans: Agrupamento de perfis de candidatos.

IsolationForest: Detecção de anomalias (outliers).

RandomForestClassifier: Predição de sucesso eleitoral (Top 10%).

📊 Etapas do Projeto
1. Análise Exploratória e Estatística
Cálculo de medidas de tendência central (Média, Mediana) e dispersão (Desvio Padrão, Quartis).

Identificação de Assimetria Positiva: a maioria dos candidatos possui poucos recursos, enquanto uma pequena elite concentra a maior parte dos votos e verbas.

Visualizações em Escala Log-Log para lidar com a enorme disparidade de valores.

2. Regressão Linear e Elasticidade
Modelagem matemática para prever votos com base no investimento.

Cálculo do R² (Poder de explicação do modelo).

Determinação da Elasticidade: cálculo de quanto o aumento percentual no investimento reflete no aumento percentual de votos.

3. Clustering (Agrupamento de Perfis)
Utilização do algoritmo K-Means para segmentar candidatos em 4 perfis distintos nos estados de SP, RJ e CE:

Base: Baixo investimento e poucos votos.

Intermediários: Candidatos com relevância local moderada.

Competitivos: Alto investimento com retorno expressivo.

Elite Eleitoral: Candidatos com orçamentos milionários e votações massivas.

4. Detecção de Anomalias
Aplicação de Isolation Forest para encontrar "fenômenos" eleitorais:

Candidatos com pouquíssimo dinheiro e votação desproporcionalmente alta.

Campanhas com altíssimo investimento e baixíssimo retorno.

5. Classificação de Sucesso (Machine Learning)
Desenvolvimento de uma Random Forest para prever se um candidato pertencerá ao Top 10% mais votados.

Acurácia: O modelo demonstrou alta capacidade preditiva.

Feature Importance: Identificação de que o dinheiro é o fator determinante (mais de 90% de peso) para o sucesso eleitoral.

📁 Estrutura do Repositório
analise_eleicoes.ipynb: Notebook com todo o código e interpretações.

eleicoes.csv: Dataset utilizado (certifique-se de que o arquivo está na pasta).

README.md: Documentação do projeto.

🛠️ Como Executar
Clone o repositório:

Bash

git clone https://github.com/Emanuel085/Relatorio_dataset_eleicoes.git
Instale as dependências:

Bash

pip install pandas numpy matplotlib seaborn scikit-learn

Execute o Jupyter Notebook ou o VS Code.

💡 Conclusão do Estudo
A análise demonstra que, embora o sistema eleitoral brasileiro seja plural, existe uma barreira de entrada financeira extremamente alta. O modelo de Machine Learning revelou que o investimento de campanha é o principal preditor de sucesso, superando fatores regionais. Além disso, a detecção de anomalias permitiu isolar casos de alta eficiência orgânica (muitos votos com pouco gasto), que representam exceções à regra do "voto comprado" pelo capital. Este projeto prova como a Ciência de Dados pode ser utilizada como ferramenta de auditoria e compreensão profunda de fenômenos sociais e políticos.