# Relatório final · Detecção de upcalls em áudio contínuo

O objetivo é localizar chamados ascendentes da baleia-franca-do-Atlântico-Norte e gerar uma fila
de eventos para revisão humana. A unidade de avaliação no áudio contínuo é o chamado anotado.

## Método

A CNN classifica espectrogramas de janelas de 3 s, deslocadas a cada 0,5 s. O molde 2D mede a
semelhança com uma rampa ascendente. A CNN de referência usa média móvel de cinco pontuações,
limiar de 0,52 e separação de 3 s entre picos. A cascata gera candidatos a partir da união
dos picos da CNN e do molde, agrupa picos a até 1 s e aplica uma regressão logística sobre
as duas pontuações locais. Cada configuração final é pareada um a um às anotações a até
1 s do centro do chamado. Chamados possíveis entram na carga de revisão, com tratamento
separado no recall e na taxa de falsos alarmes.

## Do clipe à gravação de um dia

Em C, a ROC-AUC média foi 0,925 para a CNN e 0,834 para a baseline. Todos os positivos de C
vieram da coleção NOPP6_EST. No contínuo B*, o limiar selecionado para clipes obteve 91,4% de
recall e 239,3 falsos alarmes/h, evidenciando o custo de transferir diretamente esse limiar
para a varredura do áudio. [Resultados de clipes e B*](resultados)

Em Georges Bank, a CNN suavizada recuperou 33/50 chamados com 5 falsos alarmes em 24 h. O
molde recuperou 41/50, com 36 falsos alarmes. Dos 50 chamados, 10 foram encontrados apenas
pelo molde e dois apenas pela CNN nas configurações avaliadas. Essa diferença motivou a
união dos dois detectores como geradora de candidatos. [Relatório de Georges Bank](../artifacts/georges_bank/RELATORIO.md)

Em SBNMS, a CNN recuperou 85/129 chamados e encaminhou 181 candidatos. A fusão simples
recuperou 95/129 e encaminhou 159. O contorno recuperou os mesmos 95 chamados e encaminhou 210
candidatos. O exame de procedência encontrou 150 clipes negativos de quatro arquivos do mesmo
dia já avaliados no teste de clipes C. SBNMS é, portanto, uma referência de avaliação contínua
com sobreposição parcial a um teste anterior. [Relatório de SBNMS](../artifacts/sbnms/RELATORIO.md)

## Diagnóstico de desenvolvimento

Em SBNMS, 31 dos 33 chamados perdidos na primeira etapa ficaram abaixo dos dois limiares
em todas as janelas a até 1 s da anotação. Em dois, a separação mínima entre picos suprimiu
um candidato. A auditoria também registrou os 54 alarmes sem correspondência da fusão simples
para revisão acústica. [Chamados perdidos](../artifacts/sbnms/auditoria_cascata/perdas_da_etapa1.csv) · [Alarmes](../artifacts/sbnms/auditoria_cascata/nao_pareados_da_fusao.csv)

Na triagem de limiares, cada local de desenvolvimento foi deixado de fora em uma rodada.
A regressão logística foi ajustada nos blocos anteriores às 18h dos outros locais e o
limiar foi calibrado nos blocos de 18h a 20h para até 8 candidatos/h. O molde usou 0,28.

| Limiar da CNN na primeira etapa | Chamados recuperados | Falsos alarmes | Candidatos |
|---|---:|---:|---:|
| 0,52 | 127/212 | 23 | 191 |
| 0,45 | 129/212 | 23 | 196 |
| 0,40 | 131/212 | 21 | 198 |

Os dois limiares alternativos aumentaram a lista de revisão. A comparação final levou a
fusão simples existente, com a configuração já congelada. A triagem mostra desempenho
sob calibração por blocos e tem papel de desenvolvimento. [Resultados por local](../artifacts/rodada_final/triagem_desenvolvimento.csv)

## Rodada final em NE Offshore

O teste usa o registro de 26/09/2014 UTC da implantação RWM1, na plataforma da Nova Escócia,
com hidrofone a 450 m e taxa original de 10 kHz. O recorte de um dia contém **23 h 59 min 08 s
de áudio**, descontados 52 s de lacunas. A NOAA registrou 21 chamados confirmados e 12 possíveis
na cobertura processada. A checagem de procedência cruzou as datas e identificadores da
implantação com A, B, C, B* e as gravações já utilizadas. Os 13 WAVs e o registro de anotações
conferiram com as versões e os checksums da fonte. O protocolo foi registrado no commit
`cd70596` antes do download. [Acervo NOAA](https://doi.org/10.25921/2c09-ng58) · [Protocolo e procedência](../artifacts/rodada_final/protocolo.json)

| Configuração | Chamados recuperados | Falsos alarmes | Falsos alarmes/h | Candidatos |
|---|---:|---:|---:|---:|
| CNN suavizada | 20/21 (95,2%) | 43 | 1,79 | 68 |
| Molde 2D | 19/21 (90,5%) | 76 | 3,17 | 102 |
| União CNN ou molde | 21/21 (100%) | 83 | 3,46 | 112 |
| **Fusão simples** | **21/21 (100%)** | **42** | **1,75** | **71** |

A fusão recuperou o chamado perdido pela CNN e preservou os outros 20. Ela retirou
41 falsos alarmes em relação à união inicial e encaminhou três candidatos adicionais em relação
à CNN. Os dois pontos de operação ficaram abaixo da referência de 8 candidatos/h. A pontuação
da CNN e do molde levou **9 min 57 s em CPU** para os arquivos que cobrem o recorte. [Resultado por configuração](../artifacts/rodada_final/resultado/resultado.csv) · [Cobertura por arquivo](../artifacts/rodada_final/resultado/cobertura.csv) · [Medição de custo](../artifacts/rodada_final/resultado/resumo.json)

![Recall e custo de revisão em NE Offshore](figuras/ne_offshore_operacao.png)

Na comparação exploratória limitada a 68 revisões, a fusão colocou os 21 chamados entre
os 30 candidatos de maior pontuação. A CNN recuperou até 20 no intervalo de limiares examinado.
O gráfico descreve o comportamento neste dia. Os pontos operacionais continuam sendo os do
protocolo. [Curva exploratória](../artifacts/rodada_final/resultado/curva_exploratoria.csv)

## Conclusão

A fusão simples é a configuração entregue para triagem quando a prioridade é recuperar
upcalls. Em SBNMS ela recuperou 10 chamados adicionais com 22 revisões a menos. Em NE
Offshore, recuperou um chamado adicional com três revisões a mais. O benefício observado
foi de cobertura, com custo de revisão que variou por local. O resultado de NE Offshore
corresponde a 21 chamados em um único dia, e a avaliação de SBNMS tem sobreposição
parcial com C. Essas condições delimitam a conclusão sobre generalização.

## Conhecimentos da disciplina aplicados

- **Amostragem e filtragem.** A reamostragem polifásica aplica antialiasing ao reduzir a taxa
  de 10 kHz para 1 kHz. Um teste de regressão confere a equivalência entre a reamostragem em
  blocos e a do sinal inteiro na taxa de NE Offshore.
- **STFT e correlação 2D.** A STFT representa o chamado como uma rampa em tempo e frequência.
  A correlação normalizada por molde explica parte da complementaridade observada com a CNN.
- **Convolução 1D e detecção de máximos.** A média móvel suaviza a sequência de respostas, e a
  busca de picos transforma janelas de 3 s em eventos com horário. O pareamento por evento
  permite avaliar separadamente localização, recall e volume de revisão.

[Experimentos da disciplina no README](../README.md#conhecimentos-da-disciplina-aplicados) · [Roteiro dos slides finais](slides-finais.md)
