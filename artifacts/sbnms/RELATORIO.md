# Cascata detector + classificador — teste no SBNMS (27/01/2008)

**Dia de teste.** Stellwagen Bank (SBNMS), 27/01/2008, 24 h locais (UTC−5), 96 arquivos de 15 min a 2 kHz,
MARU a 78 m. Primeira avaliação contínua desse dia. A auditoria encontrou 150 clipes negativos de quatro
arquivos de origem desse dia já avaliados em C, que era um conjunto de teste. O ajuste da cascata usou
Nantucket, Brunswick e Hatteras. A anotação manual contém 129 chamadas confirmadas em 11 horas e
55 possíveis. Considerando as duas categorias, há chamadas em 14 horas.

**Protocolo.** `protocolo.json`, commitado antes do download. Desenvolvimento só nas 24 h da NOAA já avaliadas.
Pareamento um a um a até 1 s do centro anotado. Avaliação feita uma vez.

## Resultado congelado

| Configuração | Recall | Falsos alarmes/h | Candidatos/h |
|---|---:|---:|---:|
| CNN + média de 5, sozinha (limiar 0,52) | 65,9% (85/129) | 3,67 | 7,5 |
| Molde 2D, sozinho (limiar 0,27) | 51,2% (66/129) | 3,83 | 7,0 |
| Etapa 1: CNN ≥ 0,52 ou molde ≥ 0,28 (teto da cascata) | 74,4% (96/129) | 5,63 | 10,1 |
| **Cascata: fusão + contorno (principal)** | **73,6% (95/129)** | 4,33 | 8,8 |
| Cascata: fusão (comparador) | 73,6% (95/129) | **2,25** | **6,6** |

- **Ganho pareado.** Nas mesmas 129 chamadas, a cascata encontrou 11 que a CNN sozinha perdeu e perdeu 1 que a
  CNN encontrou; 84 foram encontradas pelas duas. Um teste de sinais exato nesses 12 casos discordantes dá
  p ≈ 0,006, mas as chamadas se agrupam em horas e não são independentes; o valor é indicativo.
- **De onde vem o ganho.** Quase todo da etapa 1: aceitar picos do molde junto com os da CNN. A etapa 2 manteve
  95 dos 96 acertos que chegaram a ela e removeu 31 falsos alarmes (principal) ou 81 (fusão).
- **Contorno.** Os atributos de contorno não acrescentaram acertos e deixaram mais falsos alarmes que a fusão
  simples (4,33/h contra 2,25/h). Neste dia, a fusão das duas notas foi a melhor opção para revisão.
- **Teto.** 33 chamadas (26%) não viraram candidatas na etapa 1; nenhuma segunda etapa as recupera.
- **Por hora** (`resultado/por_hora_*.csv`): seis dos 11 chamados adicionais ocorreram às 22 h locais.
  Na fusão simples, 27 dos 54 alarmes ocorreram em horas sem chamado confirmado e dois ficaram a até 3 s
  de um chamado confirmado. A causa acústica desses alarmes requer revisão manual.
- **Pareamento.** A auditoria refez o pareamento um a um após filtrar cada cascata. As contagens ficaram
  iguais e as duas variantes recuperaram exatamente as mesmas 95 chamadas.
- **Custo.** Pontuação das 172.795 janelas (CNN e molde) em 6 min 56 s em CPU (cerca de 208 vezes mais rápido
  que o áudio). A etapa 2 é desprezível. Revisão: 8,8 candidatos/h (principal) ou 6,6/h (fusão), contra 7,5/h da
  CNN sozinha.

## Desenvolvimento (para comparação)

Nas 24 h da NOAA, com predições fora da amostra: fusão 88,2% com 8,8 falsos alarmes/h; fusão + contorno 89,6%
com 10,0/h; CNN sozinha 79,7% com 9,3/h. Com o limiar da etapa 2 escolhido só em dois locais fáceis, Nantucket
ficou sem filtragem (27 falsos alarmes/h): a escolha do limiar continua sensível ao local.

## Conclusão

Na avaliação contínua em SBNMS, a fusão simples recuperou 10 chamadas a mais que a CNN sozinha (de 66% para 74%)
e encaminhou 22 candidatos a menos para revisão. O ganho de cobertura veio da união dos candidatos da CNN
e do molde. As duas fusões recuperaram as mesmas chamadas, e a variante com contorno enviou 51 candidatos
adicionais. O teto da primeira etapa foi de 74%. Em Nantucket, a taxa de alarmes mostrou que o limiar ainda
é sensível ao local de calibração.
