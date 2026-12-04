# Teste de 24 h em Georges Bank — resultado

**Dados.** NOAA NEFSC, Georges Bank, 27/06/2018, 00:00–24:00 UTC. HARP a 845 m, um único FLAC de 24 h a 2 kHz
(SHA-256 em `dados_sha256.json`). O dia inteiro foi percorrido manualmente no Raven: 50 upcalls confirmados e
9 possíveis, todos entre 02h e 06h UTC (30 às 05h).

**Protocolo.** Registrado em `protocolo.json` antes do download, no commit do protocolo. A configuração foi
escolhida nas 24 h de desenvolvimento (Nantucket, Hatteras, Brunswick) pela maior revocação com até
10 falsos alarmes/h. Eventos por pico; pareamento um a um a até 1 s do centro anotado. Avaliação feita uma vez.

## Resultado congelado

| Configuração | Limiar | Recall | Precisão | Falsos alarmes/h | Candidatos/h | Erro p95 |
|---|---:|---:|---:|---:|---:|---:|
| **CNN + média de 5 (principal)** | 0,52 | **66% (33/50)** | 87% | **0,21** (5 em 24 h) | 1,7 | 0,7 s |
| Molde 2D (comparador) | 0,27 | 82% (41/50) | 53% | 1,5 | 3,3 | 1,0 s |
| CNN original (comparador) | 0,62 | 54% (27/50) | 93% | 0,08 | 1,3 | 1,0 s |

No desenvolvimento, a principal tinha 80% de recall e 9,3 falsos alarmes/h. Em Georges Bank, os falsos alarmes
caíram cerca de 45 vezes e o recall caiu 14 pontos.

**Efeito da troca de métrica, isolado.** Os 86% e 3,19 falsos alarmes/h do relato anterior vinham de 16 h de teste
com a regra por intervalo. Com os mesmos scores das 24 h de desenvolvimento e o mesmo limiar 0,51, a regra antiga
dá 82,1% e 9,04/h, e a regra por pico (separação de 3 s) dá 80,2% e 10,38/h. É essa a diferença atribuível à troca
de regra; o restante vinha da mudança de conjunto (16 h de teste contra 24 h de desenvolvimento).

**Por hora** (`resultado/por_hora.csv`, `resultado/por_hora.png`): 02h 4/10 · 04h 8/8 · 05h 19/30 · 06h 2/2.
Os 5 falsos alarmes estão em horas sem chamados (01h, 19h, 20h e 23h). Sem a hora das 05h, o recall é 70% (14/20).

**Sensibilidade** (`resultado/sensibilidade.csv`): com tolerância de 1,5 s e com a métrica antiga por intervalo,
o recall da principal continua 66%. A diferença não vem do critério de pareamento.

**Incerteza.** São 50 chamadas concentradas em quatro horas e não independentes; o intervalo de Wilson para
33/50 (52%–78%) pressupõe independência e serve só de referência.

**Custo.** A pontuação das 172.795 janelas, com CNN e molde 2D, levou 6 min 11 s em CPU (Ryzen 5 4600U,
4 threads, blocos de 10 min), cerca de 233 vezes mais rápido que a duração do áudio
(`pontuacao/custo_processamento.json`). Os 57,5 MiB registrados são o pico rastreado pelo `tracemalloc`, que cobre
só parte da memória do processo (não inclui, por exemplo, a do PyTorch). Revisão: 40 candidatos no dia, cerca de
7 min a 10 s por candidato.

**Equivalência do processamento em blocos.** O registro versionado (`validacao/equivalencia_blocos.json`) cobre
30 min consecutivos de Nantucket a 2 kHz, lidos de FLAC e processados em blocos de 5 e 7,3 min: diferenças de score
inferiores a 1e-5 em relação ao arquivo inteiro e os mesmos eventos nos limiares verificados (0,52 e 0,2).

## Análise exploratória (depois do teste; não altera o resultado)

- **Todas as chamadas perdidas ficaram abaixo do limiar.** As 17 chamadas confirmadas perdidas tiveram score
  máximo abaixo de 0,52 a até 1 s da anotação (a maior, 0,519); 11 ficaram entre 0,40 e 0,52 e nenhuma abaixo
  de 0,30. A mediana do score máximo nas 50 confirmadas foi 0,59. Nas folhas de `auditoria/perdidas.png`, a maioria
  mostra a rampa visível, porém fraca.
- **A calibração do limiar é a hipótese mais forte.** Varrendo o limiar no próprio Georges Bank
  (`exploratorio/curva_georges_bank_exploratoria.csv`), 0,46 recuperaria 40/50 chamadas, com 4,83 falsos
  alarmes/h e 159 candidatos à revisão, contra 40 candidatos no teste principal. Isso mostra o trade-off entre
  recall e custo de revisão. Como o limiar foi examinado depois de ver os rótulos, o resultado é exploratório.
  Local, ruído, data e equipamento variaram juntos, então não dá para atribuir a queda a um só fator.
- **Leitura preliminar dos falsos alarmes** (`auditoria/falsos_alarmes.png`; a auditoria formal é manual):
  um trecho com linhas tonais horizontais (19:57), uma varredura curta em 200–250 Hz que não parece upcall
  (23:49) e três trechos sem estrutura clara. As duas detecções pareadas com chamadas possíveis mostram rampas.

## Conclusão

O pipeline processa um dia inteiro em minutos, e o processamento em blocos reproduziu o do arquivo inteiro nos
casos verificados. A CNN transferiu para outro local e equipamento com pouquíssimos falsos alarmes, mas com recall
menor. A hipótese mais forte é a calibração: o limiar escolhido em outros locais ficou rigoroso demais aqui,
trocando recall por alarmes. Calibrar o limiar por implantação, com uma
pequena amostra anotada do próprio local, é a melhoria com mais impacto prático. Esse ponto fica como trabalho
futuro, a ser testado em outro dia, e não ajustado neste.
