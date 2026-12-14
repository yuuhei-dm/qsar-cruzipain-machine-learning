# Auditoria e procedência

Os 1.080 registros continuam rastreáveis a 794 estruturas. Das 740 linhas que o CSV apresenta como IC50 exata, positiva e em nM, uma corresponde a 20–50 µM na publicação. A auditoria registra 739 medidas pontuais, 199 desigualdades, um intervalo e 141 linhas sem relação padronizada. O intervalo conserva os limites de 20.000 e 50.000 nM em colunas próprias. [Publicação sobre o composto 2b](https://doi.org/10.1016/S0960-894X(03)00756-X)

O conjunto supervisionado passou de 435 para **427 estruturas**, cada uma representada por uma medida elegível. Oito estruturas que contribuíam para o QSAR anterior saíram do conjunto principal: cinco com pares possivelmente reexpressos em escalas diferentes, uma com conflito entre valor e limite no mesmo contexto, uma com dose e curva por esclarecer e uma com a medida em intervalo. Um sexto par suspeito já estava retido por discordância. A execução gera `curation_trace.csv` e `curation_decisions.csv` com a decisão por registro e por estrutura. As 367 estruturas fora do QSAR continuam na caracterização química. [Resumo da curadoria](../results/metrics/curation_summary.json)

A exportação reúne 89 ensaios de 65 documentos (2002–2025). A triagem sinalizou 527 registros. Os motivos se sobrepõem, incluindo 86 alertas de possível duplicata e 82 comentários de validade. [Resumo da auditoria](../results/metrics/audit_summary.json)

## Conferência dos conflitos com pChEMBL

Comparamos o valor exportado com o pIC50 calculado antes de arredondar. A tolerância absoluta de 0,05 admite a precisão decimal usual do campo reportado. Duas das 692 comparações excedem esse limiar. Ambas pertencem ao ensaio CHEMBL5159488 e ao documento CHEMBL5154751 (J. Med. Chem., 2022). Nesse ensaio, 23 dos 25 registros ficam dentro da tolerância.

| Registro | Molécula | Compound Key | IC50 do CSV (nM) | pIC50 calculado | pChEMBL | IC50 na tese (nM) |
|---:|---|---:|---:|---:|---:|---:|
| 752 | CHEMBL4594870 | 17 | 86 | 7,0655 | 10,07 | 0,086 ± 0,0061 |
| 1.007 | CHEMBL4596414 | 14 | 81 | 7,0915 | 10,09 | 0,081 ± 0,013 |

Conferimos os metadados e o resumo do artigo de Barbosa da Silva et al. A tabela da versão editorial não estava acessível na consulta. A Tabela 7 da tese da coautora Lilian Hernández Alvarez identifica a coluna de IC50 da cruzipaína em nM e os análogos 17 e 14. Os dois valores experimentais da tese concordam com o pChEMBL após arredondamento e são mil vezes menores que os valores padronizados do CSV. Nestas duas linhas, `Value` também contém 86 e 81. A evidência é compatível com um problema de escala na representação numérica. A origem do problema na cadeia de exportação permanece desconhecida. Os dois valores brutos e seus diagnósticos permanecem na tabela auditada. [Artigo e resumo](https://pubmed.ncbi.nlm.nih.gov/35188371/) · [Tese, Tabela 7](https://repositorio.unesp.br/server/api/core/bitstreams/d2e3adfc-826b-491a-acd9-51d9250caeb8/content#page=81)

Uma falha distinta aparece no registro 864, CHEMBL1458713. O texto de `Value` é `27.999.999.999.999.900`, incompatível com a leitura numérica usada. Nesse registro, `Standard Value` é 28,0 nM e o pChEMBL 7,55 concorda com o pIC50 calculado. A revisão registra o campo problemático sem interpretar seus separadores.

## Como interpretar as saídas

Em `audited_records.csv`, `pchembl_minus_pIC50` é uma diferença com sinal. `records_per_canonical` conta todos os registros daquela estrutura e `exact_group_span` descreve o grupo de medidas exatas. O campo `review_reasons` permite filtrar um ou vários motivos. O resumo conta separadamente cada motivo. `assays.csv` agrupa por ID e descrição de ensaio, documento, ano, tipo e formato. Seus totais de registros podem ser somados, mas uma estrutura pode aparecer em vários ensaios. O inventário do KNWF deriva de leitura ZIP/XML. A execução é determinística e dispensa semente aleatória.

A avaliação das estruturas, dos valores censurados e das condições experimentais antecedeu a seleção das medidas comparáveis. O relatório descreve como essa seleção afetou a análise de propriedades, o espaço químico e o QSAR. [Relatório final](academic-report.pdf)
