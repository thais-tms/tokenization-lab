# Tokenization Lab — V3

Novo HTML independente. As versões em `dist/` e `v2/` foram preservadas, inclusive alterações locais preexistentes. A publicação do GitHub Pages não foi modificada.

## Abrir

Abra `index.html` diretamente no navegador. O arquivo incorpora textos, figuras, fontes, estilos e interações; não precisa de internet ou instalação. Os links de pesquisa naturalmente exigem conexão.

As rotas `#pt/introduction` e `#en/introduction` selecionam o idioma. O seletor PT/EN preserva capítulo, posição relativa de leitura e estados dos experimentos durante a sessão. O índice lateral vira menu em telas pequenas.

## Hierarquia

1. Fundamentos: introdução, palavras, caracteres/bytes, subpalavras.
2. Algoritmos: BPE, WordPiece, Unigram, cada um em uma página.
3. Limites e aplicações: letras, idiomas, matemática, código e vetorização.
4. Material de pesquisa: 36 referências e preparação do notebook.

Essa estrutura preserva a sequência e a numeração do Markdown, separando apenas suas três subseções de algoritmos em páginas próprias. A preparação do notebook fica em uma página de apoio, mantendo a leitura conceitual contínua. Cada capítulo explicita o problema que motiva a passagem seguinte; as três famílias de subpalavras são alternativas, não uma escala universal de superioridade.

## Fidelidade e proveniência

Fonte: https://github.com/TDRH-Undergraduate-Students/tokenization/blob/main/tokenization.md

- `assets/tokenization-original.md`: cópia integral obtida em 29/10/2026.
- `assets/tokenization-pt.md`: tradução por parágrafos, com os mesmos exemplos, saídas, fórmulas e referências. Código Python, textos de entrada e saídas registradas permanecem no idioma original, permitindo reproduzir e comparar os exemplos. As figuras originais conservam suas inscrições; as legendas são traduzidas.
- O inglês é renderizado da fonte original, sem resumir os parágrafos; a Figura 1 e sua menção foram substituídas pela animação conforme a revisão solicitada.
- Os títulos de navegação, ganchos, painéis **Observatório** e **notas técnicas** são acréscimos identificados, separados do texto.
- Imprecisões da fonte são preservadas e contextualizadas nas notas, particularmente inferência de BPE/WordPiece, SentencePiece, limites das afirmações sobre raciocínio e a comparação percentual em aritmética.
- As sete figuras-fonte ficam arquivadas. A Figura 1 foi retirada da apresentação e o gráfico do Exemplo 3 foi redesenhado a partir de contagens recalculadas; as demais figuras originais são preservadas, sem reconstruir dados a partir de imagens. As barras dinâmicas de contagem e fertilidade usam somente os dados exibidos no painel e não alegam reproduzir resultados empíricos.
- Fonte tipográfica IBM Plex Serif reaproveitada da V1/V2. Sua licença está em `assets/FONT-LICENSE.txt`.

## Demonstrações

- **WBT/PBT:** executam as regras do Exemplo 1; spaCy é mostrado somente em saídas registradas.
- **Caracteres/bytes:** pontos de código Unicode e bytes UTF-8 reais, com contagens e barras comparáveis.
- **BPE:** contagem e fusões reais em corpus didático editável, com desfazer/reiniciar e histórico. Não é GPT-2 treinado.
- **WordPiece:** compara contagens ilustrativas e executa inferência gulosa em vocabulário editável, com continuação `##` e falha da palavra inteira em `[UNK]`.
- **Unigram:** enumera todas as segmentações de `banana`, normaliza pesos e ordena produtos de probabilidades. Não simula EM nem treinamento/poda.
- **Letras:** contagem explícita por pontos de código, sem executar LLM.
- **Fertilidade:** cálculo sobre segmentações digitadas; não produz comparações empíricas entre idiomas.
- **Matemática:** agrupamento de largura fixa L2R/R2L, distinto da tokenização variável de modelos da fonte.
- **Vetores:** consulta a tabela com IDs e vetores explicitamente fictícios.

Não há APIs, serviços de modelos ou dependências externas em tempo de execução. Animação curta apenas na apresentação de tokens; respeita a preferência por movimento reduzido. Cores identificam unidades, mas resultados também têm texto e contagens. O capítulo pode ser impresso e os códigos podem ser expandidos e copiados.

## Manutenção e verificação

- `translate.py` gera a tradução a partir da cópia local da fonte, sem baixar conteúdo.
- `styles.css` e `app.js` são as fontes de implementação.
- `build.mjs` produz o HTML autocontido usando `marked` do ambiente de trabalho. Na ausência desse ambiente, ajuste a importação para sua instalação de `marked`.
- `verify.mjs` confere preservação dos códigos Python, capítulos, referências, imagens e comportamento central dos experimentos.

```sh
python3 v3/translate.py
node v3/build.mjs
node v3/verify.mjs
```

Revisão visual: navegador em 1280 px e quadro de 390 px (`review/mobile.html`). Testes de interface: fusão BPE, estado preservado ao alternar PT/EN e falha de cobertura WordPiece. Para visitar a revisão responsiva, sirva a pasta localmente.

## Atualização: imagens, animação e Resumão

A navegação agora tem 15 páginas por idioma: **Resumão** aparece logo depois de Unigram e antes de letras/soletração. Suas duas abas comparam níveis de tokenização e algoritmos de subpalavras, incluindo critérios de treino, inferência, cobertura e limitações. A alternância PT/EN preserva a aba.

A Figura 1 foi retirada da apresentação nas duas línguas, conforme solicitado; a cópia arquivada do Markdown permanece intacta. Em seu lugar, uma animação finita e controlável explica texto → tokens → IDs, destacando a reutilização de IDs em tokens repetidos. Há controles de reprodução, pausa, avanço e reinício, consulta de peças e respeito à preferência por movimento reduzido.

A analogia da mastigação recebeu uma ilustração original (`assets/chewing-editorial.png`). O trecho sobre GPT recebeu um esquema vetorial de tokenização, IDs, modelo e previsão do próximo token. A geração e o prompt estão registrados em `assets/visuals-provenance.md`.

O gráfico de comparação dos níveis foi redesenhado com contagens **recalculadas**, não estimadas da imagem. Os textos são exatamente os do Exemplo 3. Modelos: spaCy `en_core_web_sm` 3.8.0 e BERT `bert-base-uncased`; versões das bibliotecas estão no arquivo de dados. Resultados (spaCy / WordPiece / caracteres):

- Curto: 10 / 10 / 64.
- Médio: 44 / 45 / 270.
- Longo: 131 / 137 / 759.

O painel permite inspecionar cada amostra, seu texto e suas peças. `assets/chart-counts.json` contém entradas, segmentações e contagens. As exportações independentes são `assets/token-counts-pt.svg`, `assets/token-counts-en.svg` e suas versões PNG. O gráfico de distribuição por idiomas (Figura 4) permanece original: não foram inventados dados para reconstruí-lo.

Para recalcular e redesenhar, em um ambiente Python com spaCy, seu modelo, transformers e matplotlib:

```sh
python v3/recompute-chart.py
python v3/draw-chart.py
node v3/build.mjs
node v3/verify.mjs
```

O HTML final continua autocontido; essas dependências só são necessárias para refazer os arquivos-fonte, não para visitar o site.

## Tema escuro

O tema escuro é o padrão desta versão. O botão no cabeçalho alterna entre claro e escuro, com rótulos em PT/EN e estado acessível. A preferência é salva localmente no navegador sob `tokenization-lab-theme`, sem alterar o capítulo, as abas ou os experimentos. Se o armazenamento estiver indisponível, o seletor continua funcionando durante a sessão.

A paleta abrange tokens, tabelas, fórmulas, blocos de código, animações, esquema de GPT e o SVG do gráfico. As imagens-fonte conservam suas cores, em superfícies claras delimitadas. A impressão mantém a apresentação clara.
